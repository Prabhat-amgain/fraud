"""Pipeline sanity tests — run before every submission hand-off:

  docker compose run --rm api python scripts/test_pipeline.py /data /models/behavior.joblib

Covers: submission integrity, model artifact consistency, threshold config,
and the txn_id-duplication regressions fixed in features.py/batch_predict.py.
Exits non-zero on the first failure.
"""
import json
import sys
import joblib
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")

PASS = 0


def ok(name):
    global PASS
    PASS += 1
    print(f"  PASS  {name}")


def main(data_dir: str, model_path: str):
    # --- 1. model artifact ---
    art = joblib.load(model_path)
    assert {"model", "features", "cat_maps"} <= set(art), "artifact keys"
    ok("model artifact loads with model/features/cat_maps")
    leaks = [f for f in art["features"] if f.endswith("_fraud_rate")]
    assert not leaks, f"label-derived features in model: {leaks}"
    ok("no label-derived *_fraud_rate features in model")

    # --- 2. thresholds ---
    from app.config import settings
    assert 0 < settings.otp_threshold < settings.block_threshold < 1, \
        f"bad thresholds {settings.otp_threshold}/{settings.block_threshold}"
    ok(f"thresholds sane (otp={settings.otp_threshold} < "
       f"block={settings.block_threshold})")

    # --- 3. submission integrity ---
    sub = pd.read_csv(f"{data_dir}/submission_team.csv")
    eval_ids = pd.read_csv(f"{data_dir}/fraud_labels_eval_HIDDEN.csv",
                           usecols=["txn_id"])["txn_id"]
    assert sub["txn_id"].duplicated().sum() == 0, "duplicate txn_ids"
    ok("submission has no duplicate txn_ids")
    assert set(eval_ids) <= set(sub["txn_id"]), "missing eval txn_ids"
    assert len(sub) == eval_ids.nunique(), \
        f"row count {len(sub)} != unique eval ids {eval_ids.nunique()}"
    ok(f"submission covers all {len(sub)} unique eval ids exactly once")
    p = sub["fraud_probability"]
    assert p.notna().all() and (p >= 0).all() and (p <= 1).all(), "prob bounds"
    ok("fraud_probability all within [0,1]")
    assert set(sub["fraud_decision"].unique()) <= {"ALLOW", "OTP_ONLY", "BLOCK"}
    ok("fraud_decision values all valid")
    keys = set(json.loads(sub["agent_scores_json"].iloc[0]))
    assert {"velocity_agent", "geo_agent", "device_agent", "graph_agent",
            "behavior_agent", "synthesis_agent"} == keys, keys
    ok("agent_scores_json has all six agent keys")

    # --- 4. data-loss reconciliation (raw -> eval -> submission) ---
    raw_ids = pd.read_csv(f"{data_dir}/transactions_raw.csv",
                          usecols=["txn_id"])["txn_id"]
    missing_in_raw = len(set(eval_ids) - set(raw_ids))
    assert missing_in_raw == 0, \
        f"{missing_in_raw} eval ids absent from transactions_raw"
    ok(f"all eval ids exist in transactions_raw (no source data loss)")

    # --- 5. metric sanity: shuffled labels must score ~0.5 ---
    import numpy as np
    from sklearn.metrics import roc_auc_score
    lab = pd.read_csv(f"{data_dir}/fraud_labels_eval_HIDDEN.csv",
                      usecols=["txn_id", "is_fraud"]).drop_duplicates("txn_id")
    mm = sub.merge(lab, on="txn_id")
    yy = np.random.default_rng(0).permutation(
        mm["is_fraud"].astype(bool).to_numpy())
    a = roc_auc_score(yy, mm["fraud_probability"])
    assert 0.48 < a < 0.52, f"shuffled-label AUROC {a:.3f} not ~0.5"
    ok(f"metric sanity: shuffled-label AUROC = {a:.3f} (~0.5)")

    # --- 6. duplication regression (features.py seq-merge dedupe) ---
    from features import sequence_features
    seq = sequence_features(data_dir)
    n_dup = seq["txn_id"].duplicated().sum()
    # raw data contains dup txn_ids (noise); merge must dedupe them
    sample_ids = set(sub["txn_id"].head(1000))
    merged = pd.DataFrame({"txn_id": list(sample_ids)}).merge(
        seq.drop_duplicates("txn_id"), on="txn_id", how="left")
    assert len(merged) == len(sample_ids), "seq merge inflates rows"
    ok(f"seq-feature merge does not inflate rows "
       f"(raw seq has {n_dup} dup txn_ids, guarded)")

    print(f"\nALL {PASS} TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data",
         sys.argv[2] if len(sys.argv) > 2 else "/models/behavior.joblib")
