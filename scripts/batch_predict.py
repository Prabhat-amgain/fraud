"""SUBMISSION GENERATOR — fast vectorized scoring of the eval set.
Uses the EXACT same feature builder as training (zero train/serve skew),
plus vectorized agent components + synthesis, in minutes not hours.

  docker compose run --rm api python scripts/batch_predict.py \
      /data /models/behavior.joblib /data/fraud_labels_eval_HIDDEN.csv \
      /data/submission_team.csv

NOTE: fraud_labels_eval_HIDDEN.csv is RESTRICTED to test and verdict
generation ONLY — never used for training. Use fraud_labels_train.csv
for threshold tuning.

The live agent API (localhost:8000) remains the demo/latency showcase;
this is the bulk path for the 1M+ row submission.
"""
import json
import sys
import time
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from features import build_features  # noqa: E402
from app.config import settings      # noqa: E402
from app.core.synthesis import TYPE_WEIGHTS, DEFAULT_WEIGHTS  # noqa: E402


def col(df, name):
    return df[name].to_numpy() if name in df.columns else np.zeros(len(df))


def main(data_dir, model_path, eval_csv, out_csv):
    t0 = time.time()
    art = joblib.load(model_path)
    model, feats, cat_maps = art["model"], art["features"], art["cat_maps"]

    # dict.fromkeys: dedupe while keeping order (dup label rows otherwise
    # get scored once per shard -> duplicate txn_ids in the submission)
    eval_ids = list(dict.fromkeys(pd.read_csv(eval_csv, usecols=["txn_id"])["txn_id"]))
    print(f"eval set: {len(eval_ids)} txn_ids")
    SHARD = 400_000                     # memory-bounded scoring
    first = True
    t_rows = 0
    for si in range(0, len(eval_ids), SHARD):
        ids = set(eval_ids[si:si + SHARD])
        print(f"--- shard {si//SHARD + 1}/{(len(eval_ids)-1)//SHARD + 1} "
              f"({len(ids)} txns) ---")
        df, _, _ = build_features(data_dir, txn_ids=ids, cat_maps=cat_maps)
        for f in feats:
            if f not in df.columns:
                df[f] = 0.0

        p_model = model.predict_proba(df[feats].to_numpy())[:, 1]

        vel = np.clip(0.45 * (col(df, "vel_txn_count_1m") >= 3)
                      + 0.25 * (col(df, "vel_txn_count_1h") >= 15)
                      + 0.35 * (col(df, "vel_unique_counterparties_1h") >= 4)
                      + 0.30 * col(df, "near_threshold"), 0, 1)
        geo = np.clip(0.85 * (col(df, "geo_impossible_travel") > 0)
                      + 0.20 * (col(df, "geo_is_vpn") > 0)
                      + 0.15 * col(df, "is_international"), 0, 1)
        dev = np.clip(0.40 * (col(df, "dev_rooted") > 0)
                      + 0.20 * (col(df, "dev_vpn") > 0)
                      + 0.35 * (col(df, "dev_tor") > 0)
                      + 0.30 * (col(df, "dev_num_accounts") > 2)
                      + 0.40 * (col(df, "rooted_enus") > 0), 0, 1)
        gra = np.clip(np.maximum.reduce([0.80 * (col(df, "cp_fraud_seed") > 0),
                                         0.85 * (col(df, "fraud_merchant") > 0),
                                         col(df, "gnn_src"),
                                         0.9 * col(df, "gnn_dst")]), 0, 1)
        beh = p_model
        comp = {"velocity": vel, "geo": geo, "device": dev, "graph": gra,
                "behavior": beh}
        ttypes = df["txn_type"].astype(str) if "txn_type" in df.columns else \
            pd.Series([""] * len(df))
        final = np.zeros(len(df))
        for tt in ttypes.unique():
            w = TYPE_WEIGHTS.get(tt, DEFAULT_WEIGHTS)
            mask = (ttypes == tt).to_numpy()
            tw = sum(w.get(k, 0.1) for k in comp)
            final[mask] = sum(comp[k][mask] * w.get(k, 0.1) for k in comp) / tw
        # NO escalation floors here: hard floors collapse ~3% of scores onto a
        # single value (an atom), making a <3% FPR threshold unreachable, and
        # the floor triggers measurably don't correlate with labels.
        # behavior model carries the ranking; rule agents contribute a small
        # corroborating term (they plateau at ~0.55 AUROC on their own)
        final = final * 0.25 + beh * 0.75

        decision = np.where(final >= settings.block_threshold, "BLOCK",
                            np.where(final >= settings.otp_threshold,
                                     "OTP_ONLY", "ALLOW"))
        ftype = np.select(
            [gra >= 0.7,
             (vel >= 0.5) & (col(df, "near_threshold") > 0),
             vel >= 0.5, geo >= 0.6, dev >= 0.5],
            ["mule_ring", "structuring_smurfing", "velocity_burst",
             "account_takeover_geo", "device_compromise"],
            default="behavioral_anomaly")
        ftype = np.where(decision == "ALLOW", "", ftype)

        # amortized wall-clock ms/txn; spec requires INT so ceil to >=1
        ms = max(1, int(np.ceil(
            (time.time() - t0) * 1000 / max(si + len(df), 1))))
        out = pd.DataFrame({
            "txn_id": df["txn_id"],
            "fraud_probability": np.round(final, 5),
            "fraud_decision": decision,
            "fraud_type_predicted": ftype,
            "agent_scores_json": [json.dumps({
                "velocity_agent": round(float(vel[i]), 3),
                "geo_agent": round(float(geo[i]), 3),
                "device_agent": round(float(dev[i]), 3),
                "graph_agent": round(float(gra[i]), 3),
                "behavior_agent": round(float(beh[i]), 3),
                "synthesis_agent": round(float(final[i]), 3)})
                for i in range(len(df))],
            "latency_ms": ms,
        })
        out.to_csv(out_csv, index=False, mode="w" if first else "a",
                   header=first)
        first = False
        t_rows += len(out)
        del df, out
        import gc; gc.collect()

    total = time.time() - t0
    out = pd.read_csv(out_csv, usecols=["fraud_decision"])
    print(f"DONE: {t_rows} rows in {total:.0f}s "
          f"({t_rows/total:.0f} txn/s, {total*1000/max(t_rows,1):.2f} ms/txn amortized)")
    print(out["fraud_decision"].value_counts().to_string())
    print(f"-> {out_csv}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1] if len(a) > 1 else "/data",
         a[2] if len(a) > 2 else "/models/behavior.joblib",
         a[3] if len(a) > 3 else "/data/fraud_labels_eval_HIDDEN.csv",
         a[4] if len(a) > 4 else "/data/submission_team.csv")
