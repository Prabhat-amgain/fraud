"""Pre-flight check of submission_[team].csv against the required format,
model_verdicts_sample.json (if present), and optional seeded fraud ids.

  docker compose run --rm api python scripts/validate_submission.py \
      /data/submission_team.csv /data/fraud_labels_eval_HIDDEN.csv \
      [/data/seeded_ids.txt]

NOTE: fraud_labels_eval_HIDDEN.csv is RESTRICTED to test and verdict
generation ONLY — never used for training. This validation script uses
it correctly as a test-set reference.
"""
import json
import os
import sys
import pandas as pd

REQ = {"txn_id": str, "fraud_probability": float,
       "fraud_decision": str, "latency_ms": (int, float)}
ENUM = {"ALLOW", "OTP_ONLY", "BLOCK"}


def main(sub_csv, eval_csv, seeded_txt=None):
    sub = pd.read_csv(sub_csv)
    ok = True
    print(f"submission: {len(sub)} rows, columns: {list(sub.columns)}")

    for col in REQ:
        if col not in sub.columns:
            print(f"FAIL missing required column: {col}"); ok = False
    if "fraud_probability" in sub:
        p = sub["fraud_probability"]
        if p.isna().any() or (p < 0).any() or (p > 1).any():
            print("FAIL fraud_probability outside [0,1] or NaN"); ok = False
    if "fraud_decision" in sub:
        bad = set(sub["fraud_decision"].unique()) - ENUM
        if bad:
            print(f"FAIL invalid fraud_decision values: {bad}"); ok = False
    if "latency_ms" in sub:
        p95 = sub["latency_ms"].quantile(0.95)
        print(f"latency P95 = {p95:.1f} ms " +
              ("OK (<800)" if p95 < 800 else "FAIL >= 800ms"))
        ok = ok and p95 < 800
    if sub["txn_id"].duplicated().any():
        print(f"FAIL {sub['txn_id'].duplicated().sum()} duplicate txn_ids"); ok = False

    ev = set(pd.read_csv(eval_csv, usecols=["txn_id"])["txn_id"])
    have = set(sub["txn_id"])
    missing, extra = ev - have, have - ev
    print(f"eval coverage: {len(have & ev)}/{len(ev)}"
          + (f"  FAIL missing {len(missing)} (e.g. {list(missing)[:3]})" if missing else " OK")
          + (f"  WARN {len(extra)} extra rows" if extra else ""))
    ok = ok and not missing

    # agent_scores_json structure vs model_verdicts_sample.json
    sample_path = os.path.join(os.path.dirname(eval_csv), "model_verdicts_sample.json")
    if "agent_scores_json" in sub.columns and os.path.exists(sample_path):
        with open(sample_path) as f:
            sample = json.load(f)
        s0 = sample[0] if isinstance(sample, list) else sample
        expected = s0.get("agent_verdicts", s0.get("agent_scores", s0))
        ours = json.loads(sub["agent_scores_json"].iloc[0])
        print(f"sample verdict agent keys: {sorted(expected)[:8]}")
        print(f"our agent_scores keys:     {sorted(ours)[:8]}")
        missing_keys = set(expected) - set(ours)
        if missing_keys:
            print(f"WARN agent keys in sample but not ours: {missing_keys}")

    if seeded_txt and os.path.exists(seeded_txt):
        seeded = [l.strip() for l in open(seeded_txt) if l.strip()]
        rows = sub[sub["txn_id"].isin(seeded)]
        print(f"\nSEEDED FRAUD CHECK ({len(seeded)} ids, +7% bonus):")
        for _, r in rows.iterrows():
            flag = "OK" if r["fraud_decision"] in ("BLOCK", "OTP_ONLY") else "!! FALSE NEGATIVE"
            print(f"  {r['txn_id']}  p={r['fraud_probability']:.3f} "
                  f"{r['fraud_decision']:8s} {flag}")
        miss = set(seeded) - set(rows["txn_id"])
        if miss:
            print(f"  !! seeded ids not in submission: {miss}")

    print("\nVERDICT:", "READY TO SUBMIT" if ok else "FIX ISSUES ABOVE")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
