"""Pick OTP/BLOCK thresholds from a scored+labeled file. Run AFTER training:

  1. python scripts/batch_predict.py /data /models/behavior.joblib \
         /data/fraud_labels_train.csv /data/scored_train.csv
  2. python scripts/tune_thresholds.py /data/scored_train.csv /data/fraud_labels_train.csv

Prints the best (otp, block) pair -> put them in .env, then run batch_predict
on the eval set with those values.
"""
import sys
import numpy as np
import pandas as pd


def main(scored_csv: str, labels_csv: str, max_fpr: float | None = None):
    df = pd.read_csv(scored_csv).merge(
        pd.read_csv(labels_csv)[["txn_id", "is_fraud"]], on="txn_id")
    p, y = df["fraud_probability"].to_numpy(), df["is_fraud"].to_numpy()
    grid = np.round(np.arange(0.05, 0.96, 0.005), 3)
    best = None
    for otp in grid:
        flag = p >= otp
        rec = (flag & (y == 1)).sum() / max((y == 1).sum(), 1)
        fpr = (flag & (y == 0)).sum() / max((y == 0).sum(), 1)
        if max_fpr is not None and fpr > max_fpr:
            continue                     # hard business constraint: FPR cap
        for blk in grid[grid > otp]:
            bmask = p >= blk
            bprec = (bmask & (y == 1)).sum() / max(bmask.sum(), 1)
            if max_fpr is not None:
                # under a hard FPR cap: maximize recall, tie-break precision
                score = rec + 0.05 * bprec
            else:
                score = rec - 2.0 * fpr + 0.3 * bprec   # recall-first, FPR-punishing
            if best is None or score > best[0]:
                best = (score, otp, blk, rec, fpr, bprec)
    if best is None:
        print(f"NO threshold pair satisfies FPR <= {max_fpr}"); return
    _, otp, blk, rec, fpr, bprec = best
    print(f"BEST -> OTP_THRESHOLD={otp}  BLOCK_THRESHOLD={blk}"
          + (f"  (constraint FPR <= {max_fpr})" if max_fpr else ""))
    print(f"  recall(OTP+BLOCK)={rec:.3f}  FPR={fpr:.4f}  block_precision={bprec:.3f}")
    print(f"\nApply:  export OTP_THRESHOLD={otp} BLOCK_THRESHOLD={blk}")
    print("(or edit .env, then re-run batch_predict on the eval set)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         float(sys.argv[3]) if len(sys.argv) > 3 else None)
