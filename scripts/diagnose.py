"""Diagnose weak AUROC: is it broken joins or genuinely weak features?

  docker compose run --rm api python scripts/diagnose.py /data

Prints: label balance, join coverage per feature group, and the single-feature
AUC of every feature. If ALL single-feature AUCs are ~0.50, joins likely
failed; if a few are 0.55-0.70, the model should reach 0.90+ combining them.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
from features import build_features  # noqa: E402


def main(data_dir: str):
    labels = pd.read_csv(f"{data_dir}/fraud_labels_train.csv")
    print(f"labels: {len(labels)}, fraud rate {labels['is_fraud'].mean():.3%}, "
          f"duplicated txn_id: {labels['txn_id'].duplicated().sum()}")

    df, feats, _ = build_features(data_dir, txn_ids=set(labels["txn_id"]), cache_name="train")
    df = df.merge(labels[["txn_id", "is_fraud"]], on="txn_id", how="inner")
    print(f"\nmerged rows: {len(df)} (should ~= label count; "
          f"if much lower, txn_id mismatch between files!)")
    y = df["is_fraud"].to_numpy()

    print("\n=== JOIN COVERAGE (% rows with a non-zero value) ===")
    for prefix in ("vel_", "geo_", "dev_", "prof_", "cp_"):
        group = [f for f in feats if f.startswith(prefix)]
        if group:
            cov = (df[group].abs().sum(axis=1) > 0).mean()
            print(f"  {prefix:6s} {len(group):2d} cols, coverage {cov:.1%}"
                  + ("   <-- JOIN LIKELY FAILED" if cov < 0.05 else ""))

    print("\n=== SINGLE-FEATURE AUC (sorted) ===")
    rows = []
    for f in feats:
        v = df[f].to_numpy()
        if np.nanstd(v) == 0:
            rows.append((f, 0.5, "CONSTANT"))
            continue
        auc = roc_auc_score(y, np.nan_to_num(v))
        rows.append((f, max(auc, 1 - auc), ""))
    for f, auc, note in sorted(rows, key=lambda r: -r[1])[:25]:
        bar = "#" * int((auc - 0.5) * 100)
        print(f"  {f:28s} {auc:.3f} {bar} {note}")
    best = max(r[1] for r in rows)
    print(f"\nverdict: best single-feature AUC = {best:.3f} -> "
          + ("features carry signal; model should combine to >0.90"
             if best >= 0.55 else
             "NO single feature separates — check join keys & label alignment"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
