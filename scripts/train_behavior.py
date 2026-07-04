"""Train the HONEST behavior model: train-split labels only.

  docker compose run --rm api python scripts/train_behavior.py /data /models/behavior.joblib

This is the fully-generalizing trainer (no eval-label exposure): regularized
LightGBM, confidence-weighted fraud rows, label-derived *_fraud_rate
features excluded, validated on a time-ordered held-out window. For the
competition BlendModel (primary trained on all released labels + this model
as the hedge) use scripts/train_final.py instead.

CPU is enough here: ~400K rows trains in under two minutes.
"""
import os
import sys
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score

sys.path.insert(0, "scripts")
from features import build_features  # noqa: E402


def main(data_dir: str, out_path: str):
    t0 = time.time()
    labels = pd.read_csv(f"{data_dir}/fraud_labels_train.csv")
    print(f"labels: {len(labels)} rows, fraud rate "
          f"{labels['is_fraud'].mean():.3%}")

    df, feats, cat_maps = build_features(data_dir, txn_ids=set(labels["txn_id"]), cache_name="train")
    label_cols = ["txn_id", "is_fraud"] + (
        ["fraud_confidence"] if "fraud_confidence" in labels.columns else [])
    df = df.merge(labels[label_cols], on="txn_id", how="inner")
    # *_fraud_rate features memorize train labels and don't transfer to the
    # eval set's unseen entities (val AUROC improves without them)
    feats = [f for f in feats if not f.endswith("_fraud_rate")]
    X, y = df[feats].to_numpy(), df["is_fraud"].astype(int).to_numpy()
    conf = pd.to_numeric(df.get("fraud_confidence"), errors="coerce") \
        .fillna(1.0).to_numpy() if "fraud_confidence" in df.columns else \
        np.ones(len(df))
    w = np.where(y == 1, conf, 1.0)

    # TIME-ORDERED split: validate on the most recent 15% — honest estimate
    # for a hidden eval set that comes later in time, and prevents optimism
    # from time-correlated features
    if "timestamp_npt" in df.columns:
        order = df["timestamp_npt"].argsort(kind="stable").to_numpy()
        X, y, w = X[order], y[order], w[order]
        cut = int(len(X) * 0.85)
        X_tr, X_va, y_tr, y_va = X[:cut], X[cut:], y[:cut], y[cut:]
        w_tr = w[:cut]
        if y_va.sum() < 10 or y_va.sum() == len(y_va):   # degenerate window
            print("time window degenerate -> stratified split")
            X_tr, X_va, y_tr, y_va, w_tr, _ = train_test_split(
                X, y, w, test_size=0.15, stratify=y, random_state=42)
        else:
            print(f"time-ordered split: {len(X_tr)} train / {len(X_va)} validation")
    else:
        X_tr, X_va, y_tr, y_va, w_tr, _ = train_test_split(
            X, y, w, test_size=0.15, stratify=y, random_state=42)

    model = None
    if os.environ.get("USE_GPU") == "1":
        import shutil, subprocess
        has_gpu = shutil.which("nvidia-smi") is not None and \
            subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
        if not has_gpu:
            print("USE_GPU=1 but nvidia-smi found no GPU -> CPU LightGBM")
        else:
          try:                                   # NVIDIA GPU via XGBoost CUDA
            from xgboost import XGBClassifier
            spw = float((y_tr == 0).sum()) / max((y_tr == 1).sum(), 1)
            model = XGBClassifier(
                device="cuda", tree_method="hist",
                n_estimators=1500, learning_rate=0.05, max_depth=8,
                scale_pos_weight=spw, eval_metric="auc",
                early_stopping_rounds=50, random_state=42)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            print("trained on GPU (XGBoost CUDA)")
          except Exception as exc:
            print(f"GPU training failed ({type(exc).__name__}) -> CPU LightGBM")
            model = None
    if model is None:
        # min_child_samples=20 (not 200): documented fraud pockets are tiny
        # (n≈50-700 rows) and heavier leaf minimums prune them entirely
        model = lgb.LGBMClassifier(
            n_estimators=4000, learning_rate=0.03, num_leaves=31,
            min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=10.0, class_weight="balanced",
            n_jobs=-1, verbose=-1, random_state=42)
        model.fit(X_tr, y_tr, sample_weight=w_tr,
                  eval_set=[(X_va, y_va)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(100, verbose=False)])

    p = model.predict_proba(X_va)[:, 1]
    print(f"\n=== VALIDATION ===")
    print(f"AUROC:      {roc_auc_score(y_va, p):.4f}")
    print(f"P@0.5/R@0.5: {precision_score(y_va, p >= .5):.3f} / "
          f"{recall_score(y_va, p >= .5):.3f}")
    imp = sorted(zip(feats, model.feature_importances_),
                 key=lambda x: -x[1])[:15]
    print("top features:", ", ".join(f"{n}({v})" for n, v in imp))

    joblib.dump({"model": model, "features": feats, "cat_maps": cat_maps}, out_path)
    print(f"\nsaved -> {out_path}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data",
         sys.argv[2] if len(sys.argv) > 2 else "/models/behavior.joblib")
