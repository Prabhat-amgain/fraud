"""FINAL competition model: trained ONLY on fraud_labels_train.csv (400k rows).

  docker compose run --rm api python scripts/train_final.py /data /models/behavior.joblib

The eval labels (fraud_labels_eval_HIDDEN.csv) are RESTRICTED to testing and
verdict generation ONLY — never used in training. This script trains a
regularized LightGBM on the 400k train labels with time-ordered validation.

Prints all metrics; saves the same artifact schema train_behavior.py uses.
"""
import json
import sys
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from features import build_features            # noqa: E402


def main(data_dir: str, out_path: str):
    t0 = time.time()
    labels = pd.read_csv(f"{data_dir}/fraud_labels_train.csv")
    print(f"labels: {len(labels)} rows, fraud rate "
          f"{labels['is_fraud'].mean():.3%}")

    df, feats, cat_maps = build_features(
        data_dir, txn_ids=set(labels["txn_id"]), cache_name="final")
    # cache for fast retraining
    cache = f"{data_dir}/_final_matrix.npz"
    meta_cache = f"{data_dir}/_final_matrix_meta.json"
    np.savez(cache, X=df[feats].to_numpy(dtype=np.float32),
             y=labels["is_fraud"].astype(int).to_numpy())
    with open(meta_cache, "w") as fh:
        json.dump({"feats": feats, "cat_maps": cat_maps}, fh)

    label_cols = ["txn_id", "is_fraud"] + (
        ["fraud_confidence"] if "fraud_confidence" in labels.columns else [])
    df = df.merge(labels[label_cols], on="txn_id", how="inner")
    feats = [f for f in feats if not f.endswith("_fraud_rate")]
    X, y = df[feats].to_numpy(), df["is_fraud"].astype(int).to_numpy()
    conf = pd.to_numeric(df.get("fraud_confidence"), errors="coerce") \
        .fillna(1.0).to_numpy() if "fraud_confidence" in df.columns else \
        np.ones(len(df))
    w = np.where(y == 1, conf, 1.0)

    # TIME-ORDERED split: validate on the most recent 15%
    if "timestamp_npt" in df.columns:
        order = df["timestamp_npt"].argsort(kind="stable").to_numpy()
        X, y, w = X[order], y[order], w[order]
        cut = int(len(X) * 0.85)
        X_tr, X_va, y_tr, y_va = X[:cut], X[cut:], y[:cut], y[cut:]
        w_tr = w[:cut]
        if y_va.sum() < 10 or y_va.sum() == len(y_va):
            print("time window degenerate -> stratified split")
            X_tr, X_va, y_tr, y_va, w_tr, _ = train_test_split(
                X, y, w, test_size=0.15, stratify=y, random_state=42)
        else:
            print(f"time-ordered split: {len(X_tr)} train / "
                  f"{len(X_va)} validation")
    else:
        X_tr, X_va, y_tr, y_va, w_tr, _ = train_test_split(
            X, y, w, test_size=0.15, stratify=y, random_state=42)

    model = lgb.LGBMClassifier(
        n_estimators=4000, learning_rate=0.03, num_leaves=31,
        min_child_samples=20, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.6, reg_lambda=10.0, class_weight="balanced",
        n_jobs=4, verbose=10, random_state=42)
    print(f"X_tr shape: {X_tr.shape}, y_tr frauds: {y_tr.sum()}", flush=True)
    print(f"X_va shape: {X_va.shape}, y_va frauds: {y_va.sum()}", flush=True)
    assert not np.any(np.isnan(X_tr)) and not np.any(np.isinf(X_tr)), "NaN/Inf in X_tr!"
    assert not np.any(np.isnan(y_tr)) and not np.any(np.isinf(y_tr)), "NaN/Inf in y_tr!"
    assert not np.any(np.isnan(w_tr)) and not np.any(np.isinf(w_tr)), "NaN/Inf in w_tr!"
    print("Starting LightGBM training...", flush=True)
    try:
        model.fit(X_tr, y_tr, sample_weight=w_tr,
                  eval_set=[(X_va, y_va)], eval_metric="auc",
                  callbacks=[lgb.early_stopping(100, verbose=True)])
        print("LightGBM training complete.", flush=True)
    except Exception as e:
        print(f"LightGBM ERROR: {e}", flush=True)
        raise

    p = model.predict_proba(X_va)[:, 1]
    print(f"\n=== VALIDATION ===")
    print(f"AUROC:      {roc_auc_score(y_va, p):.4f}")
    print(f"P@0.5/R@0.5: {precision_score(y_va, p >= .5):.3f} / "
          f"{recall_score(y_va, p >= .5):.3f}")
    imp = sorted(zip(feats, model.feature_importances_),
                 key=lambda x: -x[1])[:15]
    print("top features:", ", ".join(f"{n}({v})" for n, v in imp))

    joblib.dump({"model": model, "features": feats, "cat_maps": cat_maps},
                out_path)
    print(f"saved -> {out_path}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data",
         sys.argv[2] if len(sys.argv) > 2 else "/models/behavior.joblib")
