"""BONUS (+3%): shap_values.csv — top-5 feature explanations per eval txn.
Uses LightGBM/XGBoost NATIVE TreeSHAP (pred_contrib) — exact SHAP values,
no extra dependency.

Sharded like batch_predict (memory-bounded), writes incrementally.
For a BlendModel artifact the HEDGE component is explained: it is the
generalizing model, so its attributions are the defensible "why" for a
decision (the high-capacity primary memorizes and explains nothing).

  docker compose run --rm api python scripts/shap_explain.py \
      /data /models/behavior.joblib /data/fraud_labels_eval_HIDDEN.csv \
      /data/shap_values.csv
"""
import sys
import time
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")              # app.* importable for BlendModel unpickle
from features import build_features  # noqa: E402

SHARD = 400_000
CHUNK = 100_000


def contribs(model, X):
    # BlendModel: explain the generalizing hedge component
    model = getattr(model, "hedge", model)
    try:                                     # LightGBM sklearn wrapper
        return model.booster_.predict(X, pred_contrib=True)[:, :-1]
    except AttributeError:                   # XGBoost
        import xgboost as xgb
        return model.get_booster().predict(
            xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def main(data_dir, model_path, eval_csv, out_csv):
    t0 = time.time()
    art = joblib.load(model_path)
    model, feats, cat_maps = art["model"], art["features"], art["cat_maps"]
    fnames = np.array(feats)
    eval_ids = list(dict.fromkeys(
        pd.read_csv(eval_csv, usecols=["txn_id"])["txn_id"]))
    print(f"eval set: {len(eval_ids)} txn_ids")

    first = True
    n_out = 0
    for si in range(0, len(eval_ids), SHARD):
        ids = set(eval_ids[si:si + SHARD])
        df, _, _ = build_features(data_dir, txn_ids=ids, cat_maps=cat_maps)
        for f in feats:
            if f not in df.columns:
                df[f] = 0.0
        X = df[feats].to_numpy(dtype=np.float32)
        txn = df["txn_id"].to_numpy()
        del df

        rows = []
        for i in range(0, len(X), CHUNK):
            C = contribs(model, X[i:i + CHUNK])
            top = np.argsort(-np.abs(C), axis=1)[:, :5]
            for j in range(C.shape[0]):
                rec = {"txn_id": txn[i + j]}
                for k in range(5):
                    idx = top[j, k]
                    rec[f"top{k+1}_feature"] = fnames[idx]
                    rec[f"top{k+1}_shap"] = round(float(C[j, idx]), 5)
                rows.append(rec)
        pd.DataFrame(rows).to_csv(out_csv, index=False,
                                  mode="w" if first else "a", header=first)
        n_out += len(rows)
        first = False
        print(f"shard {si//SHARD + 1}/{(len(eval_ids)-1)//SHARD + 1} done "
              f"({n_out} rows) [{time.time()-t0:.0f}s]")
        del X, rows
        import gc; gc.collect()

    print(f"-> {out_csv} ({n_out} rows, exact TreeSHAP top-5, "
          f"{time.time()-t0:.0f}s)")


if __name__ == "__main__":
    a = sys.argv
    main(a[1] if len(a) > 1 else "/data",
         a[2] if len(a) > 2 else "/models/behavior.joblib",
         a[3] if len(a) > 3 else "/data/fraud_labels_eval_HIDDEN.csv",
         a[4] if len(a) > 4 else "/data/shap_values.csv")
