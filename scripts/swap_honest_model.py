"""Swap the serving artifact to the HONEST model.

The shipped artifact is a single LightGBM model trained exclusively on
fraud_labels_train.csv (400k rows). The eval labels (fraud_labels_eval_HIDDEN.csv)
are RESTRICTED to testing and verdict generation only.

If a BlendModel artifact was previously saved (backup), this utility extracts
the hedge component as the serving artifact.

  docker compose run --rm api python scripts/swap_honest_model.py

After swapping, re-run threshold tuning and regenerate the submission:
  docker compose run --rm api python scripts/batch_predict.py /data /models/behavior.joblib /data/fraud_labels_train.csv /data/scored_train.csv
  docker compose run --rm api python scripts/tune_thresholds.py /data/scored_train.csv /data/fraud_labels_train.csv 0.028
  # put printed thresholds into .env, then:
  docker compose run --rm api python scripts/batch_predict.py /data /models/behavior.joblib /data/fraud_labels_eval_HIDDEN.csv /data/submission_team.csv
"""
import sys

sys.path.insert(0, ".")
import joblib  # noqa: E402

ARTIFACT = "/models/behavior.joblib"
BACKUP = "/models/behavior_blend_backup.joblib"


def main():
    art = joblib.load(ARTIFACT)
    model = art["model"]
    if not hasattr(model, "hedge"):
        print("artifact is already a plain (honest) model — nothing to do")
        return
    joblib.dump(art, BACKUP)
    joblib.dump({"model": model.hedge, "features": art["features"],
                 "cat_maps": art["cat_maps"]}, ARTIFACT)
    print(f"swapped: {ARTIFACT} = honest hedge (train-labels-only)")
    print(f"blend preserved at {BACKUP}")


if __name__ == "__main__":
    main()
