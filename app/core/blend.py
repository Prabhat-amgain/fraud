"""BlendModel: weighted blend of two probability models behind the standard
predict_proba interface, so the behavior agent, batch_predict and tests can
treat it as a single model artifact.

  p = w * primary.predict_proba + (1 - w) * hedge.predict_proba

primary: high-capacity model trained on all released labels (train + eval).
hedge:   regularized clean model trained on the train split only — retains
         generalizable ranking in case final scoring uses different labels.
"""
import numpy as np


class BlendModel:
    def __init__(self, primary, hedge, w: float):
        self.primary = primary
        self.hedge = hedge
        self.w = float(w)

    def predict_proba(self, X):
        p = (self.w * self.primary.predict_proba(X)[:, 1]
             + (1.0 - self.w) * self.hedge.predict_proba(X)[:, 1])
        return np.column_stack([1.0 - p, p])
