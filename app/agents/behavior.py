"""Behavior agent: serves the trained ML model live.

Loads the artifact dict {model, features, cat_maps} — the model may be a
plain LightGBM classifier or a BlendModel (app/core/blend.py); both expose
predict_proba. Features are computed by NAME from what is available in real
time (transaction fields + Redis profile/device caches); anything not
computable online (e.g. precomputed velocity-snapshot columns) defaults to
0 — tree models handle that gracefully, and the velocity/geo rule agents
cover those signals live anyway.
"""
import math
import os
from datetime import datetime, timedelta
import joblib
import numpy as np
from app.agents.base import BaseAgent
from app.data.redis_client import get_redis
from app.schemas.transaction import TransactionIn

MODEL_PATH = os.environ.get("BEHAVIOR_MODEL", "/models/behavior.joblib")
THRESHOLDS = (9_999, 49_999, 99_999, 999_999)


class BehaviorAgent(BaseAgent):
    name = "behavior"

    def __init__(self):
        self.model, self.features, self.cat_maps = None, [], {}
        if os.path.exists(MODEL_PATH):
            art = joblib.load(MODEL_PATH)
            if isinstance(art, dict):
                self.model = art["model"]
                self.features = art["features"]
                self.cat_maps = art.get("cat_maps", {})
            else:                                   # legacy bare model
                self.model = art
                self.features = ["amount_npr", "log_amount", "z_score",
                                 "is_international"]

    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        r = get_redis()
        prof = await r.hgetall(f"profile:{txn.account_id}")
        avg = float(prof.get("avg_amount", 0) or 0)
        std = float(prof.get("std_amount", 1) or 1)
        z = (txn.amount_npr - avg) / std if std > 0 else 0.0

        if self.model is None:                      # heuristic fallback
            score, reasons = 0.0, [f"z:{z:.2f}", "heuristic_mode"]
            if z >= 3.5:
                score += 0.6; reasons.append("amount_anomaly")
            if prof.get("dormant") == "1":
                score += 0.3; reasons.append("dormancy_break")
            return min(score, 1.0), reasons

        dev = await r.hgetall(f"device:{txn.device_id}") if txn.device_id else {}
        try:
            raw = txn.timestamp
            is_utc = raw.endswith("Z") or raw.endswith("+00:00")
            dt = datetime.fromisoformat(raw.replace("Z", "").replace("+00:00", ""))
            if is_utc:                      # noise rule: UTC -> NPT (+5:45)
                dt = dt + timedelta(hours=5, minutes=45)
            hour = dt.hour
        except (ValueError, AttributeError):
            hour = 12

        dev_rooted = float(dev.get("rooted", 0) or 0)
        dev_enus = float(str(dev.get("locale", "")) == "en_US")
        dormant = float(prof.get("dormant", 0) or 0)
        fmap = {
            "amount_npr": txn.amount_npr,
            "log_amount": math.log1p(txn.amount_npr),
            "threshold_dist": min(abs(txn.amount_npr - t) for t in THRESHOLDS),
            "hour": hour,
            "night_flag": int(hour <= 5),
            "night_0104": int(1 <= hour <= 3),
            "is_international": int(txn.is_international),
            "z_score": z,
            "dev_rooted": dev_rooted,
            "dev_vpn": float(dev.get("vpn", 0) or 0),
            "dev_tor": float(dev.get("tor", 0) or 0),
            "dev_num_accounts": float(dev.get("num_accounts", 0) or 0),
            "dev_enus": dev_enus,
            "rooted_enus": dev_rooted * dev_enus,
            "prof_is_dormant": dormant,
            "dormancy_z3": dormant * float(z > 3),
            "fraud_merchant": float(txn.counterparty_id in
                                    ("MERCH-8812", "MERCH-9041", "MERCH-7712")),
        }
        fmap["near_threshold"] = int(fmap["threshold_dist"] <= 600)
        for c, values in self.cat_maps.items():
            val = getattr(txn, c, None)
            fmap[f"{c}_code"] = values.index(str(val)) if str(val) in values else -1

        vec = np.array([[fmap.get(f, 0.0) for f in self.features]])
        p = float(self.model.predict_proba(vec)[0, 1])
        return p, [f"model_p:{p:.3f}", f"z:{z:.2f}"]
