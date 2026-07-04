"""Velocity agent: real-time sliding windows in Redis.
State per account: sorted set of (timestamp -> amount) + counterparty set.
Every feature is O(log n) in Redis => ~1-3 ms total.
"""
import time
from datetime import datetime
from app.agents.base import BaseAgent
from app.data.redis_client import get_redis
from app.schemas.transaction import TransactionIn

WINDOWS = {"1m": 60, "5m": 300, "1h": 3600, "24h": 86400}


def txn_epoch(txn: TransactionIn) -> float:
    """Event time, not wall-clock: keeps sliding windows correct both live
    and during batch replay of historical data."""
    try:
        return datetime.fromisoformat(txn.timestamp.replace("Z", "")).timestamp()
    except (ValueError, AttributeError):
        return time.time()


class VelocityAgent(BaseAgent):
    name = "velocity"

    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        r = get_redis()
        now = txn_epoch(txn)
        zkey = f"vel:{txn.account_id}"
        ckey = f"cp1h:{txn.account_id}"

        pipe = r.pipeline()
        pipe.zadd(zkey, {f"{txn.txn_id}:{txn.amount_npr}": now})
        pipe.zremrangebyscore(zkey, 0, now - 86400)          # keep 24h only
        for w, secs in WINDOWS.items():
            pipe.zcount(zkey, now - secs, now)
        pipe.zadd(ckey, {txn.counterparty_id: now})
        pipe.zremrangebyscore(ckey, 0, now - 3600)
        pipe.zcard(ckey)
        pipe.expire(zkey, 90000)
        pipe.expire(ckey, 4000)
        res = await pipe.execute()

        counts = dict(zip(WINDOWS, res[2:6]))
        uniq_cp_1h = res[8]

        score, reasons = 0.0, []
        if counts["1m"] >= 3:
            score += 0.45; reasons.append(f"burst:{counts['1m']}txn/1m")
        if counts["1h"] >= 15:
            score += 0.25; reasons.append(f"high_1h:{counts['1h']}")
        if uniq_cp_1h >= 4:
            score += 0.35; reasons.append(f"smurfing:{uniq_cp_1h}counterparties/1h")
        # structuring: amounts parked just below NRB reporting thresholds
        # (documented 2.1x lift — DATA_DESCRIPTION_Track_B.md §4 pattern #1)
        for thr in (9999, 49999, 99999):
            if abs(txn.amount_npr - thr) <= 600:
                score += 0.30; reasons.append(f"near_threshold:{thr}")
                break
        return min(score, 1.0), reasons
