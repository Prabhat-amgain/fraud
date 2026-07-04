"""Device agent: fingerprint risk from Redis cache (hydrated by loader).
Cache key: device:{device_id} -> hash of risk fields.
"""
from app.agents.base import BaseAgent
from app.data.redis_client import get_redis
from app.schemas.transaction import TransactionIn


class DeviceAgent(BaseAgent):
    name = "device"

    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        if not txn.device_id:
            return 0.10, ["no_device_id"]        # missing fingerprint = mild risk

        r = get_redis()
        d = await r.hgetall(f"device:{txn.device_id}")
        if not d:
            return 0.35, ["unknown_device"]      # never seen before

        score, reasons = 0.0, []
        if d.get("rooted") == "1":
            score += 0.40; reasons.append("rooted_device")
        if d.get("vpn") == "1":
            score += 0.20; reasons.append("vpn_active")
        if d.get("tor") == "1":
            score += 0.35; reasons.append("tor_exit_node")
        if int(d.get("num_accounts", 1)) > 2:
            score += 0.30; reasons.append(f"multi_account:{d['num_accounts']}")
        # en_US locale on a Nepali bank device: documented 40x fraud lift
        # (DATA_DESCRIPTION_Track_B.md §4 pattern #4)
        if d.get("locale", "") == "en_US":
            score += 0.25; reasons.append("locale_mismatch_en_US")
        return min(score, 1.0), reasons
