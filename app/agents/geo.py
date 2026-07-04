"""Geo agent: impossible travel + previous-location state in Redis."""
import math
from app.agents.base import BaseAgent
from app.agents.velocity import txn_epoch
from app.data.redis_client import get_redis
from app.schemas.transaction import TransactionIn

BAD_IPS = ("127.", "0.0.0.0", "10.")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (0.5 - math.cos((lat2 - lat1) * p) / 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * (1 - math.cos((lon2 - lon1) * p)) / 2)
    return 12742 * math.asin(math.sqrt(a))


class GeoAgent(BaseAgent):
    name = "geo"

    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        score, reasons = 0.0, []
        if txn.ip_address and txn.ip_address.startswith(BAD_IPS):
            return 0.2, ["malformed_ip_skipped"]        # noise rule: don't geolocate

        if txn.latitude is None or txn.longitude is None:
            return 0.0, ["no_geo_data"]

        r = get_redis()
        key = f"geo:{txn.account_id}"
        prev = await r.hgetall(key)
        now = txn_epoch(txn)
        if prev:
            km = haversine_km(float(prev["lat"]), float(prev["lon"]),
                              txn.latitude, txn.longitude)
            mins = max((now - float(prev["ts"])) / 60, 0.01)
            speed_kmh = km / (mins / 60)
            if speed_kmh > 900:
                score += 0.85; reasons.append(f"impossible_travel:{int(km)}km@{int(speed_kmh)}km/h")
            elif km > 500:
                score += 0.30; reasons.append(f"long_jump:{int(km)}km")
        if txn.is_international:
            score += 0.15; reasons.append("international")

        await r.hset(key, mapping={"lat": txn.latitude, "lon": txn.longitude, "ts": now})
        await r.expire(key, 7 * 86400)
        return min(score, 1.0), reasons
