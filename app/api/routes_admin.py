"""Health + ops endpoints."""
from fastapi import APIRouter, Depends
from app.config import settings
from app.security.auth import require_admin
from app.core.notification import email_configured, sms_configured
from app.data.postgres import get_pool
from app.data.redis_client import get_redis

router = APIRouter(tags=["admin"])


@router.get("/health")
async def health():
    status = {"api": "ok", "postgres": "down", "redis": "down",
              "email": "ok" if email_configured() else "off",
              "sms": "ok" if sms_configured() else "off",
              # decision thresholds — lets the UI label the probability scale
              "otp_threshold": settings.otp_threshold,
              "block_threshold": settings.block_threshold}
    try:
        pool = await get_pool()
        await pool.fetchval("SELECT 1")
        status["postgres"] = "ok"
    except Exception:
        pass
    try:
        await get_redis().ping()
        status["redis"] = "ok"
    except Exception:
        pass
    return status


@router.get("/stats", dependencies=[Depends(require_admin)])
async def stats():
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT decision, count(*) AS n, avg(latency_ms) AS avg_ms, "
        "percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms "
        "FROM verdicts GROUP BY decision"
    )
    return [dict(r) for r in rows]
