"""Postgres connection pool. ALL queries are parameterized ($1, $2 ...) —
never f-strings — which prevents SQL injection by construction."""
import asyncpg
from app.config import settings

_pool: asyncpg.Pool | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,          -- bcrypt, never plaintext
    role TEXT NOT NULL DEFAULT 'analyst'  -- 'analyst' | 'admin'
);

CREATE TABLE IF NOT EXISTS verdicts (
    txn_id TEXT PRIMARY KEY,
    fraud_probability REAL NOT NULL,
    decision TEXT NOT NULL,               -- ALLOW | OTP_ONLY | BLOCK
    agent_scores JSONB NOT NULL,
    latency_ms INT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS audit_log (                 -- traceability
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    username TEXT,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INT NOT NULL,
    latency_ms INT NOT NULL,
    client_ip TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
"""


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(settings.postgres_dsn, min_size=2, max_size=10)
        async with _pool.acquire() as conn:
            await conn.execute(SCHEMA)
    return _pool


async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
