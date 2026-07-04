"""Repository pattern: the ONLY place raw SQL lives.
Application layer never touches the database directly."""
import json
from app.data.postgres import get_pool


class UserRepository:
    async def get_by_username(self, username: str):
        pool = await get_pool()
        return await pool.fetchrow(
            "SELECT id, username, password_hash, role FROM users WHERE username = $1",
            username,
        )

    async def create(self, username: str, password_hash: str, role: str = "analyst"):
        pool = await get_pool()
        await pool.execute(
            "INSERT INTO users (username, password_hash, role) VALUES ($1, $2, $3) "
            "ON CONFLICT (username) DO UPDATE SET "
            "password_hash = EXCLUDED.password_hash, role = EXCLUDED.role",
            username, password_hash, role,
        )


class VerdictRepository:
    async def save(self, txn_id: str, probability: float, decision: str,
                   agent_scores: dict, latency_ms: int):
        pool = await get_pool()
        await pool.execute(
            "INSERT INTO verdicts (txn_id, fraud_probability, decision, agent_scores, latency_ms) "
            "VALUES ($1, $2, $3, $4, $5) ON CONFLICT (txn_id) DO UPDATE SET "
            "fraud_probability = EXCLUDED.fraud_probability, decision = EXCLUDED.decision, "
            "agent_scores = EXCLUDED.agent_scores, latency_ms = EXCLUDED.latency_ms",
            txn_id, probability, decision, json.dumps(agent_scores), latency_ms,
        )

    async def get(self, txn_id: str):
        pool = await get_pool()
        return await pool.fetchrow("SELECT * FROM verdicts WHERE txn_id = $1", txn_id)


class AuditRepository:
    async def log(self, request_id: str, username: str | None, method: str,
                  path: str, status_code: int, latency_ms: int, client_ip: str | None):
        pool = await get_pool()
        await pool.execute(
            "INSERT INTO audit_log (request_id, username, method, path, status_code, latency_ms, client_ip) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7)",
            request_id, username, method, path, status_code, latency_ms, client_ip,
        )
