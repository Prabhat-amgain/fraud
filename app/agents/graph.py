"""Graph agent: GNN scores are computed OFFLINE (scripts/train) and cached in
Redis as gnn:{account_id} -> score. Runtime = O(1) lookup + optional 1-hop
Neo4j fraud-seed proximity check. Keeps latency tiny.
"""
import time
from app.agents.base import BaseAgent
from app.data.redis_client import get_redis
from app.data.neo4j_client import get_neo4j
from app.schemas.transaction import TransactionIn

SEED_QUERY = """
MATCH (a:Account {id: $acc})-[:SENT*1..2]->(b:Account {is_fraud_seed: true})
RETURN count(b) AS hits LIMIT 1
"""


class GraphAgent(BaseAgent):
    name = "graph"

    def __init__(self):
        self._prox_cache: dict[str, bool] = {}     # counterparty -> near fraud seed
        self._neo4j_down_until: float = 0.0        # backoff after failures

    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        r = get_redis()
        score, reasons = 0.0, []

        src = await r.get(f"gnn:{txn.account_id}")
        dst = await r.get(f"gnn:{txn.counterparty_id}")
        if src:
            score = max(score, float(src)); reasons.append(f"gnn_src:{src}")
        if dst:
            score = max(score, float(dst) * 0.9); reasons.append(f"gnn_dst:{dst}")

        cp = txn.counterparty_id
        if cp in self._prox_cache:
            if self._prox_cache[cp]:
                score = max(score, 0.8); reasons.append("counterparty_near_fraud_seed")
        elif time.time() >= self._neo4j_down_until:
            try:
                driver = get_neo4j()
                async with driver.session() as s:
                    rec = await (await s.run(SEED_QUERY, acc=cp)).single()
                    hit = bool(rec and rec["hits"] > 0)
                    if len(self._prox_cache) < 500_000:
                        self._prox_cache[cp] = hit
                    if hit:
                        score = max(score, 0.8)
                        reasons.append("counterparty_near_fraud_seed")
            except Exception:
                self._neo4j_down_until = time.time() + 60   # back off 60s
                reasons.append("neo4j_unavailable")
        return min(score, 1.0), reasons
