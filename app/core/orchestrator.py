"""Orchestrator: fan-out all agents concurrently (asyncio.gather),
synthesize, persist verdict. This IS the application-layer entry point.
"""
import asyncio
import time
from app.agents.registry import get_agents
from app.core.synthesis import synthesize
from app.data.repositories import VerdictRepository
from app.schemas.transaction import TransactionIn, VerdictOut

verdict_repo = VerdictRepository()


async def score_transaction(txn: TransactionIn, persist: bool = True) -> VerdictOut:
    start = time.perf_counter()

    results = await asyncio.gather(*(a.run(txn) for a in get_agents()))
    probability, decision, weights = synthesize(txn.txn_type, results)

    latency_ms = int((time.perf_counter() - start) * 1000)
    agent_scores = {
        r.name: {"score": r.score, "flag": r.flag,
                 "inference_ms": r.inference_ms, "reasons": r.reasons}
        for r in results
    }
    agent_scores["synthesis"] = {"weights": weights, "final": probability,
                                 "decision": decision}

    if persist:
        await verdict_repo.save(txn.txn_id, probability, decision, agent_scores, latency_ms)
    return VerdictOut(txn_id=txn.txn_id, fraud_probability=probability,
                      decision=decision, agent_scores=agent_scores,
                      latency_ms=latency_ms)
