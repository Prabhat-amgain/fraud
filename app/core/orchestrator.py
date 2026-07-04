"""Orchestrator: fan-out all agents concurrently (asyncio.gather),
synthesize, persist verdict. This IS the application-layer entry point.
"""
import asyncio
import logging
import time
from app.agents.registry import get_agents
from app.core.synthesis import synthesize
from app.data.repositories import VerdictRepository
from app.schemas.transaction import TransactionIn, VerdictOut

logger = logging.getLogger(__name__)
verdict_repo = VerdictRepository()


async def score_transaction(txn: TransactionIn, persist: bool = True) -> VerdictOut:
    start = time.perf_counter()
    sim_swap = txn.sim_swap_suspected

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

    # Fire-and-forget OTP / SIM-swap notifications (non-blocking)
    asyncio.ensure_future(_handle_otp_interlock(txn, decision, sim_swap, agent_scores))

    return VerdictOut(txn_id=txn.txn_id, fraud_probability=probability,
                      decision=decision, agent_scores=agent_scores,
                      latency_ms=latency_ms)


async def _handle_otp_interlock(txn: TransactionIn, decision: str,
                                 sim_swap: bool, agent_scores: dict):
    """Dispatch OTP or SIM-swap alerts without slowing the scoring response."""
    try:
        from app.core.otp import send_otp

        has_contact = txn.phone or txn.email

        if sim_swap:
            if txn.email:
                # ONE combined alert + OTP email; SMS suppressed (untrusted).
                result = await send_otp(txn.txn_id, txn.phone or "",
                                        txn.email, sim_swap=True)
                logger.info("SIM swap alert+OTP for %s queued via %s", txn.txn_id,
                            "+".join(result.get("channels", [])) or "none")
            else:
                logger.warning("SIM swap on %s but no email to alert", txn.txn_id)
            return

        if decision in ("OTP_ONLY", "BLOCK") and has_contact:
            result = await send_otp(txn.txn_id, txn.phone or "",
                                    txn.email or "")
            logger.info("OTP for %s queued via %s", txn.txn_id,
                        "+".join(result.get("channels", [])) or "none")

    except Exception as exc:
        logger.error("OTP interlock failed for %s: %s", txn.txn_id, exc)