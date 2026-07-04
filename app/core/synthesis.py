"""Synthesis agent: weighted ensemble of the five detection agents.

Weights are DYNAMIC per transaction type — smurfing rings favour eSewa P2P
(graph weight 0.40), account takeover shows up in geo for ATM withdrawals
(geo weight 0.35), and so on. Weights are normalised at runtime; decision
thresholds come from configuration (.env).
"""
from app.agents.base import AgentResult
from app.config import settings

DEFAULT_WEIGHTS = {"velocity": 0.20, "geo": 0.15, "device": 0.15,
                   "graph": 0.25, "behavior": 0.25}

# Per-txn_type weight overrides, chosen from the fraud profile of each
# channel (see docs/ARCHITECTURE.md — Design Decisions).
TYPE_WEIGHTS = {
    "ESEWA_P2P":     {"graph": 0.40, "velocity": 0.20, "behavior": 0.20, "geo": 0.10, "device": 0.10},
    "KHALTI_QR":     {"velocity": 0.30, "device": 0.25, "behavior": 0.25, "graph": 0.10, "geo": 0.10},
    "SWIFT_OUTWARD": {"geo": 0.30, "behavior": 0.30, "graph": 0.20, "velocity": 0.10, "device": 0.10},
    "ATM_WITHDRAWAL":{"geo": 0.35, "velocity": 0.25, "behavior": 0.25, "graph": 0.05, "device": 0.10},
}


def synthesize(txn_type: str, results: list[AgentResult]) -> tuple[float, str, dict]:
    """Combine agent scores into (probability, decision, weights_used).

    The probability is a pure weighted average — deliberately continuous.
    Hard escalation floors were removed because they collapse ~3% of scores
    onto a single value, which makes a hard false-positive-rate cap
    impossible to enforce via thresholds. Individual agent flags still
    surface in the verdict for analyst review.
    """
    weights = TYPE_WEIGHTS.get(txn_type, DEFAULT_WEIGHTS)
    total_w = sum(weights.get(r.name, 0.1) for r in results)
    final = sum(r.score * weights.get(r.name, 0.1) for r in results) / max(total_w, 1e-9)

    if final >= settings.block_threshold:
        decision = "BLOCK"
    elif final >= settings.otp_threshold:
        decision = "OTP_ONLY"
    else:
        decision = "ALLOW"
    return round(final, 4), decision, weights
