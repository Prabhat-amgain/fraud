"""STRATEGY PATTERN: every agent implements the same interface, so the
orchestrator can run any set of agents interchangeably and in parallel.
Add a new agent = one new file + one registry line. No other code changes.
"""
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from app.schemas.transaction import TransactionIn


@dataclass
class AgentResult:
    name: str
    score: float                       # 0.0 (clean) .. 1.0 (fraud)
    flag: str                          # LOW | MEDIUM | HIGH | CRITICAL
    inference_ms: int
    reasons: list[str] = field(default_factory=list)   # explainability

    @staticmethod
    def flag_for(score: float) -> str:
        if score >= 0.85: return "CRITICAL"
        if score >= 0.60: return "HIGH"
        if score >= 0.35: return "MEDIUM"
        return "LOW"


class BaseAgent(ABC):
    name: str = "base"

    async def run(self, txn: TransactionIn) -> AgentResult:
        """Template method: timing + fail-safe wrapper around evaluate()."""
        start = time.perf_counter()
        try:
            score, reasons = await self.evaluate(txn)
        except Exception as exc:       # a broken agent must NEVER kill scoring
            score, reasons = 0.0, [f"agent_error:{type(exc).__name__}"]
        ms = int((time.perf_counter() - start) * 1000)
        return AgentResult(self.name, round(score, 4),
                           AgentResult.flag_for(score), ms, reasons)

    @abstractmethod
    async def evaluate(self, txn: TransactionIn) -> tuple[float, list[str]]:
        """Return (score 0..1, list of human-readable reasons)."""
