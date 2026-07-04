"""OTP interlock: dual-channel state machine.
Rules: both channels VERIFIED -> ALLOWED; any FAILED/EXPIRED -> BLOCKED;
sim_swap_suspected -> ESCALATED always (overrides everything).
"""
from dataclasses import dataclass


@dataclass
class OtpEvent:
    channel_1_status: str            # VERIFIED | EXPIRED | FAILED | PENDING
    channel_2_status: str | None
    sim_swap_suspected: bool = False
    attempt_count_ch1: int = 0
    attempt_count_ch2: int = 0


def resolve_otp(e: OtpEvent) -> str:
    if e.sim_swap_suspected:
        return "ESCALATED"
    if e.attempt_count_ch1 >= 3 or e.attempt_count_ch2 >= 3:
        return "ESCALATED"                       # brute-force pattern
    statuses = [e.channel_1_status] + ([e.channel_2_status] if e.channel_2_status else [])
    if any(s in ("FAILED", "EXPIRED") for s in statuses):
        return "BLOCKED"
    if all(s == "VERIFIED" for s in statuses):
        return "ALLOWED"
    return "BLOCKED"                             # PENDING at timeout = blocked
