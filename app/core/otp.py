"""OTP interlock: dual-channel state machine + live OTP send/verify.

Dataset state machine (stateless — used for otp_submission replay):
  both channels VERIFIED -> ALLOWED; any FAILED/EXPIRED -> BLOCKED;
  sim_swap_suspected -> ESCALATED always (overrides everything).

Live OTP flow (stateful via Redis):
  send_otp()   -> generates a 6-digit code, stores it in Redis, and returns
                  IMMEDIATELY; EMAIL (primary) and SMS (optional) dispatch
                  in a background task. SMTP submission takes ~2s (Gmail
                  DATA acceptance) — the caller never waits for it. When
                  dispatch completes, the Redis record is reconciled to the
                  channels that actually delivered — only those must verify
                  (and if nothing delivered, the challenge is revoked).
  verify_otp() -> checks the code, tracks attempts, resolves the decision:
                  ALLOWED once every delivered channel is verified (the key
                  is then deleted — codes are one-time use), PENDING while
                  a channel is outstanding, ESCALATED on brute force.
  On SIM swap  -> SMS suppressed; ONE email carrying alert + OTP.
"""
import asyncio
import json
import logging
from dataclasses import dataclass
from app.data.redis_client import get_redis
from app.core.notification import (_gen_otp, email_configured,
                                   normalize_phone, send_otp_dual,
                                   sms_configured)

logger = logging.getLogger(__name__)
OTP_TTL = 300  # 5 minutes
MAX_ATTEMPTS = 3

# legacy channel aliases (dataset naming) -> live channel names
CHANNEL_ALIASES = {"ch1": "email", "ch2": "sms"}


@dataclass
class OtpEvent:
    channel_1_status: str            # VERIFIED | EXPIRED | FAILED | PENDING
    channel_2_status: str | None
    sim_swap_suspected: bool = False
    attempt_count_ch1: int = 0
    attempt_count_ch2: int = 0


def resolve_otp(e: OtpEvent) -> str:
    """Dataset-semantics resolver (ALLOWED / BLOCKED / ESCALATED only)."""
    if e.sim_swap_suspected:
        return "ESCALATED"
    if e.attempt_count_ch1 >= 3 or e.attempt_count_ch2 >= 3:
        return "ESCALATED"
    statuses = [e.channel_1_status] + ([e.channel_2_status] if e.channel_2_status else [])
    if any(s in ("FAILED", "EXPIRED") for s in statuses):
        return "BLOCKED"
    if all(s == "VERIFIED" for s in statuses):
        return "ALLOWED"
    return "BLOCKED"


# in-flight dispatch tasks by txn_id (observability + deterministic tests)
_dispatch_tasks: dict[str, asyncio.Task] = {}


async def send_otp(txn_id: str, phone: str, email: str,
                   sim_swap: bool = False) -> dict:
    """Generate + store OTP codes and return immediately;
    dispatch runs in the background (SMTP submission alone is ~2s — never
    worth blocking the caller). "channels" in the response = queued.

    Normal flow: SAME code goes to both email and SMS — enter it once to
    verify both channels, no need to choose which to verify.
    On SIM swap: DISTINCT codes per channel — the SMS code acts as a
    canary (see verify_otp)."""
    channels = []
    if email and email_configured():
        channels.append("email")
    if phone and sms_configured() and normalize_phone(phone):
        channels.append("sms")

    if not channels:
        logger.warning("OTP for %s: no usable channel (email=%r phone=%r)",
                       txn_id, email, phone)
        return {"email": False, "sms": False, "channels": [],
                "queued": False, "stored": False, "ttl_seconds": 0}

    r = get_redis()
    # Normal: same code for both channels. SIM swap: distinct codes.
    code = _gen_otp()
    if sim_swap:
        codes = {c: _gen_otp() for c in channels}
    else:
        codes = {c: code for c in channels}
    key = f"otp:{txn_id}"
    pipe = r.pipeline()
    pipe.set(key, json.dumps({
        "codes": codes,
        "attempts": 0,
        "sent": channels,                    # reconciled after dispatch
        "verified": {c: False for c in channels},
        "sim_swap": sim_swap,
        "same_code": not sim_swap,
    }))
    pipe.expire(key, OTP_TTL)
    await pipe.execute()

    task = asyncio.create_task(
        _dispatch_and_reconcile(txn_id, phone, email, codes, sim_swap, channels))
    _dispatch_tasks[txn_id] = task
    task.add_done_callback(lambda _t: _dispatch_tasks.pop(txn_id, None))

    return {"email": "email" in channels, "sms": "sms" in channels,
            "channels": channels, "queued": True, "stored": True,
            "ttl_seconds": OTP_TTL}


async def _dispatch_and_reconcile(txn_id: str, phone: str, email: str,
                                  codes: dict, sim_swap: bool,
                                  queued: list) -> dict:
    """Deliver the OTP codes, then shrink the challenge to the channels
    that actually delivered (revoking it entirely if none did)."""
    try:
        results = await send_otp_dual(phone, email, codes, sim_swap=sim_swap)
    except Exception as exc:                  # defensive: never crash the loop
        logger.error("OTP dispatch crashed for %s: %s", txn_id, exc)
        results = {"email": False, "sms": False, "channels": []}
    delivered = results.get("channels", [])
    if set(delivered) == set(queued):
        return results

    r = get_redis()
    key = f"otp:{txn_id}"
    raw = await r.get(key)
    if raw is None:                           # expired/burned meanwhile
        return results
    if not delivered:
        await r.delete(key)
        logger.warning("OTP for %s revoked: no channel delivered", txn_id)
        return results
    data = json.loads(raw)
    data["sent"] = delivered
    data["verified"] = {c: data["verified"].get(c, False) for c in delivered}
    await r.set(key, json.dumps(data), keepttl=True)
    logger.info("OTP for %s reconciled to delivered channels %s",
                txn_id, delivered)
    return results


async def wait_for_dispatch(txn_id: str) -> dict | None:
    """Await the background dispatch for txn_id (used by tests/ops)."""
    task = _dispatch_tasks.get(txn_id)
    return await task if task else None


async def get_otp_status(txn_id: str) -> dict:
    """Challenge status for UI feedback. NEVER returns the code itself."""
    r = get_redis()
    key = f"otp:{txn_id}"
    dispatching = txn_id in _dispatch_tasks
    raw = await r.get(key)
    if raw is None:
        return {"active": False, "dispatching": dispatching}
    data = json.loads(raw)
    ttl = await r.ttl(key)
    return {
        "active": True,
        "dispatching": dispatching,           # delivery still in flight
        "channels_sent": data["sent"],
        "verified": data["verified"],
        "attempts_used": data["attempts"],
        "sim_swap": data.get("sim_swap", False),
        "same_code": data.get("same_code", False),
        "ttl_seconds": max(int(ttl), 0),
    }


async def verify_otp(txn_id: str, code: str, channel: str = "email") -> dict:
    """Verify a submitted code.

    Normal flow (same_code): the SAME code was sent to both email and SMS.
    Entering it once verifies EVERY delivered channel — transaction released.
    SIM swap (distinct codes): each channel has its own code; the SMS code
    is a canary — entering it proves attacker holds the swapped SIM.

    final_decision: ALLOWED   — every delivered channel verified (key burned)
                    PENDING   — code accepted / wrong code, attempts remain
                    BLOCKED   — no active challenge (expired or never sent)
                    ESCALATED — brute-force attempts, or SIM-swap challenge
    """
    channel = CHANNEL_ALIASES.get(channel, channel)
    r = get_redis()
    key = f"otp:{txn_id}"
    raw = await r.get(key)
    if raw is None:
        return {"verified": False, "reason": "EXPIRED", "final_decision": "BLOCKED"}

    data = json.loads(raw)

    if channel not in data["verified"]:
        return {"verified": False, "reason": "CHANNEL_NOT_DISPATCHED",
                "channel": channel,
                "channels_sent": data["sent"],
                "final_decision": "PENDING"}

    data["attempts"] += 1

    if data["attempts"] > MAX_ATTEMPTS:
        await r.delete(key)
        return {"verified": False, "reason": "EXCEEDED_ATTEMPTS",
                "final_decision": "ESCALATED"}

    # Check the code against the submitted channel
    if data["codes"].get(channel) != code:
        await r.set(key, json.dumps(data), keepttl=True)
        remaining = MAX_ATTEMPTS - data["attempts"]
        return {"verified": False, "reason": "INVALID",
                "attempts_remaining": remaining,
                "final_decision": "PENDING"}

    # Same-code mode: one code verifies ALL delivered channels
    if data.get("same_code"):
        for c in data["verified"]:
            data["verified"][c] = True
    else:
        data["verified"][channel] = True

    awaiting = [c for c in data["sent"] if not data["verified"][c]]

    if data.get("sim_swap"):
        # Never auto-allow on SIM swap; keep the challenge alive so BOTH
        # channels can be observed — the verification pattern is evidence
        # for the analyst. Whoever enters the SMS code holds the swapped
        # SIM: that's the canary tripping.
        await r.set(key, json.dumps(data), keepttl=True)
        canary = channel == "sms"
        if canary:
            logger.warning("SIM-swap CANARY TRIPPED on %s: SMS code entered "
                           "— submitter holds the suspect SIM", txn_id)
        return {"verified": True, "channel": channel,
                "final_decision": "ESCALATED",
                "reason": "SIM_SWAP_CANARY_TRIPPED" if canary else "SIM_SWAP_REVIEW",
                "evidence": data["verified"]}

    if not awaiting:
        await r.delete(key)  # one-time use: burn the codes on success
        return {"verified": True, "channel": channel,
                "final_decision": "ALLOWED"}

    await r.set(key, json.dumps(data), keepttl=True)
    return {"verified": True, "channel": channel,
            "awaiting": awaiting, "final_decision": "PENDING"}
