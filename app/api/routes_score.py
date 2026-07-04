"""Core scoring endpoints — all require authentication."""
import asyncio
from fastapi import APIRouter, Depends, HTTPException
from app.schemas.transaction import TransactionIn, VerdictOut
from app.security.auth import current_user
from app.core.orchestrator import score_transaction
from app.core.otp import (OtpEvent, get_otp_status, resolve_otp, send_otp,
                          verify_otp)
from app.data.repositories import VerdictRepository

router = APIRouter(tags=["scoring"], dependencies=[Depends(current_user)])
verdicts = VerdictRepository()


@router.post("/score", response_model=VerdictOut)
async def score(txn: TransactionIn):
    return await score_transaction(txn)


@router.post("/score/batch", response_model=list[VerdictOut])
async def score_batch(txns: list[TransactionIn]):
    """Score up to 500 transactions concurrently."""
    if len(txns) > 500:
        raise HTTPException(422, "max 500 transactions per batch")
    return list(await asyncio.gather(*(score_transaction(t) for t in txns)))


@router.get("/verdict/{txn_id}")
async def get_verdict(txn_id: str):
    row = await verdicts.get(txn_id)
    if row is None:
        raise HTTPException(404, "verdict not found")
    return dict(row)


@router.post("/otp/resolve")
async def otp_resolve(event: dict):
    e = OtpEvent(
        channel_1_status=str(event.get("channel_1_status", "PENDING")),
        channel_2_status=event.get("channel_2_status"),
        sim_swap_suspected=bool(event.get("sim_swap_suspected", False)),
        attempt_count_ch1=int(event.get("attempt_count_ch1", 0)),
        attempt_count_ch2=int(event.get("attempt_count_ch2", 0)),
    )
    return {"final_decision": resolve_otp(e)}


@router.post("/otp/send")
async def otp_send(body: dict):
    """Generate an OTP and queue its dispatch (responds in milliseconds;
    delivery runs in the background over the pooled SMTP connection).
    Email is the primary channel; SMS is attempted only when
    SMS_ENABLED=true and a phone is provided (auto-normalized to E.164).

    Request:
      txn_id        (str)  - transaction to protect (required)
      email         (str)  - email address (required — primary channel)
      phone         (str)  - phone number for optional SMS
      sim_swap      (bool) - suspected SIM swap (default false)

    On SIM swap: SMS suppressed; one email carries the alert + OTP.
    Returns the queued channels and the OTP TTL.
    """
    missing = {"txn_id", "email"} - set(body.keys())
    if missing:
        raise HTTPException(422, f"missing fields: {missing}")

    return await send_otp(
        txn_id=body["txn_id"],
        phone=str(body.get("phone") or ""),
        email=body["email"],
        sim_swap=bool(body.get("sim_swap", False)),
    )


@router.get("/otp/status/{txn_id}")
async def otp_status(txn_id: str):
    """Challenge status for UI delivery feedback (code never returned):
    active flag, channels delivered, per-channel verification, attempts
    used, and remaining TTL."""
    return await get_otp_status(txn_id)


@router.post("/otp/verify")
async def otp_verify(body: dict):
    """Verify a submitted OTP code.

    Request:
      txn_id    (str)  - transaction id
      code      (str)  - 6-digit OTP
      channel   (str)  - "email" (default) or "sms"; legacy "ch1"/"ch2" accepted

    Returns verified status + final_decision:
      ALLOWED / PENDING / BLOCKED / ESCALATED
    """
    missing = {"txn_id", "code"} - set(body.keys())
    if missing:
        raise HTTPException(422, f"missing fields: {missing}")
    return await verify_otp(
        txn_id=body["txn_id"],
        code=str(body["code"]),
        channel=str(body.get("channel", "email")),
    )