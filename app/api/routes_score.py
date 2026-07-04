"""Core scoring endpoints — all require authentication."""
import asyncio
from fastapi import APIRouter, Depends, HTTPException
from app.schemas.transaction import TransactionIn, VerdictOut
from app.security.auth import current_user
from app.core.orchestrator import score_transaction
from app.core.otp import OtpEvent, resolve_otp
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
