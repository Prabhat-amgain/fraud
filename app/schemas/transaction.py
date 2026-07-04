"""Input validation (Pydantic). Bad input is rejected with 422 BEFORE it
reaches any business logic or database — first line of injection defence.

Field names follow the Track-B data dictionary (DATA_DESCRIPTION_Track_B.md
§3.1). If the upstream schema ever changes, only this file and the agents'
feature extraction need to change.
"""
import re
from pydantic import BaseModel, Field, field_validator

TXN_ID_RE = re.compile(r"^TXN-\d{8}-[A-F0-9]{8}$", re.I)
ACC_ID_RE = re.compile(r"^(ACC-\d{7}|MERCH-\d{4})$", re.I)


class TransactionIn(BaseModel):
    txn_id: str
    timestamp: str
    account_id: str
    counterparty_id: str
    txn_type: str = Field(pattern=r"^[A-Z0-9_]{2,30}$")
    amount_npr: float = Field(gt=0, lt=1e10)
    channel: str = Field(pattern=r"^[A-Z_]{2,20}$")
    currency: str = Field(default="NPR", pattern=r"^[A-Z]{3}$")
    device_id: str | None = None
    ip_address: str | None = None
    auth_method: str | None = None
    is_international: bool = False
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    phone: str | None = None
    email: str | None = None
    sim_swap_suspected: bool = False

    @field_validator("txn_id")
    @classmethod
    def valid_txn_id(cls, v):
        if not TXN_ID_RE.match(v):
            raise ValueError("txn_id must match TXN-YYYYMMDD-XXXXXXXX")
        return v

    @field_validator("account_id", "counterparty_id")
    @classmethod
    def valid_account(cls, v):
        if not ACC_ID_RE.match(v):
            raise ValueError("account/counterparty id format invalid")
        return v


class VerdictOut(BaseModel):
    txn_id: str
    fraud_probability: float
    decision: str                       # ALLOW | OTP_ONLY | BLOCK
    agent_scores: dict
    latency_ms: int


class LoginIn(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
