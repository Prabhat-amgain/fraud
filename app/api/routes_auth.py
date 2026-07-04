"""Client-facing auth endpoints (login + admin-only user creation)."""
from fastapi import APIRouter, Depends, HTTPException, status
from app.schemas.transaction import LoginIn, TokenOut
from app.security.auth import hash_password, verify_password, create_token, require_admin
from app.data.repositories import UserRepository

router = APIRouter(prefix="/auth", tags=["auth"])
users = UserRepository()


@router.post("/login", response_model=TokenOut)
async def login(body: LoginIn):
    row = await users.get_by_username(body.username)
    # constant-shape error: never reveal whether username or password was wrong
    if row is None or not verify_password(body.password, row["password_hash"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    return TokenOut(access_token=create_token(row["username"], row["role"]))


@router.post("/users", status_code=201, dependencies=[Depends(require_admin)])
async def create_user(body: LoginIn, role: str = "analyst"):
    if role not in ("analyst", "admin"):
        raise HTTPException(422, "role must be analyst or admin")
    await users.create(body.username, hash_password(body.password), role)
    return {"created": body.username, "role": role}
