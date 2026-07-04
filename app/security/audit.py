"""Traceability: every request gets a UUID request-id, is timed,
and is written to the audit_log table + structured app log."""
import logging
import time
import uuid
import jwt as pyjwt
from starlette.middleware.base import BaseHTTPMiddleware
from app.config import settings
from app.data.repositories import AuditRepository

log = logging.getLogger("audit")
audit_repo = AuditRepository()


class AuditMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Request-ID"] = request_id

        username = None
        auth = request.headers.get("authorization", "")
        if auth.startswith("Bearer "):
            try:
                username = pyjwt.decode(
                    auth[7:], settings.jwt_secret, algorithms=["HS256"]
                ).get("sub")
            except pyjwt.InvalidTokenError:
                pass

        try:
            await audit_repo.log(
                request_id, username, request.method, request.url.path,
                response.status_code, latency_ms,
                request.client.host if request.client else None,
            )
        except Exception:                       # audit must never break requests
            log.exception("audit write failed")

        log.info("rid=%s user=%s %s %s -> %s in %dms",
                 request_id, username, request.method, request.url.path,
                 response.status_code, latency_ms)
        return response
