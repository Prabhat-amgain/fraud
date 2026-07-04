"""FraudGuard API — application entry point.

Layered architecture:
  CLIENT LAYER      -> any HTTP client / demo UI (talks JSON to these routes)
  APPLICATION LAYER -> app/api + app/core + app/agents (business logic)
  DATA LAYER        -> app/data (Postgres, Redis, Neo4j behind repositories)
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from app.api import routes_auth, routes_score, routes_admin
from app.security.headers import SecurityHeadersMiddleware
from app.security.audit import AuditMiddleware
from app.security.auth import hash_password
from app.data.postgres import get_pool, close_pool
from app.data.repositories import UserRepository

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB schema, seed the demo admin, warm the agent stack."""
    await get_pool()
    # Seed admin account. Password comes from ADMIN_PASSWORD env in production.
    admin_pw = os.environ.get("ADMIN_PASSWORD", "ChangeMe123!")
    await UserRepository().create("admin", hash_password(admin_pw), "admin")
    # Warm-up: loading the behavior-model artifact and opening the Redis
    # connection here keeps the first scored transaction as fast as the rest.
    from app.agents.registry import get_agents
    from app.data.redis_client import get_redis
    from app.core.notification import warm_smtp_pool
    get_agents()
    try:
        await get_redis().ping()
    except Exception:
        log.warning("redis unreachable at startup — velocity/device agents will fail open")
    # SMTP handshake is ~1-2s; pay it now so the first OTP email is fast.
    asyncio.ensure_future(warm_smtp_pool())
    log.info("startup complete")
    yield
    await close_pool()


app = FastAPI(title="FraudGuard — Agentic Fraud Detection", version="1.0.0",
              lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(AuditMiddleware)


@app.get("/", include_in_schema=False)
async def dashboard():
    """Serve the demo dashboard (single self-contained HTML page)."""
    path = os.path.join(os.path.dirname(__file__), "..", "demo", "dashboard.html")
    return FileResponse(path)

app.include_router(routes_auth.router)
app.include_router(routes_score.router)
app.include_router(routes_admin.router)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Error handling: never leak stack traces or internals to the client."""
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500,
                        content={"detail": "Internal server error",
                                 "request_id": request.headers.get("X-Request-ID")})
