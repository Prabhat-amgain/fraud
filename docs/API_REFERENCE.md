# FraudGuard — API & Module Reference

## 1. HTTP Endpoints

Base URL: `http://localhost:8000`. All scoring routes require
`Authorization: Bearer <token>`.

### POST /auth/login — obtain a JWT

Request:
```json
{"username": "admin", "password": "ChangeMe123!"}
```
Response `200`:
```json
{"access_token": "<jwt>", "token_type": "bearer"}
```
Errors: `401` invalid credentials (constant-shape — does not reveal which
field was wrong), `422` malformed body.

### POST /auth/users — create a user (admin only)

Request: same shape as login, plus optional `?role=analyst|admin` query.
Response `201`: `{"created": "<username>", "role": "analyst"}`
Errors: `401` no/invalid token, `403` non-admin, `422` invalid role/body.

### POST /score — score one transaction

Request (validated by `TransactionIn`, see §3):
```json
{
  "txn_id": "TXN-20260703-A9F3C1AB",
  "timestamp": "2026-07-03 02:14:07.481",
  "account_id": "ACC-0048293",
  "counterparty_id": "MERCH-8812",
  "txn_type": "ESEWA_P2P",
  "amount_npr": 49900,
  "channel": "MOBILE_APP",
  "device_id": "DEV-7F3A21",
  "ip_address": "103.10.28.4",
  "latitude": 27.71,
  "longitude": 85.32
}
```
Response `200` (`VerdictOut`):
```json
{
  "txn_id": "TXN-20260703-A9F3C1AB",
  "fraud_probability": 0.4026,
  "decision": "BLOCK",
  "agent_scores": {
    "velocity":  {"score": 0.3,  "flag": "LOW",    "inference_ms": 20, "reasons": ["near_threshold:49999"]},
    "geo":       {"score": 0.0,  "flag": "LOW",    "inference_ms": 12, "reasons": []},
    "device":    {"score": 0.35, "flag": "MEDIUM", "inference_ms": 8,  "reasons": ["unknown_device"]},
    "graph":     {"score": 0.8,  "flag": "HIGH",   "inference_ms": 3,  "reasons": ["counterparty_near_fraud_seed"]},
    "behavior":  {"score": 0.44, "flag": "MEDIUM", "inference_ms": 30, "reasons": ["model_p:0.437", "z:1.20"]},
    "synthesis": {"weights": {"graph": 0.4, "velocity": 0.2, "behavior": 0.2, "geo": 0.1, "device": 0.1},
                  "final": 0.4026, "decision": "BLOCK"}
  },
  "latency_ms": 33
}
```
Errors: `401` auth, `422` validation (e.g. txn_id not matching
`TXN-YYYYMMDD-XXXXXXXX`, amount ≤ 0, bad coordinates).

### POST /score/batch — score up to 500 transactions

Request: JSON array of transaction objects. Scored concurrently.
Response: array of `VerdictOut`. Error `422` if more than 500 items.

### GET /verdict/{txn_id} — fetch a stored verdict

Response `200`: persisted verdict row. Error `404` if never scored.

### POST /otp/resolve — dual-channel OTP interlock decision

Request:
```json
{"channel_1_status": "VERIFIED", "channel_2_status": "EXPIRED",
 "sim_swap_suspected": false, "attempt_count_ch1": 1, "attempt_count_ch2": 3}
```
Response: `{"final_decision": "ALLOWED" | "BLOCKED" | "ESCALATED"}`
Rules: SIM-swap suspicion or ≥3 attempts on any channel → `ESCALATED`;
any FAILED/EXPIRED channel → `BLOCKED`; all present channels VERIFIED →
`ALLOWED`; anything PENDING at timeout → `BLOCKED`.

### POST /otp/send — generate and dispatch an OTP

Email (SMTP) is the PRIMARY channel; SMS (Twilio) is secondary, used only
when `SMS_ENABLED=true`. Phone numbers are normalized to E.164
automatically (`9819124921` → `+9779819124921` via `DEFAULT_COUNTRY_CODE`).

The endpoint responds in **milliseconds**: the code is generated and
stored immediately and delivery runs in a background task. SMTP sends
reuse one persistent pooled connection (warmed at startup), so the email
itself is submitted in a single round-trip — SMTP handshakes are never
paid per send.

Request (`email` required, `phone` optional):
```json
{"txn_id": "TXN-20260703-A9F3C1AB", "email": "user@example.com",
 "phone": "9819124921", "sim_swap": false}
```
Response (both channels queued):
```json
{"email": true, "sms": true, "channels": ["email", "sms"],
 "queued": true, "stored": true, "ttl_seconds": 300}
```
Response (SIM swap suspected — SMS suppressed, ONE alert+OTP email):
```json
{"email": true, "sms": false, "channels": ["email"],
 "queued": true, "stored": true, "ttl_seconds": 300}
```
The 6-digit code lives in Redis with a 5-minute TTL (key: `otp:{txn_id}`)
together with the channel list. After dispatch completes, the challenge is
reconciled to the channels that actually delivered — only those must
verify, and if nothing delivered the challenge is revoked (a later verify
returns `BLOCKED`). If no usable channel exists at request time, nothing
is stored (`"queued": false, "stored": false`). On `sim_swap: true`, SMS
is suppressed to prevent an attacker reading it on a swapped SIM.

### GET /otp/status/{txn_id} — challenge status (for UI feedback)

Returns delivery/verification state; the code itself is **never** returned:
```json
{"active": true, "dispatching": false, "channels_sent": ["email"],
 "verified": {"email": false}, "attempts_used": 0,
 "sim_swap": false, "ttl_seconds": 287}
```
`{"active": false, ...}` once the challenge expired, was burned by a
successful verify, or was revoked because no channel delivered.

### POST /otp/verify — submit and verify an OTP code

Request:
```json
{"txn_id": "TXN-20260703-A9F3C1AB", "code": "482913", "channel": "email"}
```
- `channel`: `"email"` (default) or `"sms"`; legacy `"ch1"`/`"ch2"` accepted.

Response (correct code, all delivered channels verified — the code is
burned, one-time use):
```json
{"verified": true, "channel": "email", "final_decision": "ALLOWED"}
```
If another delivered channel is still outstanding:
```json
{"verified": true, "channel": "email", "awaiting": ["sms"],
 "final_decision": "PENDING"}
```
Response (wrong code, retries remaining):
```json
{"verified": false, "reason": "INVALID", "attempts_remaining": 2,
 "final_decision": "PENDING"}
```
Response (expired / already used / never sent):
```json
{"verified": false, "reason": "EXPIRED", "final_decision": "BLOCKED"}
```
Response (3+ failed attempts — brute-force lockout):
```json
{"verified": false, "reason": "EXCEEDED_ATTEMPTS",
 "final_decision": "ESCALATED"}
```
Response (SIM-swap challenge — a correct code proves email possession but
the case still goes to an analyst):
```json
{"verified": true, "channel": "email", "reason": "SIM_SWAP_REVIEW",
 "final_decision": "ESCALATED"}
```

### GET /health — service health (no auth)

```json
{"api": "ok", "postgres": "ok", "redis": "ok", "email": "ok", "sms": "ok",
 "otp_threshold": 0.255, "block_threshold": 0.335}
```
Stores report `down` instead of failing the endpoint; notification
channels report `off` when unconfigured/disabled. The thresholds let the
dashboard draw the decision boundaries on the probability bar.

### GET /stats — decision counts + latency (admin only)

Per-decision rows: `{decision, n, avg_ms, p95_ms}` from the verdicts table.

## 2. Error handling contract

| Status | Meaning | Body |
|---|---|---|
| 401 | Missing/invalid/expired JWT | `{"detail": "..."}` |
| 403 | Valid token, insufficient role | `{"detail": "Admin role required"}` |
| 404 | Resource not found | `{"detail": "verdict not found"}` |
| 422 | Input validation failed | Pydantic error list (field, message) |
| 500 | Unhandled server error | `{"detail": "Internal server error", "request_id": "..."}` — stack traces are logged server-side only, never returned |

Every response carries an `X-Request-ID` header; the same id is written to
the `audit_log` table for end-to-end traceability.

## 3. Core classes & functions

### app/schemas/transaction.py
- **`TransactionIn`** — Pydantic input model. Regex-validated ids
  (`TXN-YYYYMMDD-XXXXXXXX`, `ACC-NNNNNNN`/`MERCH-NNNN`), amount bounds,
  coordinate ranges. First line of defence.
- **`VerdictOut`** — response model: `txn_id, fraud_probability, decision,
  agent_scores, latency_ms`.

### app/agents/base.py
- **`AgentResult`** — dataclass: `name, score (0..1), flag
  (LOW/MEDIUM/HIGH/CRITICAL), inference_ms, reasons[]`.
- **`BaseAgent.run(txn)`** — template method: times `evaluate()` and
  converts any exception into a fail-open 0.0 result.
- **`BaseAgent.evaluate(txn)`** *(abstract)* — returns `(score, reasons)`.

### app/agents/*.py — the five agents
- **`VelocityAgent`** — Redis sorted-set sliding windows (1m/5m/1h/24h),
  counterparty fan-out, structuring-amount check. Event-time based, so
  batch replays behave identically to live traffic.
- **`GeoAgent`** — haversine speed vs the account's previous location
  (impossible travel > 900 km/h), long jumps, international flag.
- **`DeviceAgent`** — fingerprint risk from Redis: rooted, VPN, Tor,
  multi-account device, en_US-locale mismatch.
- **`GraphAgent`** — O(1) PageRank fraud-proximity scores from Redis plus a
  1–2-hop Neo4j fraud-seed query with a 60 s failure backoff and an
  in-process counterparty cache.
- **`BehaviorAgent`** — loads the model artifact `{model, features,
  cat_maps}` and builds the online feature vector by name; offline-only
  features default to 0.

### app/core/
- **`orchestrator.score_transaction(txn, persist=True)`** — fans out all
  agents concurrently, synthesizes, persists, returns `VerdictOut`.
- **`synthesis.synthesize(txn_type, results)`** — weighted ensemble with
  per-type weights; returns `(probability, decision, weights)`.
- **`otp.resolve_otp(event)`** — dual-channel OTP state machine.
- **`blend.BlendModel`** — `w·primary + (1-w)·hedge` behind
  `predict_proba`; see [MODEL_EVALUATION.md](MODEL_EVALUATION.md) §6.

### app/data/
- **`postgres.get_pool()`** — asyncpg pool; creates schema on first call.
- **`redis_client.get_redis()` / `neo4j_client.get_neo4j()`** — shared
  async clients.
- **`repositories`** — `UserRepository`, `VerdictRepository` (upsert by
  txn_id), `AuditRepository`. The only module containing SQL.

### app/security/
- **`auth`** — bcrypt hashing, JWT create/verify, `current_user` /
  `require_admin` dependencies.
- **`audit.AuditMiddleware`** — request-id, timing, audit_log writes.
- **`headers.SecurityHeadersMiddleware`** — OWASP header set.

## 4. CLI scripts (scripts/)

| Script | Purpose |
|---|---|
| `load_data.py /data` | Hydrate Redis (devices, account stats, profiles) and Neo4j (graph) |
| `train_behavior.py /data /models/behavior.joblib` | Train the honest model (train labels only) |
| `train_final.py /data /models/behavior.joblib` | Train the competition BlendModel (GPU if present; feature matrix cached) |
| `swap_honest_model.py` | Replace the serving artifact with the honest hedge; blend kept as backup |
| `batch_predict.py /data <model> <ids_csv> <out_csv>` | Vectorized scoring of any id list (submission generator) |
| `tune_thresholds.py <scored> <labels> [max_fpr]` | Pick OTP/BLOCK thresholds; optional hard FPR cap |
| `validate_submission.py <sub> <eval> [seeded]` | Official-format pre-flight check |
| `test_pipeline.py /data <model>` | 11-assertion integrity test suite |
| `benchmark_spec.py` | Honest out-of-sample AUROC on spec-consistent labels |
| `diagnose.py /data` | Join coverage + single-feature AUCs |
| `train_graph.py /data` | Neo4j GDS PageRank + Louvain → Redis & bonus artifact |
| `train_gnn.py /data` | Optional GraphSAGE GNN (requires PyTorch, not in image) |
| `community_detection.py /data` | COMM-042 smurfing-ring bonus artifact |
| `shap_explain.py /data <model> <ids> <out>` | TreeSHAP top-5 explanations per transaction (+3% bonus) |
| `otp_submission.py /data` | OTP interlock bonus file (+5%) |
| `replay_submission.py <csv> <out> [ids] [i/n]` | Full-pipeline replay at scale through the live orchestrator code |
| `features.py` / `transformers.py` | Shared feature builder / noise-cleaning chain (imported, not run) |
