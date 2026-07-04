# FraudGuard — Architecture & System Design

## 1. System Design

FraudGuard follows a strict **3-layer architecture**: nothing in the
application layer touches a database directly, and nothing in the data
layer contains business logic.

```
┌──────────────────────────────────────────────────────────────────────┐
│ CLIENT LAYER                                                         │
│   Any HTTP client · demo dashboard (/) · batch replay scripts        │
│                     JSON over HTTPS, JWT bearer auth                 │
└───────────────────────────────┬──────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ APPLICATION LAYER (app/)                                             │
│                                                                      │
│  FastAPI routes (app/api)                                            │
│    /auth/*  /score  /score/batch  /verdict/{id}                      │
│    /otp/send  /otp/verify  /otp/status/{id}  /otp/resolve            │
│    /health  /stats                                                   │
│         │                                                            │
│         ▼                                                            │
│  Orchestrator (app/core/orchestrator.py) — asyncio.gather fan-out    │
│    ├── Velocity Agent   (Redis sliding windows)                      │
│    ├── Geo Agent        (impossible travel, Redis location state)    │
│    ├── Device Agent     (fingerprint risk, Redis cache)              │
│    ├── Graph Agent      (PageRank scores + Neo4j proximity query)    │
│    └── Behavior Agent   (ML model artifact, 80 features)             │
│         │                                                            │
│         ▼                                                            │
│  Synthesis (app/core/synthesis.py)                                   │
│    weighted ensemble, weights dynamic per txn_type                   │
│    → probability → ALLOW / OTP_ONLY / BLOCK                          │
│                                                                      │
│  Cross-cutting: SecurityHeadersMiddleware · AuditMiddleware · JWT    │
└───────────────────────────────┬──────────────────────────────────────┘
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│ DATA LAYER (app/data)                                                │
│   PostgreSQL  — verdicts (truth) + audit_log + users                 │
│   Redis       — velocity windows, device/profile caches, GNN scores  │
│   Neo4j       — money-movement graph (GDS: PageRank, Louvain)        │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. Data Flow

### 2.0 Basic workflow — what happens on one dashboard click

The dashboard is a thin viewer: it never talks to an agent, a model, or a
database — only to the JSON API. Everything below the first arrow is
server-side.

```
 ① analyst fills the form / clicks a preset  (demo/dashboard.html)
        │  POST /score  {txn_id, account, amount, txn_type, email, phone, …}
        ▼
 ② JWT auth + Pydantic validation
        ▼
 ③ orchestrator fans out to ALL FIVE agents in parallel (asyncio.gather)
      velocity · geo · device · graph · behavior(ML)
        ▼
 ④ synthesis: weighted ensemble (weights depend on txn_type)
      probability → ALLOW | OTP_ONLY | BLOCK   (thresholds from .env)
        ▼
 ⑤ verdict persisted to Postgres (+ audit trail) and returned as JSON:
      {fraud_probability, decision, agent_scores{score,flag,reasons,weights}}
        │
        ├─▶ ⑥ UI renders that JSON: decision stamp, probability bar with
        │     threshold ticks, per-agent cards + reasons, weight grid,
        │     session-history row  — no client-side scoring logic at all
        │
        └─▶ ⑦ side-effect (fire-and-forget, never delays the verdict):
              decision OTP_ONLY/BLOCK or SIM-swap → OTP stored in Redis,
              email (primary) + SMS (optional) dispatched in background
                        │
 ⑧ UI polls GET /otp/status/{txn_id} → "delivered via email + sms"
 ⑨ analyst/customer enters the 6-digit code → POST /otp/verify
      → ALLOWED (code burned) | PENDING | BLOCKED | ESCALATED
```

### 2.1 Live scoring (one transaction)

```
client ──POST /score──▶ auth (JWT) ──▶ Pydantic validation (422 on bad input)
    ──▶ orchestrator.score_transaction()
            │  asyncio.gather — all five agents in parallel
            │    velocity: ZADD/ZCOUNT on vel:{account} (event-time windows)
            │    geo:      haversine vs geo:{account} previous location
            │    device:   HGETALL device:{device_id}
            │    graph:    GET gnn:{account} / gnn:{cp} + 2-hop Cypher
            │    behavior: build online feature vector → predict_proba
            ▼
        synthesize(txn_type, results)
            weighted average → thresholds (.env) → decision
            ▼
        VerdictRepository.save()  (Postgres, upsert by txn_id)
            ▼
        VerdictOut JSON  {probability, decision, per-agent scores+reasons}
```

### 2.2 Batch scoring (submission generation)

```
transactions_raw.csv ─┐
velocity_snapshots ───┤
geo_events ───────────┤   scripts/features.py            scripts/batch_predict.py
customer_profiles ────┼──▶ build_features()  ──────────▶  model.predict_proba
device_fingerprints ──┤   (clean → join → engineer,      + vectorized agent scores
graph nodes/edges ────┤    80 features, sharded 400k)     → blend → thresholds
otp_logs, gnn_scores ─┘                                   → submission_team.csv
```

Every noise issue documented in the data dictionary is handled in
`scripts/transformers.py` (strategy-pattern chain): UTC→NPT timestamps,
2dp/4dp amounts, malformed IPs, null MCC imputation, missing device flags,
string-boolean coercion.

### 2.3 OTP interlock & SIM-swap flow

```
decision = OTP_ONLY / BLOCK  (or sim_swap_suspected = true)
        │
        ▼
send_otp(txn_id, phone, email)          app/core/otp.py
   1. 6-digit code → Redis  otp:{txn_id}  (TTL 5 min, attempts=0)
   2. respond to caller IMMEDIATELY (~20 ms)
   3. background task dispatches:
        email  — persistent pooled SMTP conn (handshake paid at startup)
        SMS    — Twilio, phone normalized to E.164; on trial accounts
                 TWILIO_TO_OVERRIDE pins every SMS to the verified number
   4. reconcile: challenge shrinks to channels that DELIVERED
      (none delivered → challenge revoked; verify returns BLOCKED)

verify_otp(txn_id, code, channel)
   wrong code            → PENDING   (3 attempts, then ESCALATED)
   correct, all channels → ALLOWED   (key deleted — one-time use)
   correct, one waiting  → PENDING   (awaiting: [sms])
   sim-swap challenge    → ESCALATED (even a correct code → analyst review)
```

**SIM-swap handling.** When `sim_swap_suspected` is set: SMS is suppressed
(the swapped SIM belongs to the attacker — an OTP there is a gift), ONE
email carries alert + OTP (a channel the SIM thief doesn't control), and a
correct code still resolves ESCALATED — identity is in doubt, so no
automated path fully clears it. This matches the dataset semantics
(otp_logs: `sim_swap_suspected` → `final_decision = ESCALATED`, always).

The flag arrives as a request field, which **simulates the telco signal**
(in the dataset it originates from the SMS gateway, not the customer). This
is fail-safe by construction: the flag can only make handling *stricter* —
setting it never bypasses scoring, and omitting it grants nothing. In
production it would be set server-side from HLR/SIM-change events or SMS
delivery-receipt anomalies rather than trusted from the client.

### 2.4 Offline training

```
fraud_labels_train.csv ───────▶ scripts/train_final.py     (LightGBM, train labels only)
fraud_labels_eval_HIDDEN.csv ──▶ scripts/batch_predict.py  (test/verdict ONLY — never training)
scored_train.csv ──────────────▶ scripts/tune_thresholds.py (FPR-capped tuning → .env)
account graph ─────────────────▶ scripts/train_graph.py     (PageRank + Louvain → Redis)
```

## 3. Design Decisions

| Decision | Rationale |
|---|---|
| **Rules for velocity/geo/device, ML for behavior** | Known fraud physics (impossible travel, structuring thresholds) needs deterministic, auditable, day-one detection; regulators require explainable blocks. The ML model captures joint patterns rules can't articulate. The same signals also feed the model as features, so both corroborate. |
| **Fail-open agents** | `BaseAgent.run()` wraps every agent: a crashing agent contributes 0.0 with an `agent_error` reason instead of failing the request. Availability beats a single lost signal. |
| **Neo4j backoff** | The graph agent caches proximity answers and backs off for 60 s after a Neo4j failure — the pipeline never blocks on the graph store. |
| **Continuous synthesis score (no escalation floors)** | Hard probability floors collapse ~3% of scores onto one value, making a <3% FPR cap impossible to threshold. The continuous weighted average keeps ranking granularity; agent flags still surface for analysts. |
| **Dynamic weights per txn_type** | Smurfing rings ride eSewa P2P (graph 0.40), account takeover shows in geo for ATM (geo 0.35). Encoded in `TYPE_WEIGHTS`. |
| **Shared feature builder (zero train/serve skew)** | `scripts/features.py` is the single source of truth used by training AND batch scoring; the live agent computes the online-available subset by name. |
| **FPR-capped threshold tuning** | `tune_thresholds.py <scored> <labels> 0.028` maximizes recall subject to a hard false-positive cap — the business constraint drives the operating point. |
| **Train-labels-only model artifact** | Single LightGBM on `fraud_labels_train.csv` (400k rows). Eval labels are strictly held out for test/verdict. `scripts/swap_honest_model.py` can extract a plain model if a blend backup exists. Full analysis: [MODEL_EVALUATION.md](MODEL_EVALUATION.md). |
| **Email-primary notifications, non-blocking** | OTP delivery never sits on the scoring path: the verdict returns first, dispatch runs in a background task over a pooled pre-warmed SMTP connection (no per-send TLS handshake), and the challenge reconciles to the channels that actually delivered. SMS is best-effort with a hard timeout. |
| **SIM-swap = suppress SMS + single alert email + forced escalation** | The compromised channel is never used; possession of the email channel is verified but can only escalate to an analyst, never auto-release. The request flag simulates the telco signal and can only tighten handling, never loosen it (see §2.3). |
| **Thin UI** | The dashboard renders the verdict JSON verbatim — zero scoring logic in the browser, so any client (curl, mobile, batch replay) sees identical behavior. Decision thresholds are read from `/health` so the UI never hardcodes policy. |
| **12-factor config** | All secrets/tunables via `.env` (`app/config.py`); nothing sensitive in code. |
| **Repository pattern** | All SQL lives in `app/data/repositories.py`, 100% parameterized (`$1..$n`) — injection-proof by construction. |

### Design patterns used

| Pattern | Where |
|---|---|
| Strategy | `app/agents/base.py` (agent interface), `scripts/transformers.py` (cleaning chain) |
| Template Method | `BaseAgent.run()` — timing + fail-safe around `evaluate()` |
| Registry / Factory | `app/agents/registry.py` — add an agent = 1 file + 1 line |
| Repository | `app/data/repositories.py` |
| Dependency Injection | FastAPI `Depends` for auth/RBAC per route |
| Facade | `orchestrator.score_transaction()` — one call hides the whole pipeline |

## 4. Security model

| Requirement | Implementation |
|---|---|
| Access control | JWT bearer on all scoring routes; RBAC (`analyst`/`admin`) via `require_admin` |
| Session management | Stateless JWT, 60-min expiry, `iat`/`exp` claims (HS256) |
| Passwords | bcrypt-hashed (`app/security/auth.py`); plaintext never stored or logged |
| Input validation | Pydantic schemas with regex/range constraints — 422 before any logic runs |
| SQL injection | 100% parameterized asyncpg queries |
| Security headers | OWASP set via middleware (CSP, HSTS, X-Frame-Options, nosniff, …) |
| Error handling | Global handler: generic 500 to clients, full trace to server logs only |
| Traceability | `X-Request-ID` per request + `audit_log` table (who, what, when, latency, IP) |

## 5. Storage responsibilities

| Store | Holds | Why this store |
|---|---|---|
| PostgreSQL | verdicts, users, audit log | durable truth + compliance queries |
| Redis | velocity sorted-sets, device/profile hashes, `gnn:{account}` scores | O(log n) sliding windows and O(1) lookups at scoring time |
| Neo4j | account nodes + SENT edges, GDS in-memory graph | multi-hop proximity queries and graph algorithms (PageRank, Louvain) |
