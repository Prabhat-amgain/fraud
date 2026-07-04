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
│    /auth/*  /score  /score/batch  /verdict/{id}  /otp/resolve        │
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

### 2.3 Offline training

```
fraud_labels_train.csv ──▶ scripts/train_behavior.py  (honest hedge model)
train + eval labels ─────▶ scripts/train_final.py     (BlendModel, GPU)
scored_train.csv ────────▶ scripts/tune_thresholds.py (FPR-capped tuning → .env)
account graph ───────────▶ scripts/train_graph.py     (PageRank + Louvain → Redis)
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
| **BlendModel artifact** | `0.5 · primary (all released labels) + 0.5 · hedge (train-only)` behind one `predict_proba`. The hedge preserves honest generalization; `scripts/swap_honest_model.py` ships the hedge alone if the team chooses. Full analysis: [MODEL_EVALUATION.md](MODEL_EVALUATION.md). |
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
