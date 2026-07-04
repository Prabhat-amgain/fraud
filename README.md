# FraudGuard — Agentic Fraud Detection Backend

## 1. Overview

FraudGuard is a **multi-agent, real-time transaction fraud scoring system**
built for the GIBL AI/ML Hackathon 2026 (Track B). Five specialized
detection agents run in parallel on every transaction, a synthesis agent
combines them with **dynamic weights per transaction type**, and the verdict
(`ALLOW / OTP_ONLY / BLOCK`) is persisted with a full audit trail.

**What it does**

- Scores a transaction end-to-end in **15–35 ms** (warm), far under the
  800 ms P95 requirement; the vectorized batch path scores ~5,000 txn/s.
- Detects the documented Nepali-banking fraud patterns: structuring below
  NRB reporting thresholds, impossible travel, device compromise
  (root/Tor/locale mismatch), smurfing rings, SIM-swap, dormancy-break
  anomalies, and money-mule graph structures.
- Enforces a **false-positive-rate cap below 3%** via threshold tuning.
- Explains every decision: per-agent scores and human-readable reasons in
  each verdict, plus exact TreeSHAP feature attributions for the batch
  submission.

**The five agents**

| Agent | Engine | Detects |
|---|---|---|
| Velocity | Redis sliding windows (rules) | bursts, smurfing fan-out, structuring amounts |
| Geo | Redis location state (rules) | impossible travel, long jumps, international risk |
| Device | Redis fingerprint cache (rules) | rooted/Tor/VPN devices, multi-account devices, locale mismatch |
| Graph | Neo4j + PageRank scores | proximity to known fraud seeds, mule rings |
| Behavior | LightGBM / BlendModel (ML) | everything the rules can't articulate — 80 features |

Full architecture, data flow and design rationale: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**
API and module reference: **[docs/API_REFERENCE.md](docs/API_REFERENCE.md)**
Step-by-step tutorials: **[docs/GUIDES.md](docs/GUIDES.md)**
Model evaluation & benchmarks: **[docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)**

## 2. Setup & Installation

**Prerequisites**

- Docker Desktop (Compose v2). All services run in containers — no local
  Python environment is needed.
- Optional: an NVIDIA GPU. The compose file reserves it automatically and
  `train_final.py` uses CUDA when present; everything falls back to CPU.

**Install**

```bash
git clone <repo-url> && cd fraudguard

# 1. configuration — edit JWT_SECRET (and ADMIN_PASSWORD) after copying
cp .env.example .env

# 2. dataset — place all Track-B CSV/JSON files flat inside ./data/

# 3. build and start everything (api :8000, neo4j :7474, postgres :5432)
docker compose up --build -d

# 4. hydrate Redis (device cache, account stats) and Neo4j (money graph)
docker compose run --rm api python scripts/load_data.py /data
```

**Verify the installation**

```bash
curl -s localhost:8000/health
# {"api":"ok","postgres":"ok","redis":"ok"}

docker compose run --rm api python scripts/test_pipeline.py /data /models/behavior.joblib
# ALL 11 TESTS PASSED
```

## 3. Quick Start

Score one transaction through the live 5-agent pipeline:

```bash
# login (demo admin is seeded at startup; password from ADMIN_PASSWORD env)
TOKEN=$(curl -s localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"ChangeMe123!"}' \
  | python -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -s localhost:8000/score -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{
  "txn_id":"TXN-20260703-A9F3C1AB","timestamp":"2026-07-03 02:14:07.481",
  "account_id":"ACC-0048293","counterparty_id":"MERCH-8812",
  "txn_type":"ESEWA_P2P","amount_npr":49900,"channel":"MOBILE_APP",
  "device_id":"DEV-7F3A21","ip_address":"103.10.28.4",
  "latitude":27.71,"longitude":85.32}'
```

The response contains the fraud probability, the decision, and every
agent's score with human-readable reasons. A browser dashboard is served at
`http://localhost:8000/`.

Full train → tune → submit workflow, batch scoring, bonus artifacts and
GPU notes: **[docs/GUIDES.md](docs/GUIDES.md)**.

## Repository layout

```
app/                FastAPI service (agents, orchestrator, API, security, data access)
scripts/            Training, scoring, validation and analysis CLI tools
docs/               Technical documentation (architecture, API, guides, evaluation)
demo/dashboard.html Browser demo UI
data/               Dataset files + generated artifacts (mounted at /data)
models/             Trained model artifacts (mounted at /models)
```
