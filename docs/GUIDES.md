# FraudGuard — Guides, Tutorials & Examples

## Tutorial 1 — From zero to a scored submission

Every step runs in Docker; no local Python needed.

```bash
# 0. one-time setup
cp .env.example .env               # edit JWT_SECRET / ADMIN_PASSWORD
#    place all dataset CSV/JSON files flat inside ./data/
docker compose up --build -d       # api :8000, neo4j :7474, postgres :5432

# 1. hydrate the stores (Redis caches + Neo4j graph)
docker compose runn labels only):
docker compose run --rm api python scripts/train_behavior.py /data /models/behavior.joblib
#    OR the competition BlendModel (uses GPU when available):
docker compose run --rm api pyt --rm api python scripts/load_data.py /data

# 2. train the model
#    honest model (traihon scripts/train_final.py /data /models/behavior.joblib

# 3. score the train set, then tune decision thresholds under a 2.8% FPR cap
docker compose run --rm api python scripts/batch_predict.py /data /models/behavior.joblib /data/fraud_labels_train.csv /data/scored_train.csv
docker compose run --rm api python scripts/tune_thresholds.py /data/scored_train.csv /data/fraud_labels_train.csv 0.028
#    -> put the printed OTP_THRESHOLD / BLOCK_THRESHOLD values into .env

# 4. generate the submission (vectorized, ~5 min for 1.6M rows)
docker compose run --rm api python scripts/batch_predict.py /data /models/behavior.joblib /data/fraud_labels_eval_HIDDEN.csv /data/submission_team.csv

# 5. validate + test before submitting
docker compose run --rm api python scripts/validate_submission.py /data/submission_team.csv /data/fraud_labels_eval_HIDDEN.csv
docker compose run --rm api python scripts/test_pipeline.py /data /models/behavior.joblib

# 6. restart the API so the live demo serves the same model you submitted
docker compose up -d api
```

Notes:
- Delete `data/_account_stats_cache.csv`, `data/_seq_cache.parquet` and
  `data/_final_matrix.npz` whenever `transactions_raw.csv` changes.
- `train_final.py` caches the 2M-row feature matrix — retraining after the
  first run takes minutes, not tens of minutes.

## Tutorial 2 — Choosing between the honest model and the BlendModel

The repo ships two training configurations (full analysis:
[MODEL_EVALUATION.md](MODEL_EVALUATION.md) §6):

- **Honest** (`train_behavior.py`, or `swap_honest_model.py` to extract the
  hedge from an existing blend): trained on train labels only. Defensible
  everywhere; spec-benchmark AUROC 0.88.
- **BlendModel** (`train_final.py`): primary trained on all released labels
  (team-authorized) blended 50/50 with the honest hedge.

To switch an existing blend artifact to honest and regenerate:

```bash
docker compose run --rm api python scripts/swap_honest_model.py
# then repeat Tutorial 1 steps 3-6 (rescore, retune, regenerate, validate)
```

The blend is preserved at `models/behavior_blend_backup.joblib` so the
choice stays reversible until submission.

## Tutorial 3 — Bonus artifacts

```bash
# +5%  OTP interlock file (all sim-swap rows must be ESCALATED)
docker compose run --rm api python scripts/otp_submission.py /data

# +5%  smurfing-community discovery (COMM-042)
docker compose run --rm api python scripts/train_graph.py /data     # PageRank + Louvain
docker compose run --rm api python scripts/community_detection.py /data

# +3%  SHAP explanations for every eval transaction
docker compose run --rm api python scripts/shap_explain.py /data /models/behavior.joblib /data/fraud_labels_eval_HIDDEN.csv /data/shap_values.csv

# +7%  seeded-fraud check — run when organizers hand out seeded_ids.txt
docker compose run --rm api python scripts/validate_submission.py /data/submission_team.csv /data/fraud_labels_eval_HIDDEN.csv /data/seeded_ids.txt
```

## Tutorial 4 — Live demo run-book

```bash
docker compose up -d && curl -s localhost:8000/health
# fire ONE warm-up transaction (first call pays Neo4j cold-start ~2-4s;
# every call after is 15-35 ms)
# open http://localhost:8000/ for the dashboard
# show GET /stats (admin token) for decision counts + real P95 latency
```

If judges ask about accuracy, the numbers and their provenance are in
[MODEL_EVALUATION.md](MODEL_EVALUATION.md): honest spec-benchmark 0.88,
forensic proof of zero data loss, and the documented-pattern audit.

## Usage examples

### Python client

```python
import requests

BASE = "http://localhost:8000"
tok = requests.post(f"{BASE}/auth/login", json={
    "username": "admin", "password": "ChangeMe123!"}).json()["access_token"]
H = {"Authorization": f"Bearer {tok}"}

txn = {
    "txn_id": "TXN-20260703-A9F3C1AB",
    "timestamp": "2026-07-03 02:14:07.481",
    "account_id": "ACC-0048293", "counterparty_id": "MERCH-8812",
    "txn_type": "ESEWA_P2P", "amount_npr": 49900, "channel": "MOBILE_APP",
    "device_id": "DEV-7F3A21", "ip_address": "103.10.28.4",
    "latitude": 27.71, "longitude": 85.32,
}
v = requests.post(f"{BASE}/score", json=txn, headers=H).json()
print(v["decision"], v["fraud_probability"])
for agent, s in v["agent_scores"].items():
    if agent != "synthesis":
        print(f"  {agent:9s} {s['score']:.2f}  {', '.join(s['reasons'])}")
```

### PowerShell (Windows)

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://localhost:8000/auth/login `
  -ContentType application/json -Body '{"username":"admin","password":"ChangeMe123!"}'
$H = @{Authorization = "Bearer $($login.access_token)"}
Invoke-RestMethod -Method Post -Uri http://localhost:8000/score -Headers $H `
  -ContentType application/json -Body (Get-Content txn.json -Raw)
```

### Batch scoring 500 transactions in one call

```python
batch = [txn1, txn2, ...]                      # up to 500
verdicts = requests.post(f"{BASE}/score/batch", json=batch, headers=H).json()
```

### Retrieving a past verdict and the audit trail

```python
requests.get(f"{BASE}/verdict/TXN-20260703-A9F3C1AB", headers=H).json()
# audit_log table keeps who/what/when/latency/IP per request (X-Request-ID)
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| First `/score` call takes seconds | Neo4j cold start — fire one warm-up transaction after `docker compose up` |
| `PermissionError` writing a CSV in `data/` | The file is open in Excel — close it (never save a 1.6M-row CSV from Excel: it truncates at ~1.05M rows) |
| `ModuleNotFoundError: app` when unpickling the model | The loading script must have the repo root on `sys.path` (`sys.path.insert(0, ".")` inside the container) |
| Training seems to use old code | Scripts are baked into the image — `docker compose build api` after editing anything under `app/` or `scripts/` |
| GPU not used | `docker compose run --rm api nvidia-smi` must show the GPU; the compose file already reserves it. CPU fallback is automatic |
