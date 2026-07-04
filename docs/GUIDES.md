# FraudGuard — Guides, Tutorials & Examples

## Tutorial 1 — From zero to a scored submission

Every step runs in Docker; no local Python needed.

```bash
# 0. one-time setup
cp .env.example .env               # edit JWT_SECRET / ADMIN_PASSWORD
#    place all dataset CSV/JSON files flat inside ./data/
docker compose up --build -d       # api :8000, neo4j :7474, postgres :5432

# 1. hydrate the stores (Redis caches + Neo4j graph)
docker compose run --rm api python scripts/load_data.py /data

# 2. train the model (fraud_labels_train.csv only — 400k rows)
#    eval labels (fraud_labels_eval_HIDDEN.csv) are RESTRICTED to test/verdict
#    Already trained — models/behavior.joblib exists (AUROC 0.5607)
docker compose run --rm api python scripts/train_final.py /data /models/behavior.joblib

# 3. score the train set, then tune decision thresholds under a 2.8% FPR cap
docker compose run --rm api python scripts/batch_predict.py /data /models/behavior.joblib /data/fraud_labels_train.csv /data/scored_train.csv
docker compose run --rm api python scripts/tune_thresholds.py /data/scored_train.csv /data/fraud_labels_train.csv 0.028
#    -> put the printed OTP_THRESHOLD / BLOCK_THRESHOLD values into .env

# 4. generate the submission (vectorized, ~5 min for 1.6M rows)
#    Already done — data/submission_team.csv exists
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
- `train_final.py` caches the feature matrix — retraining after the
  first run takes minutes, not tens of minutes.

## Tutorial 2 — Model training

The repo trains exclusively on `fraud_labels_train.csv` (400k rows).
`fraud_labels_eval_HIDDEN.csv` is strictly for testing and verdict generation.

- **`train_final.py`**: trains the production LightGBM model on train labels
  only. This is the recommended and only training path. The shipped model
  achieves AUROC **0.5607** on the eval set.
- **`train_behavior.py`**: identical recipe, kept for backward compatibility.
- **`swap_honest_model.py`**: extracts a plain model if a BlendModel artifact
  was previously stored as backup.

To regenerate after any change:

```bash
docker compose run --rm api python scripts/train_final.py /data /models/behavior.joblib
# then repeat Tutorial 1 steps 3-6 (rescore, retune, regenerate, validate)
```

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
# expect: {"api":"ok","postgres":"ok","redis":"ok","email":"ok","sms":"ok"}
# fire ONE warm-up transaction (first call pays Neo4j cold-start ~2-4s;
# every call after is 15-35 ms)
# open http://localhost:8000/ for the dashboard
# show GET /stats (admin token) for decision counts + real P95 latency
```

Suggested 3-minute demo arc on the dashboard:

1. **Clean payment** preset → ALLOW, all agents green.
2. **Smurfing** preset (MERCH-8812, NPR 9,800) → graph + velocity light up,
   dynamic weights show ESEWA_P2P graph-heavy (40%).
3. Put YOUR email (+ verified phone) in the contact fields, score a risky
   transaction → OTP panel appears → read the code from your inbox →
   verify → **ALLOWED, code burned** (verify again → BLOCKED, one-time use).
4. **SIM swap** preset → ESCALATED path: SMS suppressed, ONE alert+OTP
   email; even the correct code escalates to analyst review.

## Tutorial 5 — Notifications: email (primary) + Twilio SMS (secondary)

Email is the primary OTP channel. Two latency fixes are in place:

- **No caller ever waits on SMTP.** `/otp/send` (and the auto-OTP fired
  after scoring) stores the code and returns immediately; delivery runs in
  a background task which afterwards reconciles the challenge to the
  channels that actually delivered (revoking it if none did).
- **No per-send handshake.** The SMTP sender keeps ONE persistent STARTTLS
  connection alive (thread-safe, reconnect-once on failure) and warms it
  at API startup, so the 1–2s TCP+TLS+LOGIN cost is never paid on the
  demo path — each email is a single round-trip to Gmail.

```env
EMAIL_FROM=you@gmail.com
EMAIL_PASSWORD=your-gmail-app-password   # Google Account -> Security -> App Passwords
SMS_ENABLED=true                         # optional secondary channel
```

SMS history lesson (why it was "broken"): every failed message had been
submitted WITHOUT the `+977` country code — Twilio rejects those with
error 21211 (invalid 'To' number). `normalize_phone()` now coerces local
formats to E.164 before every send (`9819124921` → `+9779819124921`), and
Twilio error codes are logged with human-readable hints. Two Twilio-side
rules still apply on a **trial** account:

- it can only text numbers **verified** in the Twilio console
  (Console → Phone Numbers → Verified Caller IDs), and
- the destination country must be enabled under Messaging Geographic
  Permissions.

Because of the trial restriction, `.env` sets
`TWILIO_TO_OVERRIDE=+9779819124921`: **every** SMS is redirected to that
verified number no matter what phone is typed in the UI (each redirect is
logged). Remove the override once the account is upgraded.

Email deliverability note: the first OTP email from a fresh Gmail sender
usually lands in **Spam** — mark it "Not spam" once and subsequent OTPs
arrive in the inbox. Delivery is confirmed in the dashboard's OTP panel
(it polls `GET /otp/status/{txn_id}`) and in `docker compose logs api`
("Email sent to …").

Verify the whole notification layer offline (no SMTP/Twilio/Redis needed):

```bash
python scripts/test_otp_notification.py        # 17 tests, exits non-zero on failure
```

If judges ask about accuracy, the numbers and their provenance are in
[MODEL_EVALUATION.md](MODEL_EVALUATION.md): honest spec-benchmark 0.88,
AUROC 0.5607, forensic proof of zero data loss, and the documented-pattern
audit. Top 5 features: velocity z-score, geo time deltas, longitude,
profile value, and geo distance.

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
| SMS not delivered, log shows error 21211 | Phone lacked the country code — fixed by `normalize_phone()`; pass any local format, it becomes `+977…` |
| SMS not delivered, log shows error 21608 | Twilio TRIAL account: verify the destination number in the Twilio console first |
| OTP email slow (seconds) | First email after startup/idle pays the SMTP handshake; subsequent sends reuse the pooled connection (~100-300 ms). Check `SMTP_TIMEOUT_SECONDS` if your network is slow |
| `/health` shows `"email":"off"` | `EMAIL_FROM` / `EMAIL_PASSWORD` missing in `.env` — OTP falls back to nothing; set them and restart |
| GPU not used | `docker compose run --rm api nvidia-smi` must show the GPU; the compose file already reserves it. CPU fallback is automatic |
