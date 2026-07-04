"""Batch replay at scale: scores transactions through the full agent pipeline
with bounded concurrency and streaming CSV output. Handles millions of rows.

  # score ONLY the eval set (recommended for submission):
  python scripts/replay_submission.py /data/transactions_raw.csv submission_team.csv /data/fraud_labels_eval_HIDDEN.csv

  # or score everything:
  python scripts/replay_submission.py /data/transactions_raw.csv out.csv

NOTE: fraud_labels_eval_HIDDEN.csv is RESTRICTED to test and verdict
generation ONLY — never used for training.

Notes:
- Sorted by timestamp so event-time velocity windows replay faithfully.
- Uses model_construct (no re-validation) for speed/tolerance in batch mode;
  the live API keeps strict validation.
- Writes CSV incrementally; safe on memory.
"""
import asyncio
import csv
import json
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from app.schemas.transaction import TransactionIn                 # noqa: E402
from app.core.orchestrator import score_transaction               # noqa: E402

CONCURRENCY = 64
FIELDS = ["txn_id", "fraud_probability", "fraud_decision",
          "agent_scores_json", "latency_ms"]
TXN_KEYS = set(TransactionIn.model_fields)


def to_txn(rec: dict) -> TransactionIn:
    clean = {k: v for k, v in rec.items() if k in TXN_KEYS and pd.notna(v)}
    clean.setdefault("txn_id", str(rec.get("txn_id", "")))
    return TransactionIn.model_construct(**clean)


async def main(in_csv: str, out_csv: str, eval_ids_csv: str | None,
               shard: str | None = None):
    shard_i, shard_n = (0, 1)
    if shard:
        shard_i, shard_n = (int(x) for x in shard.split("/"))
        print(f"shard {shard_i}/{shard_n}")
    eval_ids = None
    if eval_ids_csv:
        eval_ids = set(pd.read_csv(eval_ids_csv, usecols=["txn_id"])["txn_id"])
        print(f"scoring only {len(eval_ids)} eval txn_ids")

    print("loading transactions...")
    df = pd.read_csv(in_csv)
    if eval_ids is not None:
        df = df[df["txn_id"].isin(eval_ids)]
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="stable")
    records = df.to_dict("records")
    total = len(records)
    print(f"{total} transactions to score")

    # group by account: concurrency ACROSS accounts, strict time order WITHIN
    # an account (so velocity sliding windows replay correctly)
    by_account: dict = {}
    for rec in records:
        by_account.setdefault(rec.get("account_id"), []).append(rec)
    account_lists = [v for k, v in by_account.items()
                     if hash(str(k)) % shard_n == shard_i]
    total = sum(len(a) for a in account_lists)
    print(f"{len(account_lists)} accounts / {total} txns in this shard")

    sem = asyncio.Semaphore(CONCURRENCY)
    latencies = []
    start = time.perf_counter()

    async def one_account(recs):
        async with sem:
            out = []
            for rec in recs:
                v = await score_transaction(to_txn(rec), persist=False)
                latencies.append(v.latency_ms)
                out.append({"txn_id": v.txn_id,
                            "fraud_probability": v.fraud_probability,
                            "fraud_decision": v.decision,
                            "agent_scores_json": json.dumps(v.agent_scores),
                            "latency_ms": v.latency_ms})
            return out

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        CHUNK = 500                     # accounts per wave
        done = 0
        for i in range(0, len(account_lists), CHUNK):
            waves = await asyncio.gather(
                *(one_account(a) for a in account_lists[i:i + CHUNK]))
            for rows in waves:
                writer.writerows(rows)
                done += len(rows)
            rate = done / (time.perf_counter() - start)
            print(f"  {done}/{total}  ({rate:.0f} txn/s, "
                  f"ETA {int((total - done) / max(rate, 1))}s)")

    total_s = time.perf_counter() - start
    print(f"DONE: {total} txns in {total_s:.0f}s ({total/total_s:.0f} txn/s) | "
          f"P50={np.percentile(latencies, 50):.0f}ms "
          f"P95={np.percentile(latencies, 95):.0f}ms "
          f"P99={np.percentile(latencies, 99):.0f}ms -> {out_csv}")


if __name__ == "__main__":
    asyncio.run(main(
        sys.argv[1] if len(sys.argv) > 1 else "/data/transactions_raw.csv",
        sys.argv[2] if len(sys.argv) > 2 else "submission_team.csv",
        sys.argv[3] if len(sys.argv) > 3 else None,
        sys.argv[4] if len(sys.argv) > 4 else None,   # e.g. "0/4"
    ))
