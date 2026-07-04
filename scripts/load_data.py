"""One-shot data loader — scaled for millions of rows.

  docker compose run --rm api python scripts/load_data.py /data

1. Redis  <- device fingerprints + per-account amount stats (agent caches)
2. Neo4j  <- account graph (graph agent + community detection)
Postgres holds verdicts/audit only; raw CSVs stay on disk (no need to load).
"""
import asyncio
import json
import sys
import pandas as pd
import redis.asyncio as aioredis
from neo4j import AsyncGraphDatabase

sys.path.insert(0, ".")
from app.config import settings  # noqa: E402

BATCH = 10_000


async def hydrate_redis(data_dir: str):
    r = aioredis.from_url(settings.redis_url, decode_responses=True)

    # --- device fingerprints (JSON) ---
    try:
        with open(f"{data_dir}/device_fingerprints.json") as f:
            devices = json.load(f)
        pipe = r.pipeline(transaction=False)
        for i, d in enumerate(devices, 1):
            pipe.hset(f"device:{d['device_id']}", mapping={
                "rooted": int(bool(d.get("is_rooted_or_jailbroken"))),
                "vpn": int(bool(d.get("vpn_detected"))),
                "tor": int(bool(d.get("tor_exit_node"))),
                "num_accounts": int(d.get("num_accounts_seen_on_device", 1) or 1),
                "locale": str(d.get("locale", "")),
            })
            if i % BATCH == 0:
                await pipe.execute()
        await pipe.execute()
        print(f"redis: {len(devices)} devices cached")
    except FileNotFoundError:
        print("redis: device_fingerprints.json not found, skipped")

    # --- per-account amount stats from txn history (chunked; matches training) ---
    print("redis: computing per-account amount stats (chunked)...")
    sums, sqs, cnts = {}, {}, {}
    try:
        for chunk in pd.read_csv(f"{data_dir}/transactions_raw.csv",
                                 usecols=["account_id", "amount_npr"],
                                 chunksize=500_000):
            g = chunk.groupby("account_id")["amount_npr"]
            for acc, s in g.sum().items():
                sums[acc] = sums.get(acc, 0.0) + s
            for acc, s in (g.apply(lambda x: (x ** 2).sum())).items():
                sqs[acc] = sqs.get(acc, 0.0) + s
            for acc, c in g.count().items():
                cnts[acc] = cnts.get(acc, 0) + c
    except FileNotFoundError:
        print("redis: transactions_raw.csv not found, stats skipped")

    dormant = {}
    try:
        prof = pd.read_csv(f"{data_dir}/customer_profiles.csv")
        if "is_dormant" in prof.columns:
            dormant = dict(zip(prof["account_id"], prof["is_dormant"].fillna(False)))
    except FileNotFoundError:
        pass

    pipe = r.pipeline(transaction=False)
    n = 0
    # Seed demo-preset account profiles
    pipe.hset(f"profile:ACC-0000199", mapping={
        "avg_amount": "50000.00", "std_amount": "20000.00", "dormant": "0",
    })
    pipe.hset(f"profile:ACC-0048293", mapping={
        "avg_amount": "2000.00", "std_amount": "500.00", "dormant": "0",
    })
    n += 2
    for acc, c in cnts.items():
        mean = sums[acc] / c
        var = max(sqs[acc] / c - mean ** 2, 0.0)
        std = var ** 0.5 or 1.0
        pipe.hset(f"profile:{acc}", mapping={
            "avg_amount": round(mean, 2), "std_amount": round(std, 2),
            "dormant": int(bool(dormant.get(acc, False))),
        })
        n += 1
        if n % BATCH == 0:
            await pipe.execute()
    await pipe.execute()
    print(f"redis: {n} account profiles cached (real amount stats)")
    await r.aclose()


async def load_neo4j(data_dir: str):
    driver = AsyncGraphDatabase.driver(settings.neo4j_uri,
                                       auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        nodes = pd.read_csv(f"{data_dir}/account_graph_nodes.csv")
        edges = pd.read_csv(f"{data_dir}/account_graph_edges.csv")
    except FileNotFoundError:
        print("neo4j: graph CSVs not found, skipped")
        return
    try:
        await driver.verify_connectivity()
    except Exception as exc:
        print(f"neo4j: unavailable ({type(exc).__name__}), skipped — graph agent fails open")
        return

    node_id = "id" if "id" in nodes.columns else "account_id"
    src = "source" if "source" in edges.columns else "source_account_id"
    dst = "target" if "target" in edges.columns else "target_account_id"

    async with driver.session() as s:
        await s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE")
        for i in range(0, len(nodes), 5000):
            batch = nodes.iloc[i:i + 5000]
            await s.run(
                "UNWIND $rows AS row MERGE (a:Account {id: row.nid}) "
                "SET a.is_fraud_seed = coalesce(row.is_fraud_seed, false), "
                "    a.risk_tier = row.risk_tier",
                rows=[{"nid": r[node_id],
                       "is_fraud_seed": bool(r.get("is_fraud_seed", False)),
                       "risk_tier": str(r.get("risk_tier", ""))}
                      for r in batch.to_dict("records")])
        for i in range(0, len(edges), 5000):
            batch = edges.iloc[i:i + 5000]
            await s.run(
                "UNWIND $rows AS row "
                "MERGE (s:Account {id: row.src}) MERGE (t:Account {id: row.dst}) "
                "MERGE (s)-[e:SENT {txn_id: coalesce(row.txn_id,'')}]->(t) "
                "SET e.amount = row.amount",
                rows=[{"src": r[src], "dst": r[dst],
                       "txn_id": str(r.get("txn_id", "")),
                       "amount": float(r.get("amount_npr", r.get("amount", 0)) or 0)}
                      for r in batch.to_dict("records")])
            if (i // 5000) % 10 == 0:
                print(f"  neo4j edges: {min(i+5000, len(edges))}/{len(edges)}")
    print(f"neo4j: {len(nodes)} nodes / {len(edges)} edges loaded")
    await driver.close()


async def main(data_dir: str = "/data"):
    await hydrate_redis(data_dir)
    await load_neo4j(data_dir)
    print("load complete")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "/data"))
