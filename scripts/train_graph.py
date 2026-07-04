"""Graph ML via Neo4j GDS (no PyTorch needed — runs inside your Neo4j container).

  docker compose run --rm api python scripts/train_graph.py /data

Produces THREE things:
  1. Personalized PageRank from known fraud seeds -> per-account fraud
     proximity score, written to Redis as gnn:{account_id} (the graph agent
     already reads these keys) AND cached to /data/_graph_scores.csv so the
     feature builder can join them into the model.
  2. Louvain communities -> /data/community_detection.json (bonus artifact):
     suspicious communities ranked by fraud-seed density.
  3. Console summary you can quote in the demo/docs.
"""
import asyncio
import json
import sys
import pandas as pd
import redis.asyncio as aioredis
from neo4j import AsyncGraphDatabase

sys.path.insert(0, ".")
from app.config import settings  # noqa: E402

GRAPH = "money"


async def run(data_dir: str):
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    await driver.verify_connectivity()

    async with driver.session() as s:
        # (re)project the in-memory graph
        await s.run(f"CALL gds.graph.drop('{GRAPH}', false)")
        await s.run(f"CALL gds.graph.project('{GRAPH}', 'Account', 'SENT')")

        # --- 1. Personalized PageRank seeded at known fraud accounts ---
        res = await s.run(f"""
            MATCH (seed:Account {{is_fraud_seed: true}})
            WITH collect(seed) AS seeds
            CALL gds.pageRank.stream('{GRAPH}', {{sourceNodes: seeds}})
            YIELD nodeId, score
            RETURN gds.util.asNode(nodeId).id AS account_id, score
        """)
        rows = [dict(r) async for r in res]
        pr = pd.DataFrame(rows)
        if len(pr) and pr["score"].max() > 0:
            pr["gnn_score"] = (pr["score"] / pr["score"].max()).round(5)
        else:
            pr["gnn_score"] = 0.0
        pr[["account_id", "gnn_score"]].to_csv(
            f"{data_dir}/_graph_scores.csv", index=False)
        print(f"pagerank: {len(pr)} accounts scored "
              f"(top score {pr['gnn_score'].max():.3f})")

        # --- 2. Louvain communities -> bonus artifact ---
        res = await s.run(f"""
            CALL gds.louvain.stream('{GRAPH}')
            YIELD nodeId, communityId
            WITH communityId,
                 collect(gds.util.asNode(nodeId).id) AS members,
                 sum(CASE WHEN gds.util.asNode(nodeId).is_fraud_seed
                     THEN 1 ELSE 0 END) AS seeds
            WHERE size(members) >= 3
            RETURN communityId, members, seeds, size(members) AS size
            ORDER BY seeds DESC, size DESC LIMIT 25
        """)
        comms = [{"community_id": f"COMM-{r['communityId']:04d}",
                  "size": r["size"], "fraud_seeds": r["seeds"],
                  "seed_density": round(r["seeds"] / r["size"], 3),
                  "members": r["members"][:50]} async for r in res]
        with open(f"{data_dir}/community_detection.json", "w") as f:
            json.dump({"method": "Neo4j GDS Louvain",
                       "suspicious_communities": comms}, f, indent=2)
        flagged = sum(1 for c in comms if c["fraud_seeds"] > 0)
        print(f"louvain: {len(comms)} communities exported, "
              f"{flagged} contain fraud seeds -> community_detection.json")

    # --- write scores to Redis for the live graph agent ---
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    pipe = r.pipeline(transaction=False)
    for i, row in enumerate(pr.itertuples(), 1):
        pipe.set(f"gnn:{row.account_id}", row.gnn_score)
        if i % 10_000 == 0:
            await pipe.execute()
    await pipe.execute()
    await r.aclose()
    print(f"redis: {len(pr)} gnn:{{account}} scores cached (live agent ready)")
    await driver.close()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1] if len(sys.argv) > 1 else "/data"))
