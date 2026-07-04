"""BONUS ARTIFACT: fraud-ring community detection -> community_detection.json

  docker compose run --rm api python scripts/community_detection.py /data

Uses Neo4j GDS Louvain if available; otherwise falls back to a pure-Python
connected-components + hub analysis on the edges CSV (no extra deps).
Output: top suspicious communities with member samples, hub account,
in-degree, and fraud-seed overlap.
"""
import json
import sys
import pandas as pd

sys.path.insert(0, ".")
from app.config import settings  # noqa: E402


def via_neo4j():
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(settings.neo4j_uri,
                               auth=(settings.neo4j_user, settings.neo4j_password))
    with drv.session() as s:
        s.run("CALL gds.graph.drop('money', false)")
        s.run("CALL gds.graph.project('money','Account',"
              "{SENT:{orientation:'UNDIRECTED'}})")
        rows = s.run(
            "CALL gds.louvain.stream('money') YIELD nodeId, communityId "
            "WITH communityId, gds.util.asNode(nodeId) AS a "
            "RETURN communityId AS cid, collect(a.id) AS members, "
            "sum(CASE WHEN a.is_fraud_seed THEN 1 ELSE 0 END) AS seeds "
            "ORDER BY size(members) DESC LIMIT 25").data()
    drv.close()
    return [{"community_id": f"COMM-{r['cid']:03d}", "size": len(r["members"]),
             "fraud_seeds": r["seeds"],
             "members": r["members"] if len(r["members"]) <= 30
             else r["members"][:30]}
            for r in rows]


def via_pandas(data_dir):
    edges = pd.read_csv(f"{data_dir}/account_graph_edges.csv")
    src = "source" if "source" in edges.columns else "source_account_id"
    dst = "target" if "target" in edges.columns else "target_account_id"
    nodes = pd.read_csv(f"{data_dir}/account_graph_nodes.csv")
    nid = "id" if "id" in nodes.columns else "account_id"
    seeds = set(nodes.loc[nodes.get("is_fraud_seed", False).astype(str)
                          .str.lower().isin(["true", "1"]), nid].astype(str))
    # union-find connected components
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    for s_, d_ in zip(edges[src].astype(str), edges[dst].astype(str)):
        union(s_, d_)
    comm = {}
    for a in parent:
        comm.setdefault(find(a), []).append(a)
    in_deg = edges[dst].astype(str).value_counts()
    out = []
    for i, (root, members) in enumerate(
            sorted(comm.items(), key=lambda kv: -len(kv[1]))[:25]):
        hub = max(members, key=lambda m: in_deg.get(m, 0))
        out.append({"community_id": f"COMM-{i:03d}", "size": len(members),
                    "fraud_seeds": sum(m in seeds for m in members),
                    "hub_account": hub, "hub_in_degree": int(in_deg.get(hub, 0)),
                    "members": members if len(members) <= 30 else members[:30]})
    return out


def main(data_dir):
    try:
        comms = via_neo4j()
        print("method: Neo4j GDS Louvain")
    except Exception as exc:
        print(f"neo4j unavailable ({type(exc).__name__}) -> pandas fallback")
        comms = via_pandas(data_dir)
    suspicious = [c for c in comms if c["fraud_seeds"] > 0 or c["size"] >= 5]
    result = {"generated_by": "FraudGuard community detection",
              "total_communities_reported": len(comms),
              "suspicious_communities": suspicious}
    out = f"{data_dir}/community_detection.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{len(suspicious)} suspicious communities -> {out}")
    for c in suspicious[:5]:
        print(" ", c["community_id"], "size", c["size"],
              "seeds", c["fraud_seeds"], c.get("hub_account", ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
