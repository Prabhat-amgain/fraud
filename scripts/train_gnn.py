"""Train a GraphSAGE GNN on the account money-movement graph.

  pip install torch                      (GPU build works on RTX 3050)
  python scripts/train_gnn.py /data      (add USE_GPU=1 to force CUDA)

What it does:
  nodes    = accounts (account_graph_nodes.csv)
  edges    = money movement (account_graph_edges.csv, made bidirectional)
  features = degree stats, amount stats, fraud-seed flag, risk tier
  labels   = account involved in >=1 labeled-fraud txn (train labels only)
  model    = 2-layer GraphSAGE (mean aggregator), pure PyTorch, ~60 lines

Outputs:
  {data}/gnn_scores.csv  (account_id, gnn_score 0..1)  -> joined as model
  features by features.py, and cached to Redis (gnn:{id}) for the live
  graph agent if Redis is reachable.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_graph(data_dir: str):
    nodes = pd.read_csv(f"{data_dir}/account_graph_nodes.csv")
    edges = pd.read_csv(f"{data_dir}/account_graph_edges.csv")
    nid = "id" if "id" in nodes.columns else "account_id"
    src = "source" if "source" in edges.columns else "source_account_id"
    dst = "target" if "target" in edges.columns else "target_account_id"

    ids = nodes[nid].astype(str).tolist()
    idx = {a: i for i, a in enumerate(ids)}
    n = len(ids)

    e = edges[[src, dst]].astype(str)
    e = e[e[src].isin(idx) & e[dst].isin(idx)]
    s = e[src].map(idx).to_numpy()
    d = e[dst].map(idx).to_numpy()

    # node features: in/out degree, log-amount stats, fraud seed, risk tier
    out_deg = np.bincount(s, minlength=n).astype(np.float32)
    in_deg = np.bincount(d, minlength=n).astype(np.float32)
    amt = pd.to_numeric(edges.get("amount_npr", edges.get("amount", 0)),
                        errors="coerce").fillna(0).to_numpy()[:len(s)]
    amt_in = np.zeros(n, np.float32); np.add.at(amt_in, d, amt)
    amt_out = np.zeros(n, np.float32); np.add.at(amt_out, s, amt)
    seed = nodes.get("is_fraud_seed", pd.Series(False, index=nodes.index))
    seed = seed.fillna(False).astype(str).str.lower().isin(["true", "1"]) \
        .to_numpy().astype(np.float32)
    tier = nodes.get("risk_tier", pd.Series("", index=nodes.index)).astype(str)
    tier_code = tier.astype("category").cat.codes.to_numpy().astype(np.float32)

    X = np.stack([np.log1p(in_deg), np.log1p(out_deg),
                  np.log1p(amt_in), np.log1p(amt_out),
                  in_deg / (out_deg + 1), seed, tier_code], axis=1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)

    # bidirectional edge index with self-loops for mean aggregation
    s2 = np.concatenate([s, d, np.arange(n)])
    d2 = np.concatenate([d, s, np.arange(n)])
    return ids, idx, torch.tensor(X), torch.tensor(s2), torch.tensor(d2), seed


def build_labels(data_dir: str, idx: dict, seed: np.ndarray):
    """Account label: 1 if involved in any labeled-fraud txn, 0 if only
    clean labeled txns, -1 (masked) if no labeled activity."""
    y = np.full(len(idx), -1, np.float32)
    y[seed > 0] = 1.0                                     # seeds are positives
    try:
        lab = pd.read_csv(f"{data_dir}/fraud_labels_train.csv")[["txn_id", "is_fraud"]]
        t = pd.read_csv(f"{data_dir}/transactions_raw.csv",
                        usecols=["txn_id", "account_id", "counterparty_id"])
        m = t.merge(lab, on="txn_id", how="inner")
        for col in ("account_id", "counterparty_id"):
            g = m.groupby(m[col].astype(str))["is_fraud"].max()
            for acc, v in g.items():
                if acc in idx and y[idx[acc]] != 1.0:
                    y[idx[acc]] = max(y[idx[acc]], float(v)) if y[idx[acc]] >= 0 \
                        else float(v)
    except FileNotFoundError:
        print("labels/transactions missing; training on fraud seeds only")
    print(f"account labels: {int((y==1).sum())} fraud / {int((y==0).sum())} clean "
          f"/ {int((y==-1).sum())} unlabeled")
    return torch.tensor(y)


class SAGELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in * 2, d_out)

    def forward(self, x, s, d, n):
        agg = torch.zeros_like(x)
        agg.index_add_(0, d, x[s])                        # sum neighbors
        deg = torch.zeros(n, 1, device=x.device)
        deg.index_add_(0, d, torch.ones(len(s), 1, device=x.device))
        agg = agg / deg.clamp(min=1)                      # mean aggregate
        return self.lin(torch.cat([x, agg], dim=1))


class GraphSAGE(nn.Module):
    def __init__(self, d_in, hidden=64):
        super().__init__()
        self.l1, self.l2 = SAGELayer(d_in, hidden), SAGELayer(hidden, hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, s, d):
        n = x.shape[0]
        h = F.relu(self.l1(x, s, d, n))
        h = F.relu(self.l2(h, s, d, n))
        return self.head(h).squeeze(-1)


def main(data_dir: str):
    dev = "cuda" if (os.environ.get("USE_GPU") == "1"
                     and torch.cuda.is_available()) else \
          ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}")
    ids, idx, X, s, d, seed = build_graph(data_dir)
    y = build_labels(data_dir, idx, seed)
    X, s, d, y = X.to(dev), s.to(dev), d.to(dev), y.to(dev)
    mask = y >= 0
    pos_w = torch.tensor([(y[mask] == 0).sum() / (y[mask] == 1).sum().clamp(min=1)],
                         device=dev)

    model = GraphSAGE(X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for epoch in range(200):
        model.train(); opt.zero_grad()
        logits = model(X, s, d)
        loss = F.binary_cross_entropy_with_logits(
            logits[mask], y[mask], pos_weight=pos_w)
        loss.backward(); opt.step()
        if epoch % 50 == 0:
            print(f"  epoch {epoch}: loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(X, s, d)).cpu().numpy()
    out = pd.DataFrame({"account_id": ids, "gnn_score": np.round(score, 5)})
    out_path = f"{data_dir}/gnn_scores.csv"
    out.to_csv(out_path, index=False)
    print(f"saved {len(out)} account scores -> {out_path}")
    if mask.any():
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y[mask].cpu().numpy(), score[mask.cpu().numpy()])
            print(f"node-level AUROC (labeled accounts): {auc:.4f}")
        except Exception:
            pass

    # hydrate Redis for the live graph agent (optional, fail-open)
    try:
        import redis
        r = redis.from_url(os.environ.get("REDIS_URL", "redis://localhost:6379/0"))
        pipe = r.pipeline(transaction=False)
        for a, sc in zip(ids, score):
            pipe.set(f"gnn:{a}", round(float(sc), 5))
        pipe.execute()
        print("redis: gnn scores cached for live graph agent")
    except Exception as exc:
        print(f"redis not hydrated ({type(exc).__name__}) — run load or ignore for batch")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data")
