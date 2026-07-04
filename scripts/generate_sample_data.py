"""Generate a small synthetic dataset matching the data dictionary shapes,
so the pipeline can be tested BEFORE the real dataset arrives.
Injects known fraud patterns: bursts, structuring, fraud merchants, mule graph.

  python scripts/generate_sample_data.py ./data
"""
import json
import random
import sys
from datetime import datetime, timedelta
import pandas as pd

random.seed(42)
FRAUD_MERCHANTS = ["MERCH-8812", "MERCH-9041", "MERCH-7712"]


def main(out_dir: str = "./data"):
    accounts = [f"ACC-{i:07d}" for i in range(1, 201)]
    devices = [f"DEV-{i:06X}" for i in range(1, 151)]

    # --- device fingerprints ---
    dev_rows = []
    for i, d in enumerate(devices):
        rooted = i % 25 == 0
        dev_rows.append({
            "device_id": d, "device_type": "MOBILE", "os": "Android 14",
            "locale": "en_US" if rooted else "ne_NP",
            "is_rooted_or_jailbroken": rooted, "vpn_detected": i % 30 == 0,
            "tor_exit_node": False, "num_accounts_seen_on_device": 4 if i % 40 == 0 else 1,
        })
    with open(f"{out_dir}/device_fingerprints.json", "w") as f:
        json.dump(dev_rows, f)

    # --- customer profiles ---
    prof_rows = [{
        "account_id": a, "avg_monthly_txn_count": random.randint(10, 60),
        "avg_monthly_txn_value_npr": random.uniform(20000, 300000),
        "is_dormant": random.random() < 0.05,
    } for a in accounts]
    pd.DataFrame(prof_rows).to_csv(f"{out_dir}/customer_profiles.csv", index=False)

    # --- transactions + labels ---
    t0 = datetime(2026, 7, 1)
    txn_rows, label_rows, edge_rows = [], [], []
    n = 0

    def add(acc, cp, amount, ttype, ts, fraud, dev=None):
        nonlocal n
        n += 1
        tid = f"TXN-{ts:%Y%m%d}-{n:08X}"
        txn_rows.append({
            "txn_id": tid, "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S.000"),
            "account_id": acc, "counterparty_id": cp, "txn_type": ttype,
            "amount_npr": round(amount, 2), "channel": "MOBILE_APP",
            "device_id": dev or random.choice(devices),
            "ip_address": f"103.10.{random.randint(0,255)}.{random.randint(1,254)}",
            "is_international": False,
            "latitude": 27.7 + random.uniform(-0.1, 0.1),
            "longitude": 85.3 + random.uniform(-0.1, 0.1),
        })
        label_rows.append({"txn_id": tid, "is_fraud": fraud})
        if cp.startswith("ACC"):
            edge_rows.append({"source": acc, "target": cp, "txn_id": tid,
                              "amount_npr": round(amount, 2)})

    # normal traffic
    for _ in range(4000):
        add(random.choice(accounts), f"MERCH-{random.randint(1000, 7000)}",
            random.uniform(100, 40000), random.choice(["ESEWA_P2P", "KHALTI_QR", "CARD_POS"]),
            t0 + timedelta(minutes=random.randint(0, 20000)), False)

    # fraud: structuring bursts to fraud merchants at night
    for _ in range(60):
        acc = random.choice(accounts)
        base = t0 + timedelta(days=random.randint(0, 10), hours=2)
        for k in range(4):
            add(acc, random.choice(FRAUD_MERCHANTS),
                random.choice([9999, 49999, 99999]) - random.uniform(0, 500),
                "ESEWA_P2P", base + timedelta(seconds=k * 10), True)

    # mule ring: 7 accounts feed one collector
    collector = "ACC-0000199"
    ring = accounts[190:197]
    for src in ring:
        for _ in range(5):
            add(src, collector, random.uniform(9000, 9999), "ESEWA_P2P",
                t0 + timedelta(hours=random.randint(0, 200)), True)

    # === inject noise per the data dictionary ===
    tdf = pd.DataFrame(txn_rows)
    rng = random.Random(7)
    n = len(tdf)
    # 0.9% UTC timestamps (mostly "ATM"-style)
    idx = rng.sample(range(n), max(1, int(n * 0.009)))
    tdf.loc[idx, "timestamp"] = tdf.loc[idx, "timestamp"].str[:19] + "Z"
    tdf.loc[idx, "channel"] = "ATM"
    # 12% amounts at 2dp only
    idx = rng.sample(range(n), int(n * 0.12))
    tdf.loc[idx, "amount_npr"] = tdf.loc[idx, "amount_npr"].round(2)
    # malformed IPs
    idx = rng.sample(range(n), int(n * 0.03))
    tdf.loc[idx, "ip_address"] = rng.choice(["127.0.0.1", "0.0.0.0", "10.4.4.4"])
    # MCC column with 4.2% nulls
    tdf["mcc"] = tdf["txn_type"].map({"ESEWA_P2P": "4829", "KHALTI_QR": "5411",
                                      "CARD_POS": "5999"}).fillna("6011")
    idx = rng.sample(range(n), int(n * 0.042))
    tdf.loc[idx, "mcc"] = None
    # 8.1% null device_id on WEB channel
    idx = rng.sample(range(n), int(n * 0.081))
    tdf.loc[idx, "device_id"] = None
    tdf.loc[idx, "channel"] = "WEB"
    # boolean strings instead of bools
    tdf["is_international"] = tdf["is_international"].map({True: "True", False: "False"})
    tdf.to_csv(f"{out_dir}/transactions_raw.csv", index=False)
    pd.DataFrame(label_rows).to_csv(f"{out_dir}/fraud_labels_train.csv", index=False)

    # --- graph nodes/edges ---
    node_rows = [{"id": a, "is_fraud_seed": a == collector,
                  "risk_tier": "WATCHLIST" if a == collector else "LOW"} for a in accounts]
    pd.DataFrame(node_rows).to_csv(f"{out_dir}/account_graph_nodes.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(f"{out_dir}/account_graph_edges.csv", index=False)

    fraud_n = sum(1 for r in label_rows if r["is_fraud"])
    print(f"generated {len(txn_rows)} txns ({fraud_n} fraud, "
          f"{fraud_n/len(txn_rows):.1%}) -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "./data")
