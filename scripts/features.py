"""Shared feature builder — the SINGLE source of truth for model features.
Used by train_behavior.py AND batch_predict.py so train/serve can never skew.

Auto-detects available columns, so it works even if the real dataset's
column names differ slightly from the practice dictionary:
- transactions_raw.csv  : base (chunked, filtered to wanted txn_ids)
- velocity_snapshots.csv: all numeric cols joined on txn_id  (prefix vel_)
- geo_events.csv        : all numeric/bool cols joined on txn_id (prefix geo_)
- device_fingerprints.json: risk flags joined on device_id   (prefix dev_)
- customer_profiles.csv : numeric/bool cols joined on account_id (prefix prof_)
- account_graph_nodes.csv: is_fraud_seed for counterparty    (cp_fraud_seed)
Engineered: log_amount, z_score (full-history per-account stats),
threshold_dist (structuring), hour, night_flag, categorical codes.
"""
import json
import os
import numpy as np
import pandas as pd
from transformers import clean, BooleanCoercer, NPT_OFFSET

CHUNK = 500_000
THRESHOLDS = np.array([9_999, 49_999, 99_999, 999_999])
CAT_COLS = ["txn_type", "channel", "auth_method", "currency",
            "mcc", "merchant_category_code"]
ID_LIKE = ("txn_id", "account_id", "counterparty_id", "device_id", "id",
           "snapshot_time", "timestamp", "ip", "event_time")


def _numeric_cols(path: str, exclude=ID_LIKE) -> list[str]:
    sniff = pd.read_csv(path, nrows=200)
    cols = []
    for c in sniff.columns:
        if any(k in c.lower() for k in exclude):
            continue
        if pd.api.types.is_numeric_dtype(sniff[c]) or pd.api.types.is_bool_dtype(sniff[c]):
            cols.append(c)
    return cols


def account_stats(data_dir: str) -> pd.DataFrame:
    """Per-account amount mean/std over FULL history (chunked, cached)."""
    cache = f"{data_dir}/_account_stats_cache.csv"
    if os.path.exists(cache):
        return pd.read_csv(cache).set_index("account_id")
    aggs = []
    for chunk in pd.read_csv(f"{data_dir}/transactions_raw.csv",
                             usecols=["account_id", "amount_npr"], chunksize=CHUNK):
        g = chunk.groupby("account_id")["amount_npr"]
        aggs.append(pd.DataFrame({"s": g.sum(), "s2": (chunk["amount_npr"] ** 2)
                                  .groupby(chunk["account_id"]).sum(), "n": g.count()}))
    a = pd.concat(aggs).groupby(level=0).sum()
    a["avg_amount"] = a.s / a.n
    a["std_amount"] = np.sqrt(np.maximum(a.s2 / a.n - a.avg_amount ** 2, 0)).replace(0, 1.0)
    stats = a[["avg_amount", "std_amount"]]
    stats.rename_axis("account_id").reset_index().to_csv(cache, index=False)
    return stats




def sequence_features(data_dir: str) -> pd.DataFrame:
    """Per-txn SEQUENCE + RELATIONAL features over FULL history (cached).
    These are the fraud-separators when raw features look normal:
    fraud mimics global behavior but breaks the ACCOUNT's own rhythm."""
    cache = f"{data_dir}/_seq_cache.parquet"
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    cols = ["txn_id", "account_id", "counterparty_id", "timestamp", "amount_npr",
            "device_id", "ip_address", "terminal_id", "merchant_category_code"]
    t = pd.read_csv(f"{data_dir}/transactions_raw.csv", usecols=lambda c: c in cols)
    ts = t["timestamp"].astype(str)
    utc = ts.str.endswith("Z") | ts.str.contains(r"\+00:?00$", regex=True)
    t["_ts"] = pd.to_datetime(ts.str.replace("Z", "", regex=False)
                              .str.replace(r"\+00:?00$", "", regex=True),
                              errors="coerce", format="mixed")
    t.loc[utc, "_ts"] = t.loc[utc, "_ts"] + NPT_OFFSET
    t = t.sort_values(["account_id", "_ts"], kind="stable")

    g = t.groupby("account_id", sort=False)
    t["secs_since_prev"] = (t["_ts"] - g["_ts"].shift(1)).dt.total_seconds()
    t["prev_amount"] = g["amount_npr"].shift(1)
    t["amount_vs_prev"] = t["amount_npr"] / (t["prev_amount"].abs() + 1.0)
    roll = g["amount_npr"].rolling(5, min_periods=1)
    t["roll5_mean"] = roll.mean().reset_index(level=0, drop=True)
    t["roll5_std"] = roll.std().reset_index(level=0, drop=True)
    t["amount_vs_roll5"] = t["amount_npr"] / (t["roll5_mean"].abs() + 1.0)
    # first time this account pays this counterparty = classic fraud tell
    t["new_counterparty"] = (~t.duplicated(["account_id", "counterparty_id"])).astype(int)
    # counterparty structure: how many txns/senders funnel into it (mule tell)
    cp_in = t["counterparty_id"].value_counts()
    cp_senders = t.groupby("counterparty_id")["account_id"].nunique()
    t["cp_in_degree"] = t["counterparty_id"].map(cp_in).fillna(0)
    t["cp_unique_senders"] = t["counterparty_id"].map(cp_senders).fillna(0)

    # how many times has this exact (account -> counterparty) pair transacted
    t["pair_count_prior"] = t.groupby(
        ["account_id", "counterparty_id"], sort=False).cumcount()

    # fraud-exposure rates from TRAIN labels with OUT-OF-FOLD encoding:
    # labeled rows get rates computed from OTHER folds only (own label can
    # never influence own feature); unlabeled/eval rows get full-train rates.
    lab_path = f"{data_dir}/fraud_labels_train.csv"
    if os.path.exists(lab_path):
        lab = pd.read_csv(lab_path)[["txn_id", "is_fraud"]]
        t = t.merge(lab, on="txn_id", how="left")
        labeled = t["is_fraud"].notna()
        prior = float(lab["is_fraud"].mean())
        K, NF = 20.0, 5
        fold = (pd.util.hash_pandas_object(t["txn_id"], index=False)
                % NF).astype(int)
        yv = t["is_fraud"].fillna(0.0)
        rate_keys = [("counterparty_id", "cp_fraud_rate"),
                     ("account_id", "acct_fraud_rate")]
        for extra_key, extra_name in (("device_id", "dev_fraud_rate"),
                                      ("ip_address", "ip_fraud_rate"),
                                      ("terminal_id", "term_fraud_rate"),
                                      ("merchant_category_code", "mcc_fraud_rate")):
            if extra_key in t.columns:
                rate_keys.append((extra_key, extra_name))
        for keycol, name in rate_keys:
            kv = t[keycol].astype(str)
            g_all = yv[labeled].groupby(kv[labeled])
            sum_all = kv.map(g_all.sum()).fillna(0.0).astype(float)
            cnt_all = kv.map(g_all.count()).fillna(0.0).astype(float)
            # per-fold sums/counts to subtract for labeled rows
            fsum = pd.Series(0.0, index=t.index)
            fcnt = pd.Series(0.0, index=t.index)
            for f_ in range(NF):
                m = (labeled & (fold == f_)).to_numpy()
                gf = yv[m].groupby(kv[m])
                fsum.loc[m] = kv.loc[m].map(gf.sum()).fillna(0.0).astype(float)
                fcnt.loc[m] = kv.loc[m].map(gf.count()).fillna(0.0).astype(float)
            t[name] = ((sum_all - fsum + K * prior)
                       / (cnt_all - fcnt + K)).clip(0, 1)
        t = t.drop(columns=["is_fraud"])

    t["fraud_merchant"] = t["counterparty_id"].isin(
        ["MERCH-8812", "MERCH-9041", "MERCH-7712"]).astype(int)
    out_cols = ["txn_id", "secs_since_prev", "amount_vs_prev", "roll5_std",
                "amount_vs_roll5", "new_counterparty", "cp_in_degree",
                "cp_unique_senders", "pair_count_prior", "fraud_merchant"] + \
               [c for c in ("cp_fraud_rate", "acct_fraud_rate", "dev_fraud_rate",
                            "ip_fraud_rate", "term_fraud_rate", "mcc_fraud_rate")
                if c in t.columns]
    out = t[out_cols].fillna({"secs_since_prev": -1, "amount_vs_prev": 1,
                              "roll5_std": 0, "amount_vs_roll5": 1})
    out.to_parquet(cache, index=False)
    return out

def build_features(data_dir: str, txn_ids: set | None = None,
                   cat_maps: dict | None = None, cache_name: str | None = None):
    """Returns (df, feature_cols, cat_maps). df keeps txn_id/account_id/counterparty_id.

    FEATURE STORE: pass cache_name (e.g. "train", "eval") to save/reuse the
    cleaned+joined matrix as parquet — extract -> clean -> SAVE -> feed.
    Delete data/_feat_*.parquet after changing features or retraining."""
    if cache_name:
        fpath = f"{data_dir}/_feat_{cache_name}.parquet"
        mpath = f"{data_dir}/_feat_{cache_name}_meta.json"
        if os.path.exists(fpath) and os.path.exists(mpath):
            with open(mpath) as f:
                meta = json.load(f)
            df = pd.read_parquet(fpath)
            if txn_ids is None or len(df) == len(set(df["txn_id"]) & set(txn_ids)):
                print(f"features: LOADED CACHE {fpath} "
                      f"({len(df)} rows, {len(meta['feature_cols'])} features)")
                return df, meta["feature_cols"], meta["cat_maps"]
            print("features: cache stale (txn_ids differ) -> rebuilding")

    # --- base transactions (chunked filter) ---
    parts = []
    for chunk in pd.read_csv(f"{data_dir}/transactions_raw.csv", chunksize=CHUNK,
                             low_memory=False):
        if txn_ids is not None:
            chunk = chunk[chunk["txn_id"].isin(txn_ids)]
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("txn_id")
    print(f"features: base {len(df)} txns, {len(df.columns)} raw cols")

    # === NOISE CLEANING (strategy-pattern transformer chain) ===
    df = clean(df)

    feature_cols: list[str] = []

    # --- engineered from base ---
    df["log_amount"] = np.log1p(df["amount_npr"])
    df["threshold_dist"] = np.min(
        np.abs(df["amount_npr"].to_numpy()[:, None] - THRESHOLDS[None, :]), axis=1)
    df["near_threshold"] = (df["threshold_dist"] <= 600).astype(int)
    ts = df["timestamp_npt"] if "timestamp_npt" in df.columns else \
        pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    df["hour"] = ts.dt.hour.fillna(12).astype(int)
    df["night_flag"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    # documented hidden pattern #3: ATO clusters at 01:00-04:00 NPT
    df["night_0104"] = df["hour"].isin([1, 2, 3]).astype(int)
    feature_cols += ["amount_npr", "log_amount", "threshold_dist",
                     "near_threshold", "hour", "night_flag", "night_0104"]
    for flag in ("ip_malformed", "mcc_imputed", "device_missing"):
        if flag in df.columns:
            feature_cols.append(flag)
    if "is_international" in df.columns:
        df["is_international"] = df["is_international"].fillna(False).astype(int)
        feature_cols.append("is_international")

    # --- z-score vs full-history per-account stats ---
    stats = account_stats(data_dir)
    df = df.join(stats, on="account_id")
    df["z_score"] = ((df["amount_npr"] - df["avg_amount"])
                     / df["std_amount"].replace(0, 1.0)).fillna(0)
    df["abs_z"] = df["z_score"].abs()
    df["amount_vs_avg"] = df["amount_npr"] / (df["avg_amount"].abs() + 1.0)
    feature_cols += ["z_score", "abs_z", "amount_vs_avg"]

    # --- sequence + relational features (the anti-mimicry signal) ---
    seq = sequence_features(data_dir)
    # transactions_raw contains a few txn_ids twice (noise); seq keeps both
    # rows, so an un-deduped merge would duplicate those txns downstream
    df = df.merge(seq.drop_duplicates("txn_id"), on="txn_id", how="left")
    seq_cols = [c for c in seq.columns if c != "txn_id"]
    feature_cols += seq_cols
    print(f"features: joined sequence/relational -> +{len(seq_cols)} cols")

    # --- categorical codes (consistent mapping saved with model) ---
    if cat_maps is None:
        cat_maps = {}
        for c in CAT_COLS:
            if c in df.columns:
                cat_maps[c] = sorted(df[c].dropna().astype(str).unique().tolist())
    for c, values in cat_maps.items():
        if c in df.columns:
            lookup = {v: i for i, v in enumerate(values)}
            df[f"{c}_code"] = df[c].astype(str).map(lookup).fillna(-1).astype(int)
            feature_cols.append(f"{c}_code")

    # --- join helpers ---
    def join_csv(fname, key, prefix):
        nonlocal df
        path = f"{data_dir}/{fname}"
        if not os.path.exists(path):
            print(f"features: {fname} absent, skipped")
            return
        aux_parts = []
        keyset = set(df[key].dropna())
        for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
            if key not in chunk.columns:
                print(f"features: {fname} has no {key} column, skipped")
                return
            aux_parts.append(chunk[chunk[key].isin(keyset)])
        aux = pd.concat(aux_parts, ignore_index=True).drop_duplicates(key)
        aux = BooleanCoercer().transform(aux)   # "True"/"False" -> 1/0
        cols = [c for c in aux.columns
                if c != key
                and not any(k in c.lower() for k in ID_LIKE)
                and pd.api.types.is_numeric_dtype(aux[c])]
        if not cols:
            return
        aux = aux[[key] + cols]
        aux = aux.rename(columns={c: f"{prefix}{c}" for c in cols})
        df = df.merge(aux, on=key, how="left")
        added = [f"{prefix}{c}" for c in cols]
        feature_cols.extend(added)
        print(f"features: joined {fname} -> +{len(added)} cols")

    join_csv("velocity_snapshots.csv", "txn_id", "vel_")
    join_csv("geo_events.csv", "txn_id", "geo_")
    join_csv("customer_profiles.csv", "account_id", "prof_")

    # documented hidden pattern #5: dormancy break + z-score > 3 (8x lift,
    # measured 55x here) — explicit interaction so tiny pockets survive
    # tree regularization
    if "vel_dormancy_break" in df.columns and "vel_z_score_amount" in df.columns:
        df["dormancy_z3"] = (df["vel_dormancy_break"].fillna(0).astype(float)
                             * (pd.to_numeric(df["vel_z_score_amount"],
                                              errors="coerce").fillna(0) > 3))
        df["dormancy_z3"] = df["dormancy_z3"].astype(float)
        feature_cols.append("dormancy_z3")

    # --- device flags ---
    dpath = f"{data_dir}/device_fingerprints.json"
    if os.path.exists(dpath) and "device_id" in df.columns:
        with open(dpath) as f:
            devs = pd.DataFrame(json.load(f))
        if "locale" in devs.columns:
            devs["dev_enus"] = (devs["locale"].astype(str) == "en_US").astype(int)
        keep = {"is_rooted_or_jailbroken": "dev_rooted", "vpn_detected": "dev_vpn",
                "tor_exit_node": "dev_tor", "dev_enus": "dev_enus",
                "num_accounts_seen_on_device": "dev_num_accounts"}
        cols = {k: v for k, v in keep.items() if k in devs.columns}
        devs = devs[["device_id"] + list(cols)].rename(columns=cols)
        for c in cols.values():
            devs[c] = devs[c].fillna(0).astype(float)
        df = df.merge(devs.drop_duplicates("device_id"), on="device_id", how="left")
        feature_cols.extend(cols.values())
        if "dev_rooted" in df.columns and "dev_enus" in df.columns:
            df["rooted_enus"] = (df["dev_rooted"].fillna(0)
                                 * df["dev_enus"].fillna(0))
            feature_cols.append("rooted_enus")
        print(f"features: joined devices -> +{len(cols)} cols")

    # --- counterparty is a known fraud seed (graph signal, huge lift) ---
    npath = f"{data_dir}/account_graph_nodes.csv"
    if os.path.exists(npath):
        nodes = pd.read_csv(npath)
        nid = "id" if "id" in nodes.columns else "account_id"
        if "is_fraud_seed" in nodes.columns:
            seeds = nodes[[nid, "is_fraud_seed"]].rename(
                columns={nid: "counterparty_id", "is_fraud_seed": "cp_fraud_seed"})
            seeds["cp_fraud_seed"] = seeds["cp_fraud_seed"].fillna(False).astype(int)
            df = df.merge(seeds.drop_duplicates("counterparty_id"),
                          on="counterparty_id", how="left")
            df["cp_fraud_seed"] = df["cp_fraud_seed"].fillna(0)
            feature_cols.append("cp_fraud_seed")
            print("features: joined graph nodes -> +1 col (cp_fraud_seed)")

    # --- graph ML scores from train_graph.py (optional, if run) ---
    gpath = f"{data_dir}/_graph_scores.csv"
    if os.path.exists(gpath):
        gs = pd.read_csv(gpath)
        df = df.merge(gs.rename(columns={"gnn_score": "acct_gnn"}),
                      on="account_id", how="left")
        df = df.merge(gs.rename(columns={"account_id": "counterparty_id",
                                         "gnn_score": "cp_gnn"}),
                      on="counterparty_id", how="left")
        df[["acct_gnn", "cp_gnn"]] = df[["acct_gnn", "cp_gnn"]].fillna(0)
        feature_cols += ["acct_gnn", "cp_gnn"]
        print("features: joined graph ML scores -> +2 cols (acct_gnn, cp_gnn)")

    # --- OTP-log signals (available pre-decision; SIM-swap tell) ---
    opath = f"{data_dir}/otp_logs.csv"
    if os.path.exists(opath):
        o = pd.read_csv(opath, usecols=lambda c: c in
                        ("txn_id", "sim_swap_suspected", "channel_1_status",
                         "attempt_count_ch1")).drop_duplicates("txn_id")
        o["otp_present"] = 1
        o["otp_sim_swap"] = o.get("sim_swap_suspected", "").astype(str) \
            .str.lower().isin(["true", "1"]).astype(int)
        st = o.get("channel_1_status", "").astype(str)
        o["otp_ch1_expired"] = (st == "EXPIRED").astype(int)
        o["otp_ch1_failed"] = (st == "FAILED").astype(int)
        o["otp_attempts"] = pd.to_numeric(o.get("attempt_count_ch1", 0),
                                          errors="coerce").fillna(0)
        ocols = ["otp_present", "otp_sim_swap", "otp_ch1_expired",
                 "otp_ch1_failed", "otp_attempts"]
        df = df.merge(o[["txn_id"] + ocols], on="txn_id", how="left")
        df[ocols] = df[ocols].fillna(0)
        feature_cols += ocols
        print(f"features: joined otp_logs -> +{len(ocols)} cols")

    # --- GNN scores (if train_gnn.py has been run) ---
    gpath = f"{data_dir}/gnn_scores.csv"
    if os.path.exists(gpath):
        g = pd.read_csv(gpath)
        g["account_id"] = g["account_id"].astype(str)
        df = df.merge(g.rename(columns={"gnn_score": "gnn_src"}),
                      on="account_id", how="left")
        df = df.merge(g.rename(columns={"account_id": "counterparty_id",
                                        "gnn_score": "gnn_dst"}),
                      on="counterparty_id", how="left")
        df[["gnn_src", "gnn_dst"]] = df[["gnn_src", "gnn_dst"]].fillna(0)
        feature_cols += ["gnn_src", "gnn_dst"]
        print("features: joined GNN scores -> +2 cols (gnn_src, gnn_dst)")

    # de-dup + fill
    feature_cols = list(dict.fromkeys(feature_cols))
    df[feature_cols] = df[feature_cols].apply(
        pd.to_numeric, errors="coerce").fillna(0).astype(float)
    print(f"features: FINAL {len(feature_cols)} features")

    if cache_name:
        keep = list(dict.fromkeys(
            ["txn_id", "account_id", "counterparty_id", "txn_type", "timestamp",
             "timestamp_npt"] + feature_cols))
        keep = [c for c in keep if c in df.columns]
        df[keep].to_parquet(f"{data_dir}/_feat_{cache_name}.parquet", index=False)
        with open(f"{data_dir}/_feat_{cache_name}_meta.json", "w") as f:
            json.dump({"feature_cols": feature_cols, "cat_maps": cat_maps}, f)
        print(f"features: SAVED CACHE _feat_{cache_name}.parquet")
    return df, feature_cols, cat_maps
