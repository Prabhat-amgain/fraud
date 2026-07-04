"""Noise-cleaning transformers — STRATEGY PATTERN.

Each transformer is an independent class with a single transform(df) method.
The feature service (features.py) runs them as a chain; adding a new cleaning
rule = adding one class to PIPELINE, nothing else changes.

Covers every noise issue in the data dictionary:
  1. TimestampNormalizer  - 0.9% of ATM txns stamped UTC -> convert to NPT (+5:45)
  2. AmountNormalizer     - mixed 2dp/4dp amounts -> uniform 4dp
  3. IpSanitizer          - 127.*/0.0.0.0/10.* etc -> nulled + ip_malformed flag
  4. MccImputer           - ~4.2% null MCC -> data-driven default per txn_type
  5. DeviceMissingFlagger - ~8.1% null device_id (WEB/BRANCH) -> device_missing flag
  6. BooleanCoercer       - "True"/"False" strings (Redis/CSV style) -> 1/0
"""
import numpy as np
import pandas as pd

NPT_OFFSET = pd.Timedelta(hours=5, minutes=45)
BAD_IP_PREFIXES = ("127.", "0.0.0.0", "10.", "192.168.", "169.254.", "255.")
BOOL_MAP = {"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0,
            "t": 1, "f": 0}


class TransformerBase:
    """Strategy interface: transform(df) -> df. Must never raise on
    missing columns — datasets vary."""
    name = "base"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


class TimestampNormalizer(TransformerBase):
    """UTC-stamped rows (suffix 'Z' / '+00:00', mostly ATM) -> NPT (+5:45).
    Without this a 03:14 NPT fraud txn reads as 21:29 -> night_flag wrong."""
    name = "timestamp_npt"

    def transform(self, df):
        if "timestamp" not in df.columns:
            return df
        ts = df["timestamp"].astype(str)
        utc_mask = ts.str.endswith("Z") | ts.str.contains(r"\+00:?00$", regex=True)
        parsed = pd.to_datetime(ts.str.replace("Z", "", regex=False)
                                  .str.replace(r"\+00:?00$", "", regex=True),
                                errors="coerce", format="mixed")
        parsed.loc[utc_mask] = parsed.loc[utc_mask] + NPT_OFFSET
        df["timestamp_npt"] = parsed
        n = int(utc_mask.sum())
        if n:
            print(f"  [clean] timestamps: {n} UTC rows shifted to NPT (+5:45)")
        return df


class AmountNormalizer(TransformerBase):
    """Mixed 2dp / 4dp amounts -> uniform 4dp numeric."""
    name = "amount_4dp"

    def transform(self, df):
        if "amount_npr" not in df.columns:
            return df
        df["amount_npr"] = pd.to_numeric(df["amount_npr"],
                                         errors="coerce").round(4)
        bad = int(df["amount_npr"].isna().sum())
        df["amount_npr"] = df["amount_npr"].fillna(0.0)
        print(f"  [clean] amounts normalized to 4dp"
              + (f" ({bad} non-numeric -> 0)" if bad else ""))
        return df


class IpSanitizer(TransformerBase):
    """Null out loopback/private/reserved IPs BEFORE any geo use; keep a
    flag — malformed IPs are themselves weakly suspicious."""
    name = "ip_sanitize"

    def transform(self, df):
        if "ip_address" not in df.columns:
            return df
        ip = df["ip_address"].astype(str)
        bad = ip.str.startswith(BAD_IP_PREFIXES) | ip.isin(["nan", "None", ""])
        df["ip_malformed"] = bad.astype(int)
        df.loc[bad, "ip_address"] = np.nan
        print(f"  [clean] IPs: {int(bad.sum())} malformed nulled "
              f"(ip_malformed flag added)")
        return df


class MccImputer(TransformerBase):
    """Null MCC (~4.2%) -> data-driven default: the modal MCC of that
    txn_type (learned from non-null rows). Adds mcc_imputed flag."""
    name = "mcc_impute"

    def transform(self, df):
        mcc_col = next((c for c in ("mcc", "merchant_category_code")
                        if c in df.columns), None)
        if mcc_col is None or "txn_type" not in df.columns:
            return df
        null_mask = df[mcc_col].isna() | (df[mcc_col].astype(str)
                                          .isin(["", "nan", "None"]))
        df["mcc_imputed"] = null_mask.astype(int)
        defaults = (df.loc[~null_mask].groupby("txn_type")[mcc_col]
                    .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "0000"))
        df.loc[null_mask, mcc_col] = df.loc[null_mask, "txn_type"].map(defaults)
        df[mcc_col] = df[mcc_col].fillna("0000")
        print(f"  [clean] MCC: {int(null_mask.sum())} nulls imputed from "
              f"txn_type modal MCC")
        return df


class DeviceMissingFlagger(TransformerBase):
    """~8.1% null device_id is EXPECTED (WEB/BRANCH) -> feature, not a crash."""
    name = "device_missing"

    def transform(self, df):
        if "device_id" not in df.columns:
            df["device_missing"] = 1
            return df
        missing = df["device_id"].isna() | (df["device_id"].astype(str)
                                            .isin(["", "nan", "None"]))
        df["device_missing"] = missing.astype(int)
        df.loc[missing, "device_id"] = np.nan
        print(f"  [clean] device_id: {int(missing.sum())} missing -> "
              f"device_missing flag")
        return df


class BooleanCoercer(TransformerBase):
    """'True'/'False' strings (Redis-style, CSV bools) -> 1/0 across ALL
    object columns whose values are boolean-like."""
    name = "bool_coerce"

    def transform(self, df):
        fixed = []
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].astype(int); fixed.append(c)
            elif df[c].dtype == object:
                vals = set(df[c].dropna().astype(str).str.lower().unique())
                if vals and vals <= set(BOOL_MAP):
                    df[c] = (df[c].astype(str).str.lower().map(BOOL_MAP)
                             .fillna(0).astype(int))
                    fixed.append(c)
        if fixed:
            print(f"  [clean] boolean strings coerced to 0/1: {fixed}")
        return df


PIPELINE: list[TransformerBase] = [
    TimestampNormalizer(),
    AmountNormalizer(),
    IpSanitizer(),
    MccImputer(),
    DeviceMissingFlagger(),
    BooleanCoercer(),
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full transformer chain."""
    print("cleaning: running noise transformer chain...")
    for t in PIPELINE:
        df = t.transform(df)
    return df
