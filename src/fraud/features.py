"""Point-in-time feature engineering.

Every feature for a transaction uses only that user's *earlier* transactions, so the
training data never sees the future (the classic fraud-model leakage bug).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import RISKY

FEATURES = [
    "amount_log", "amount_vs_user_median", "hour", "is_night", "is_foreign", "risky_category",
    "tx_count_10m", "tx_count_1h", "amount_sum_1h", "secs_since_prev", "user_tx_count",
    "new_category_for_user", "new_country_for_user",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    out = pd.DataFrame(index=df.index)
    g = df.groupby("user_id", sort=False)

    out["amount_log"] = np.log1p(df["amount"])
    # median of the user's previous amounts (expanding, shifted -> past only)
    prev_med = g["amount"].transform(lambda s: s.shift(1).expanding().median())
    out["amount_vs_user_median"] = (df["amount"] / prev_med).fillna(1.0).clip(0, 100)
    out["hour"] = df["ts"].dt.hour
    out["is_night"] = out["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    out["is_foreign"] = (df["country"] != "US").astype(int)
    out["risky_category"] = df["category"].isin(RISKY).astype(int)

    # velocity windows: rolling over time per user, minus the current row
    idx = df.set_index("ts")
    for name, win in (("tx_count_10m", "10min"), ("tx_count_1h", "1h")):
        out[name] = (idx.groupby("user_id", sort=False)["amount"].rolling(win).count()
                     .to_numpy() - 1)
    out["amount_sum_1h"] = (idx.groupby("user_id", sort=False)["amount"].rolling("1h").sum()
                            .to_numpy() - df["amount"].to_numpy())

    out["secs_since_prev"] = g["ts"].diff().dt.total_seconds().fillna(7 * 86400).clip(upper=7 * 86400)
    out["user_tx_count"] = g.cumcount()
    out["new_category_for_user"] = (~df.duplicated(["user_id", "category"])).astype(int)
    out["new_country_for_user"] = ((~df.duplicated(["user_id", "country"])) & (df["country"] != "US")).astype(int)

    keep = df[["tx_id", "user_id", "ts", "amount", "category", "country", "is_fraud", "pattern"]]
    return pd.concat([keep, out[FEATURES]], axis=1).sort_values("ts", kind="stable").reset_index(drop=True)


def time_split(feat: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.15):
    """Chronological split: train on the past, tune on the middle, report on the most recent."""
    n = len(feat)
    a, b = int(n * (1 - valid_frac - test_frac)), int(n * (1 - test_frac))
    return feat.iloc[:a], feat.iloc[a:b], feat.iloc[b:]
