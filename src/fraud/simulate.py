"""Synthetic card-transaction generator with labelled fraud.

Real fraud data is private, so this simulator produces transactions with the patterns
fraud teams actually see, plus the legitimate behaviour that looks like fraud:

Fraud patterns
  * account takeover: a burst of 3-8 high-value purchases within minutes, at night,
    in risky merchant categories, often from a foreign country
  * card testing:     many tiny charges in quick succession (enabled by `drift=True`,
    which models fraudsters changing tactics after a model ships)

Legitimate look-alikes
  * travel (foreign purchases), occasional large purchases, late-night shoppers,
    and shopping sprees (bursts of purchases by the real cardholder)

Everything is seeded, so a given (n_users, days, seed) always yields the same data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "fuel", "restaurant", "online_retail", "travel", "electronics",
              "gift_cards", "crypto_exchange", "pharmacy", "utilities"]
RISKY = {"electronics", "gift_cards", "crypto_exchange", "online_retail"}
COUNTRIES = ["US", "US", "US", "US", "US", "CA", "MX", "GB", "IN", "NG", "RU", "BR"]


def simulate(n_users: int = 4000, days: int = 60, fraud_rate: float = 0.004,
             drift: bool = False, seed: int = 7, start: str = "2026-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start)
    rows = []

    users = pd.DataFrame({
        "user_id": np.arange(n_users),
        "amt_mu": rng.normal(3.6, 0.6, n_users),           # log-space typical spend (~$37)
        "tx_per_day": rng.gamma(2.0, 1.1, n_users) + 0.2,
        "night_owl": rng.random(n_users) < 0.08,
        "traveller": rng.random(n_users) < 0.10,
        "fav_cat": rng.integers(0, len(CATEGORIES), n_users),
    })

    for u in users.itertuples(index=False):
        n = rng.poisson(u.tx_per_day * days)
        if n == 0:
            continue
        ts = t0 + pd.to_timedelta(np.sort(rng.random(n) * days), unit="D")
        hour_shift = rng.normal(15 if not u.night_owl else 23, 3.5, n)
        ts = ts.normalize() + pd.to_timedelta(np.mod(hour_shift, 24), unit="h") \
            + pd.to_timedelta(rng.random(n) * 3600, unit="s")
        amt = np.exp(rng.normal(u.amt_mu, 0.55, n))
        big = rng.random(n) < 0.01                               # legit big-ticket purchases
        amt[big] *= rng.uniform(5, 20, big.sum())
        cat = np.where(rng.random(n) < 0.45, u.fav_cat, rng.integers(0, len(CATEGORIES), n))
        foreign = rng.random(n) < (0.12 if u.traveller else 0.01)
        country = np.where(foreign, rng.choice(COUNTRIES[5:], n), "US")
        rows.append(pd.DataFrame({
            "user_id": u.user_id, "ts": ts, "amount": amt.round(2),
            "category": np.array(CATEGORIES)[cat], "country": country,
            "is_fraud": 0, "pattern": "legit"}))

    df = pd.concat(rows, ignore_index=True)

    # legit shopping sprees: bursts that look like takeovers but are the real cardholder
    sprees = []
    for v in rng.choice(users.user_id, int(len(df) * 0.004)):
        k = rng.integers(3, 7)
        st = t0 + pd.Timedelta(days=float(rng.random() * days))
        sprees.append(pd.DataFrame({
            "user_id": v, "ts": st + pd.to_timedelta(np.cumsum(rng.exponential(400, k)), unit="s"),
            "amount": np.exp(rng.normal(users.amt_mu[v] + 0.8, 0.6, k)).round(2),
            "category": rng.choice(["electronics", "online_retail", "restaurant", "travel"], k),
            "country": "US", "is_fraud": 0, "pattern": "legit_spree"}))
    df = pd.concat([df, *sprees], ignore_index=True)

    # account-takeover bursts
    n_events = int(len(df) * fraud_rate / 5)
    victims = rng.choice(users.user_id, n_events)
    frauds = []
    for v in victims:
        k = rng.integers(3, 9)
        start_ts = t0 + pd.Timedelta(days=float(rng.random() * days))
        start_ts = start_ts.normalize() + pd.Timedelta(hours=float(rng.uniform(0, 24)))
        gaps = np.cumsum(rng.exponential(600, k))                # seconds between charges
        mu = users.amt_mu[v] + rng.uniform(0.2, 1.6)
        cats = np.where(rng.random(k) < 0.6, rng.choice(sorted(RISKY), k), rng.choice(CATEGORIES, k))
        frauds.append(pd.DataFrame({
            "user_id": v, "ts": start_ts + pd.to_timedelta(gaps, unit="s"),
            "amount": np.exp(rng.normal(mu, 0.6, k)).round(2),
            "category": cats,
            "country": np.where(rng.random(k) < 0.3, rng.choice(COUNTRIES[5:], k), "US"),
            "is_fraud": 1, "pattern": "account_takeover"}))

    if drift:  # card testing: many tiny charges, mostly domestic, online
        for v in rng.choice(users.user_id, n_events):
            k = rng.integers(6, 15)
            start_ts = t0 + pd.Timedelta(days=float(rng.random() * days))
            gaps = np.cumsum(rng.exponential(25, k))
            frauds.append(pd.DataFrame({
                "user_id": v, "ts": start_ts + pd.to_timedelta(gaps, unit="s"),
                "amount": rng.uniform(0.5, 4.0, k).round(2), "category": "online_retail",
                "country": "US", "is_fraud": 1, "pattern": "card_testing"}))
        df["amount"] = (df["amount"] * 1.15).round(2)               # inflation-style shift in legit spend

    df = pd.concat([df, *frauds], ignore_index=True).sort_values("ts", kind="stable")
    df.insert(0, "tx_id", np.arange(len(df)))
    return df.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--users", type=int, default=4000)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--drift", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--out", default="data/transactions.parquet")
    a = p.parse_args()
    df = simulate(a.users, a.days, drift=a.drift, seed=a.seed, start=a.start)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} transactions, fraud rate {df.is_fraud.mean():.3%} -> {a.out}")


if __name__ == "__main__":
    main()
