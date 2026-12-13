# Fraud Detection MLOps Pipeline

XGBoost fraud model with the parts that matter after the notebook: leakage-safe features, a measured baseline, an MLflow model registry with a promotion gate, drift **and** performance-decay monitoring, automated retraining, and a FastAPI scoring service.

The interesting result: when fraudsters changed tactics, **feature-drift monitoring (PSI) saw nothing** — while the live model's recall fell from 34% to 15%. A second trigger on labelled feedback caught it, retrained, and the new model recovered **PR-AUC 0.30 → 0.89** on the newest data.

> Data is synthetic (real card data is private). `src/fraud/simulate.py` generates ~590K transactions for 4,000 cardholders with realistic fraud patterns *and* legitimate look-alikes (travel, big purchases, shopping sprees). Every number below comes from `make all` and is reproducible from the seeds.

## Results

**Months 1–2 · initial model** (chronological split, test = most recent 15%, fraud rate 0.45%)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Alerts / 1K tx |
|---|---|---|---|---|---|
| Logistic regression (scaled, baseline) | 0.214 | 0.971 | 0.204 | 0.520 | 11.3 |
| **XGBoost** | **0.479** | 0.977 | **0.603** | 0.344 | **2.5** |

ROC-AUC looks great for both and hides the difference; at 0.45% fraud, PR-AUC and precision at the alert threshold are what a fraud-ops team feels. The threshold is picked on the validation split to keep precision ≥ 60% (an alert budget), then reported on test.

**Month 3 · fraudsters switch to card testing** (bursts of $0.50–$4 charges) + a 15% shift in legit spend

| | PR-AUC | Precision | Recall |
|---|---|---|---|
| Champion v1 on the new period | 0.323 | 0.476 | 0.149 |
| Max feature PSI (`user_tx_count`) | 0.134 — *below the 0.2 alert line* | | |
| v1 on the retrain test window | 0.301 | 0.448 | 0.110 |
| **v2 (auto-retrained, promoted)** on the same window | **0.888** | **0.642** | **0.850** |

Why PSI missed it: fraud is under 1% of traffic, so a new fraud pattern barely moves the input distributions. The pipeline therefore retrains on **either** PSI > 0.2 on any feature **or** a performance drop on chargeback-labelled data (PR-AUC −0.05 absolute, or recall −25% relative).

**Serving** — `/score` latency over 2,000 requests, in-process (no network): p50 1.35 ms · p95 1.55 ms · p99 1.62 ms.

## How it works

```mermaid
flowchart LR
  S[simulate.py<br/>transactions] --> F[features.py<br/>point-in-time features]
  F --> T[train.py<br/>LogReg baseline + XGBoost]
  T -->|log params, metrics, artifacts| M[(MLflow<br/>tracking + registry)]
  T -->|gate: PR-AUC ≥ champion − 0.005| A[alias: champion]
  A --> API[serve.py<br/>FastAPI /score]
  N[new period + labels] --> D[drift.py PSI<br/>+ performance decay]
  D -->|trigger| T
```

| Piece | File | Notes |
|---|---|---|
| Features | `features.py` | 13 features — velocity (10 min / 1 h counts and sums), amount vs. the user's own median, new country / category for this user, night, foreign. All use **only earlier transactions**; `test_no_future_leakage` proves it. |
| Training | `train.py` | Chronological train/valid/test split, early stopping on validation PR-AUC, threshold from an alert budget, feature importance logged. |
| Registry + gate | `train.py` | Every model is registered; the `champion` alias moves only if the challenger's PR-AUC is within 0.005 of (or above) the champion's on the same test set. |
| Monitoring | `drift.py`, `pipeline.py` | PSI per feature against a saved training reference sample + decay check on labelled data; retrains on the latest 60 days. |
| Serving | `serve.py` | Loads `models:/fraud-xgb@champion`, Pydantic-validated input, `/reload` after a promotion. |
| CI | `.github/workflows/ci.yml` | Tests, then the full train → monitor → retrain run, then a Docker build. |

Top features (v1 gain): `amount_sum_1h` 0.26 · `tx_count_1h` 0.18 · `is_foreign` 0.14 · `new_country_for_user` 0.09 · `amount_vs_user_median` 0.06. After retraining on card testing, `tx_count_1h` and `tx_count_10m` lead — the model learned the new burst pattern.

## Run it

```bash
make setup      # venv + requirements (macOS: brew install libomp for XGBoost)
make all        # train -> monitor/retrain -> latency benchmark -> tests
make ui         # browse runs, metrics and the model registry
make serve      # http://localhost:8000/docs
```

Outputs land in `reports/` (`train.json`, `monitor.json`, `latency.json`).

## Tests

`make test` — 10 tests: simulator determinism, **no future leakage** in features, chronological split, PSI on stable / shifted / binary data, threshold meets the precision budget, and API tests (health, suspicious > normal score, 422 on invalid input) against a model trained in a temp registry.

## Limits

- Synthetic data: the patterns are realistic, but absolute numbers will differ on real card data.
- Labels arrive instantly here; real chargebacks lag weeks, so the decay trigger would run on a delayed window.
- The API expects precomputed features; in production the velocity features would come from an online feature store.
