"""Measure /score latency in-process (TestClient) against the current champion. Run after `make train`."""
import json, os, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
import pandas as pd
from fastapi.testclient import TestClient
from fraud.serve import app
from fraud.features import FEATURES

rows = pd.read_parquet("data/features_period1.parquet").sample(2000, random_state=0)
with TestClient(app) as c:
    for r in rows.head(50).itertuples():                       # warm-up
        c.post("/score", json={"tx_id": str(r.tx_id), **{f: getattr(r, f) for f in FEATURES}})
    t = []
    for r in rows.itertuples():
        s = time.perf_counter()
        c.post("/score", json={"tx_id": str(r.tx_id), **{f: getattr(r, f) for f in FEATURES}})
        t.append((time.perf_counter() - s) * 1000)
t.sort()
res = {"requests": len(t), "p50_ms": round(statistics.median(t), 2), "p95_ms": round(t[int(.95 * len(t))], 2),
       "p99_ms": round(t[int(.99 * len(t))], 2)}
Path("reports/latency.json").write_text(json.dumps(res, indent=2)); print(res)
