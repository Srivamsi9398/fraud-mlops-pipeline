"""End-to-end pipeline CLI.

  python -m fraud.pipeline train      # month 1-2: simulate -> features -> train -> register champion
  python -m fraud.pipeline monitor    # month 3: fraudsters switch tactics -> drift check -> retrain -> gate -> promote
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mlflow
import pandas as pd

from .drift import drift_report
from .features import FEATURES, build_features, time_split
from .simulate import simulate
from .train import MODEL_NAME, champion_metrics, evaluate, train_and_maybe_promote

PR_AUC_DROP = 0.05   # absolute PR-AUC drop vs. training-time test score
RECALL_DROP = 0.25   # relative recall drop at the production threshold

Path("data").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def cmd_train() -> dict:
    feat = build_features(simulate(days=60, seed=7, start="2026-01-01"))
    feat.to_parquet("data/features_period1.parquet")
    tr, va, te = time_split(feat)
    res = train_and_maybe_promote(tr, va, te, run_name="initial", reason="initial")
    Path("reports/train.json").write_text(json.dumps(res, indent=2))
    return res


def cmd_monitor() -> dict:
    client = mlflow.MlflowClient()
    p1 = pd.read_parquet("data/features_period1.parquet")
    new = build_features(simulate(days=30, seed=11, start="2026-03-02", drift=True))
    ref = pd.read_parquet("data/reference.parquet")

    report = drift_report(ref, new)
    # label feedback arrives (chargebacks); measure the live champion on the new period
    champ_on_new = champion_metrics(client, new)
    report["champion_on_new_period"] = champ_on_new.__dict__ if champ_on_new else None
    report["new_period_fraud_patterns"] = new[new.is_fraud == 1].pattern.value_counts().to_dict()
    # second trigger: performance decay on labelled feedback (catches concept drift PSI can't see,
    # because fraud is <1% of traffic and barely moves input distributions)
    trained = json.loads(Path("reports/train.json").read_text())["challenger"]
    decay = champ_on_new and (champ_on_new.pr_auc < trained["pr_auc"] - PR_AUC_DROP
                              or champ_on_new.recall < trained["recall"] * (1 - RECALL_DROP))
    report["performance_decay"] = bool(decay)
    report["retrain"] = report["retrain"] or bool(decay)
    report["top_psi"] = dict(list(report["psi"].items())[:4])
    print(json.dumps({k: v for k, v in report.items() if k != "psi"}, indent=2))

    if report["retrain"]:
        # retrain on the most recent 60 days: last 30 of period 1 + the new period
        recent = pd.concat([p1[p1.ts >= p1.ts.max() - pd.Timedelta(days=30)], new]).sort_values("ts")
        tr, va, te = time_split(recent)
        report["retrain_result"] = train_and_maybe_promote(tr, va, te, run_name="drift-retrain",
                                                           reason=("performance_decay " if decay else "")
                                                                  + ",".join(report["drifted"]))
        # apples-to-apples on the newest data: old champion's version vs the new one
        old_v = int(report["retrain_result"]["version"]) - 1
        old = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}/{old_v}")
        old_thr = float(client.get_model_version(MODEL_NAME, str(old_v)).tags["threshold"])
        report["old_model_on_new_test"] = evaluate(te.is_fraud.to_numpy(),
                                                   old.predict_proba(te[FEATURES])[:, 1], old_thr).__dict__
    Path("reports/monitor.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "monitor"])
    {"train": cmd_train, "monitor": cmd_monitor}[p.parse_args().command]()


if __name__ == "__main__":
    main()
