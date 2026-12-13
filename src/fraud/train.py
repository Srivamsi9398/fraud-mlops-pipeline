"""Train, evaluate, and (if it beats the champion) promote a fraud model in the MLflow registry."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

MODEL_NAME = "fraud-xgb"
MIN_PRECISION = 0.60       # alert budget: at most ~2 false alerts for every 3 true ones
PROMOTE_TOLERANCE = 0.005  # challenger may not be worse than champion by more than this PR-AUC


@dataclass
class Metrics:
    pr_auc: float
    roc_auc: float
    threshold: float
    precision: float
    recall: float
    alerts_per_1k: float


def pick_threshold(y, p, min_precision=MIN_PRECISION) -> float:
    """Lowest threshold whose validation precision meets the alert budget (max recall).
    If the model can never reach that precision, fall back to its best-F1 threshold."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= min_precision)[0]
    if len(ok):
        return float(thr[ok[0]])
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def evaluate(y, p, threshold) -> Metrics:
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    return Metrics(
        pr_auc=round(float(average_precision_score(y, p)), 4),
        roc_auc=round(float(roc_auc_score(y, p)), 4),
        threshold=round(threshold, 4),
        precision=round(tp / max(pred.sum(), 1), 4),
        recall=round(tp / max((y == 1).sum(), 1), 4),
        alerts_per_1k=round(1000 * pred.mean(), 2),
    )


def fit_xgb(train: pd.DataFrame, valid: pd.DataFrame, params: dict | None = None) -> xgb.XGBClassifier:
    pos = train.is_fraud.mean()
    params = {"n_estimators": 600, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 5, "eval_metric": "aucpr",
              "scale_pos_weight": round((1 - pos) / pos ** 0.5 / 10, 2), "early_stopping_rounds": 50,
              "random_state": 7, **(params or {})}
    m = xgb.XGBClassifier(**params)
    m.fit(train[FEATURES], train.is_fraud, eval_set=[(valid[FEATURES], valid.is_fraud)], verbose=False)
    return m


def champion_metrics(client: MlflowClient, test: pd.DataFrame) -> Metrics | None:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception:
        return None
    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@champion")
    return evaluate(test.is_fraud.to_numpy(), model.predict_proba(test[FEATURES])[:, 1],
                    float(mv.tags.get("threshold", 0.5)))


def train_and_maybe_promote(train, valid, test, run_name: str, reason: str = "scheduled") -> dict:
    client = MlflowClient()
    mlflow.set_experiment("fraud-detection")
    y_va, y_te = valid.is_fraud.to_numpy(), test.is_fraud.to_numpy()

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"trigger": reason, "train_rows": len(train), "train_end": str(train.ts.max())})

        # baseline: scaled logistic regression, so the XGBoost lift is measured, not assumed
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        lr.fit(train[FEATURES], train.is_fraud)
        lr_thr = pick_threshold(y_va, lr.predict_proba(valid[FEATURES])[:, 1])
        base = evaluate(y_te, lr.predict_proba(test[FEATURES])[:, 1], lr_thr)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in asdict(base).items()})

        model = fit_xgb(train, valid)
        thr = pick_threshold(y_va, model.predict_proba(valid[FEATURES])[:, 1])
        new = evaluate(y_te, model.predict_proba(test[FEATURES])[:, 1], thr)
        mlflow.log_params({k: v for k, v in model.get_params().items() if v is not None and k != "missing"})
        mlflow.log_param("best_iteration", model.best_iteration)
        mlflow.log_metrics({f"test_{k}": v for k, v in asdict(new).items()})
        imp = dict(sorted(((f, round(float(v), 4)) for f, v in zip(FEATURES, model.feature_importances_)), key=lambda x: -x[1]))
        mlflow.log_dict(imp, "feature_importance.json")
        train.sample(min(len(train), 50_000), random_state=0)[FEATURES].to_parquet("data/reference.parquet")
        mlflow.log_artifact("data/reference.parquet")

        info = mlflow.xgboost.log_model(model, name="model", input_example=test[FEATURES].head(3),
                                        registered_model_name=MODEL_NAME)
        version = info.registered_model_version
        client.set_model_version_tag(MODEL_NAME, version, "threshold", str(thr))

        champ = champion_metrics(client, test)
        promote = champ is None or new.pr_auc >= champ.pr_auc - PROMOTE_TOLERANCE
        if promote:
            client.set_registered_model_alias(MODEL_NAME, "champion", version)
        mlflow.set_tags({"promoted": promote, "version": version})

    result = {"run_id": run.info.run_id, "version": version, "promoted": promote,
              "challenger": asdict(new), "champion_before": asdict(champ) if champ else None,
              "baseline_logreg": asdict(base), "top_features": dict(list(imp.items())[:5])}
    print(json.dumps(result, indent=2))
    return result
