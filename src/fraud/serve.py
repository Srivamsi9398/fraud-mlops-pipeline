"""FastAPI scoring service. Loads the `champion` model from the MLflow registry at start-up.

In production the velocity features come from an online feature store; this API takes
the computed feature vector so the service stays stateless.
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from .features import FEATURES
from .train import MODEL_NAME

STATE: dict = {}


class Transaction(BaseModel):
    tx_id: str
    amount_log: float = Field(ge=0)
    amount_vs_user_median: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    is_night: int = Field(ge=0, le=1)
    is_foreign: int = Field(ge=0, le=1)
    risky_category: int = Field(ge=0, le=1)
    tx_count_10m: float = Field(ge=0)
    tx_count_1h: float = Field(ge=0)
    amount_sum_1h: float = Field(ge=0)
    secs_since_prev: float = Field(ge=0)
    user_tx_count: int = Field(ge=0)
    new_category_for_user: int = Field(ge=0, le=1)
    new_country_for_user: int = Field(ge=0, le=1)


class Score(BaseModel):
    tx_id: str
    fraud_probability: float
    flagged: bool
    model_version: str
    latency_ms: float


def load_champion() -> None:
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, os.getenv("MODEL_ALIAS", "champion"))
    booster = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    STATE.update(model=booster, version=mv.version, threshold=float(mv.tags.get("threshold", 0.5)))


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_champion()
    yield


app = FastAPI(title="Fraud scoring", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": STATE.get("version"), "threshold": STATE.get("threshold")}


@app.post("/score", response_model=Score)
def score(tx: Transaction) -> Score:
    if "model" not in STATE:
        raise HTTPException(503, "model not loaded")
    t = time.perf_counter()
    x = pd.DataFrame([[getattr(tx, f) for f in FEATURES]], columns=FEATURES)
    p = float(STATE["model"].predict_proba(x)[:, 1][0])
    return Score(tx_id=tx.tx_id, fraud_probability=round(p, 5), flagged=p >= STATE["threshold"],
                 model_version=str(STATE["version"]), latency_ms=round((time.perf_counter() - t) * 1000, 3))


@app.post("/reload")
def reload() -> dict:
    load_champion()
    return health()
