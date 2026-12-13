"""Data-drift detection with the Population Stability Index (PSI).

PSI < 0.1 stable · 0.1-0.2 watch · > 0.2 drifted (common industry rule of thumb).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES

PSI_ALERT = 0.2


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                   # (near-)constant or binary feature
        edges = np.unique(np.concatenate([edges, [ref.min() - 1e-9, ref.max() + 1e-9]]))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    scores = {f: round(psi(reference[f], current[f]), 4) for f in FEATURES}
    drifted = {f: s for f, s in scores.items() if s > PSI_ALERT}
    return {"psi": dict(sorted(scores.items(), key=lambda x: -x[1])), "drifted": drifted,
            "retrain": bool(drifted), "threshold": PSI_ALERT}
