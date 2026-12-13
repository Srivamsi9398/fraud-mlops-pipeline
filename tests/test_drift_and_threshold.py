import numpy as np

from fraud.drift import psi
from fraud.train import evaluate, pick_threshold


def test_psi_stable_vs_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, rng.normal(0, 1, 20_000)) < 0.02
    assert psi(ref, rng.normal(0.8, 1, 20_000)) > 0.2


def test_psi_binary_feature():
    ref = np.r_[np.zeros(9000), np.ones(1000)]
    assert psi(ref, np.r_[np.zeros(6000), np.ones(4000)]) > 0.2


def test_threshold_meets_precision_budget():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    p = np.clip(y * 0.5 + rng.random(5000) * 0.6, 0, 1)
    thr = pick_threshold(y, p, 0.6)
    assert evaluate(y, p, thr).precision >= 0.6
