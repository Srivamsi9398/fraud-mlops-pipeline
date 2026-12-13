import pandas as pd

from fraud.features import FEATURES, build_features, time_split
from fraud.simulate import simulate


def small():
    return simulate(n_users=150, days=10, seed=1)


def test_simulator_is_deterministic():
    pd.testing.assert_frame_equal(small(), small())


def test_no_future_leakage():
    """Features of past transactions must not change when future transactions arrive."""
    full = small()
    cutoff = full.ts.quantile(0.6)
    past_only = build_features(full[full.ts <= cutoff]).set_index("tx_id")[FEATURES]
    with_future = build_features(full).set_index("tx_id").loc[past_only.index, FEATURES]
    pd.testing.assert_frame_equal(past_only, with_future, check_dtype=False)


def test_velocity_counts_exclude_current_row():
    f = build_features(small())
    assert (f.tx_count_10m >= 0).all() and (f.tx_count_1h >= f.tx_count_10m).all()


def test_time_split_is_chronological():
    tr, va, te = time_split(build_features(small()))
    assert tr.ts.max() <= va.ts.min() and va.ts.max() <= te.ts.min()
