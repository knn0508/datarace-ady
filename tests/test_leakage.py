"""No-look-ahead tests. A model/feature builder at origin O must be unchanged when all rows after O
are removed (and when their labels are scrambled)."""
import importlib
import numpy as np
import pandas as pd
import pytest

from src.common import baseline

ORIGIN = "2025-02-28"


def _toy():
    rng = np.random.default_rng(0)
    d = pd.date_range("2024-12-01", "2025-04-30")
    rows = [dict(id=f"{t}_{x.date()}_{s}", train_n=t, trip_date=str(x.date()), segment_order=s,
                 n_segments=3, occupancy=rng.random())
            for x in d for t in (1, 2) for s in (1, 2, 3)]
    return pd.DataFrame(rows)


def test_baseline_ignores_future():
    df = _toy()
    past = df[pd.to_datetime(df.trip_date) <= ORIGIN]
    fut = df[pd.to_datetime(df.trip_date) > ORIGIN]
    p1 = baseline.predict(baseline.fit(df, ORIGIN), fut)
    scr = df.copy()
    scr.loc[pd.to_datetime(scr.trip_date) > ORIGIN, "occupancy"] = 99.0
    p2 = baseline.predict(baseline.fit(past, ORIGIN), fut)
    p3 = baseline.predict(baseline.fit(scr, ORIGIN), fut)
    assert np.allclose(p1, p2) and np.allclose(p1, p3)


def test_build_features_ignores_future():
    try:
        mod = importlib.import_module("src.features")
        build = mod.build_features
    except (ImportError, AttributeError):
        pytest.skip("src.features.build_features not delivered yet (Agent 02)")
    df = _toy()
    full = build(df, ORIGIN)
    cut = build(df[pd.to_datetime(df.trip_date) <= ORIGIN], ORIGIN)
    common = full.index.intersection(cut.index)
    pd.testing.assert_frame_equal(full.loc[common].sort_index(), cut.loc[common].sort_index())
    # scrambling post-origin labels must not change features of past rows
    scr = df.copy()
    m = pd.to_datetime(scr.trip_date) > ORIGIN
    scr.loc[m, "occupancy"] = 99.0
    pd.testing.assert_frame_equal(build(scr, ORIGIN).sort_index(), full.sort_index())
