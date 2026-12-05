"""Tests for wind_forecasting/preprocessing/filter_wind_components.py."""
import numpy as np
import polars as pl
import pytest
from scipy.signal import lfilter

from wind_forecasting.preprocessing.filter_wind_components import (
    default_output_path, filter_dataframe, first_ord_filter)

TAU = 30.0


def _df(rng, dt=1.0):
    frames = []
    for cg, n in enumerate([400, 300]):
        t0 = pl.datetime(2024, 1, 1 + 2 * cg)
        frames.append(pl.DataFrame({
            "time": pl.datetime_range(t0, t0 + pl.duration(seconds=dt * (n - 1)), f"{int(dt)}s", eager=True),
            "continuity_group": [cg] * n,
            "ws_horz_wt001": (8 + rng.normal(0, 1, n)).astype(np.float32),
            "ws_vert_wt001": (1 + rng.normal(0, 1, n)).astype(np.float32),
            "nd_cos_wt001": rng.normal(0, 1, n).astype(np.float32),
        }))
    return pl.concat(frames)


def test_matches_controller_filter_and_has_no_startup_transient():
    rng = np.random.default_rng(0)
    x = 8 + rng.normal(0, 1, 500)
    alpha = np.exp(-1 / TAU)
    y = first_ord_filter(x, alpha)
    assert y[0] == pytest.approx((1 - alpha) * x[0] + alpha * x[0])  # starts at x[0], not 0
    # same recursion as the controllers' _first_ord_filter once the transient has decayed
    y_ctrl = lfilter([1 - alpha], [1, -alpha], x)
    np.testing.assert_allclose(y[300:], y_ctrl[300:], rtol=1e-4)


def test_normalized_and_raw_filtering_commute():
    """filter(normalize(x)) == normalize(filter(x)) -> existing normalization consts stay valid."""
    rng = np.random.default_rng(1)
    x = 8 + rng.normal(0, 1, 500)
    alpha, offset, scale = np.exp(-1 / TAU), 3.0, 12.5
    np.testing.assert_allclose(first_ord_filter((x - offset) / scale, alpha),
                               (first_ord_filter(x, alpha) - offset) / scale, atol=1e-12)


def test_nan_runs_restart_filter_without_propagating():
    x = np.r_[np.full(50, 5.0), np.nan, np.nan, np.full(50, 10.0)]
    y = first_ord_filter(x, np.exp(-1 / TAU))
    assert np.isnan(y[50:52]).all()
    np.testing.assert_allclose(y[:50], 5.0)
    np.testing.assert_allclose(y[52:], 10.0)  # restarted at the new run's first value


def test_dataframe_filtering_per_group_and_untouched_columns():
    rng = np.random.default_rng(2)
    df = _df(rng)
    out = filter_dataframe(df, time_const=TAU)
    assert out.schema == df.schema
    assert out["nd_cos_wt001"].equals(df["nd_cos_wt001"])
    for cg in (0, 1):
        raw = df.filter(pl.col("continuity_group") == cg)["ws_horz_wt001"].to_numpy().astype(float)
        got = out.filter(pl.col("continuity_group") == cg)["ws_horz_wt001"].to_numpy()
        np.testing.assert_allclose(got, first_ord_filter(raw, np.exp(-1 / TAU)), rtol=1e-6)
        assert got.std() < raw.std() / 3  # actually low-passed


def test_alpha_uses_native_sampling_interval():
    rng = np.random.default_rng(3)
    df5 = _df(rng, dt=5.0)
    out = filter_dataframe(df5, time_const=TAU)
    raw = df5.filter(pl.col("continuity_group") == 0)["ws_vert_wt001"].to_numpy().astype(float)
    got = out.filter(pl.col("continuity_group") == 0)["ws_vert_wt001"].to_numpy()
    np.testing.assert_allclose(got, first_ord_filter(raw, np.exp(-5 / TAU)), rtol=1e-6)


def test_nulls_preserved():
    df = _df(np.random.default_rng(4)).with_columns(
        pl.when(pl.int_range(pl.len()) == 10).then(None).otherwise(pl.col("ws_horz_wt001")).alias("ws_horz_wt001"))
    out = filter_dataframe(df, time_const=TAU)
    assert out["ws_horz_wt001"].null_count() == 1


def test_default_output_path():
    assert default_output_path("/d/awaken_processed_unsmoothed_normalized.parquet", 30) == \
        "/d/awaken_processed_unsmoothed_lpf30s_normalized.parquet"
