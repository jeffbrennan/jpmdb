import numpy as np

from jpmdb.pipeline.gold.analytics import (
    _compute_rolling_band,
    _round,
    gaussian_smooth,
    lowess_smooth,
)


def test_round_handles_none_and_nan() -> None:
    assert _round(None) is None
    assert _round(float("nan")) is None
    assert _round(float("inf")) is None
    assert _round(7.12345, 2) == 7.12


def test_rolling_band_bounds() -> None:
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    p25, p75 = _compute_rolling_band(vals, window=5)
    assert len(p25) == len(vals)
    assert len(p75) == len(vals)
    assert np.all(p25 <= p75)
    assert p25[0] <= p25[-1]
    assert p75[0] <= p75[-1]


def test_lowess_recovers_linear_trend() -> None:
    x = np.arange(50, dtype=float)
    y = 2.0 + 0.1 * x
    smoothed = lowess_smooth(y, x, frac=0.3)
    assert np.allclose(smoothed, y, atol=1e-6)


def test_gaussian_smooth_tracks_local_slump() -> None:
    y = np.array([8.0] * 10 + [3.0, 3.0, 3.0, 3.0, 3.0] + [8.0] * 10)
    smoothed = gaussian_smooth(y, sigma=2.5)
    # Center of the 5-point slump should drop substantially below the 8.0 baseline
    assert smoothed[12] < 5.0
    assert smoothed[0] > 7.5
