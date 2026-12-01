import numpy as np
import pandas as pd
import pytest

from glucoscope.glucotypes import (
    GlucotypeModel,
    explained_variance,
    make_windows,
    smooth,
    summarise_subjects,
    to_five_minute_grid,
)


def synthetic_windows(n_per=60, seed=0):
    """Three obvious groups: flat-low, gently varying, big meal spikes."""
    rng = np.random.default_rng(seed)
    t = np.arange(30)
    low = 78 + rng.normal(0, 2, (n_per, 30))
    mod = 98 + 6 * np.sin(t / 5 + rng.uniform(0, 6, (n_per, 1))) + rng.normal(0, 2, (n_per, 30))
    peak = rng.uniform(8, 20, (n_per, 1))
    sev = 105 + 60 * np.exp(-((t - peak) ** 2) / 20) + rng.normal(0, 3, (n_per, 30))
    w = np.vstack([low, mod, sev])
    truth = np.repeat(["low", "moderate", "severe"], n_per)
    return w, truth


def test_grid_fills_short_gaps_only():
    t = pd.to_datetime(["2020-01-01 00:02", "2020-01-01 00:07", "2020-01-01 00:22", "2020-01-01 00:52"])
    g = to_five_minute_grid(pd.DataFrame({"time": t, "glucose": [100.0, 110, 140, 200]}))
    assert g["time"].iloc[0] == pd.Timestamp("2020-01-01 00:00")
    # 00:10 and 00:15 missing (2 points) -> filled; 00:25..00:45 (5 points) -> left missing
    assert g.set_index("time").loc["2020-01-01 00:15", "glucose"] == pytest.approx(130)
    assert g.set_index("time").loc["2020-01-01 00:30":"2020-01-01 00:45", "glucose"].isna().all()


def test_windows_shape_step_and_per_subject_cap():
    t = pd.date_range("2020-01-01", periods=200, freq="5min")
    data = pd.DataFrame({"subject_id": "a", "time": t, "glucose": np.linspace(80, 120, 200)})
    values, index = make_windows(data)
    assert values.shape[1] == 30
    steps = index["start"].diff().dropna().dt.total_seconds() / 60
    assert set(steps) == {35.0, 40.0}  # 37.5 minutes on a 5-minute grid
    v2, _ = make_windows(data, per_subject=5)
    assert len(v2) == 5


def test_smoothing_leaves_ends_and_preserves_constants():
    x = np.arange(30.0)
    s = smooth(x)[0]
    np.testing.assert_allclose(s[:4], x[:4])
    np.testing.assert_allclose(s[-5:], x[-5:])
    np.testing.assert_allclose(smooth(np.full(30, 5.0)), 5.0)


def test_model_recovers_synthetic_groups_and_predicts():
    w, truth = synthetic_windows()
    m = GlucotypeModel().fit(w)
    assert (m.labels_ == truth).mean() > 0.95
    assert explained_variance(m.distances_, m.labels_) > 0.5
    w_new, truth_new = synthetic_windows(n_per=10, seed=7)
    assert (m.predict(w_new) == truth_new).mean() > 0.9


def test_model_save_load_roundtrip(tmp_path):
    w, _ = synthetic_windows(n_per=20)
    m = GlucotypeModel().fit(w)
    m.save(tmp_path / "m.npz")
    m2 = GlucotypeModel.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(m.predict(w[:10]), m2.predict(w[:10]))


def test_summarise_subjects_picks_most_common():
    idx = pd.DataFrame({"subject_id": ["a"] * 3 + ["b"] * 2, "class": ["low", "low", "severe", "moderate", "moderate"]})
    s = summarise_subjects(idx).set_index("subject_id")
    assert s.loc["a", "glucotype"] == "low" and s.loc["a", "frac_low"] == pytest.approx(2 / 3)
    assert s.loc["b", "frac_severe"] == 0 and s.loc["b", "n_windows"] == 2
