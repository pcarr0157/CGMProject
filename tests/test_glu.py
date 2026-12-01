import numpy as np
import pandas as pd
import pytest

from glucoscope.glu import PRESETS, Thresholds, auc_per_minute, fasting_proxy, glu_summary, mad, sgvp, time_in_ranges


def seg(values):
    t = pd.date_range("2020-01-01", periods=len(values), freq="1min")
    return pd.DataFrame({"time": t, "glucose": np.asarray(values, float)})


def test_presets_match_glu():
    assert PRESETS["general"].low == pytest.approx(59.4)
    assert PRESETS["diabetes"].low == pytest.approx(70.2)
    assert PRESETS["pregnancy"].high == pytest.approx(140.4)


def test_auc_of_constant_and_ramp():
    assert auc_per_minute(seg([100] * 10)) == 100
    assert auc_per_minute(seg(np.linspace(80, 120, 41))) == pytest.approx(100)


def test_time_in_range_splits_at_crossings():
    th = Thresholds(70, 180)
    # a straight rise from 60 to 80 spends half its time below 70
    lo, no, hi = time_in_ranges(seg([60, 80]), th)
    assert (lo, no, hi) == pytest.approx((0.5, 0.5, 0.0))
    # 60 -> 200: 10/140 low, 110/140 normal, 20/140 high
    assert time_in_ranges(seg([60, 200]), th) == pytest.approx((10 / 140, 110 / 140, 20 / 140))
    assert time_in_ranges(seg([180, 180]), th) == pytest.approx((0, 0, 1))  # >= high is hyper


def test_mad_unscaled():
    assert mad(np.array([1, 2, 3, 4, 100])) == 1


def test_sgvp_flat_is_nan_and_zigzag_positive():
    assert np.isnan(sgvp(seg([100] * 30)))  # MAD of zero: undefined
    zig = seg([100, 110] * 15)
    # standardised values are -1/+1, so each step has length sqrt(4 + 1)
    assert sgvp(zig) == pytest.approx((np.sqrt(5) - 1) * 100)


def test_sgvp_ignores_scale():
    a = seg(100 + 10 * np.sin(np.arange(200) / 7))
    b = seg(100 + 40 * np.sin(np.arange(200) / 7))
    assert sgvp(a) == pytest.approx(sgvp(b))


def test_fasting_proxy_is_lowest_30_min_mean():
    g = np.r_[np.full(60, 100.0), np.full(30, 80.0), np.full(60, 100.0)]
    assert fasting_proxy(seg(g)) == pytest.approx(80)


def test_summary_end_to_end(readings):
    # two complete days at a steady 100 mg/dL, night value 70 for an hour each night
    n = 2 * 288 + 2
    g = np.full(n, 100.0)
    r = readings(g)
    per_day, per_subject = glu_summary(r, "diabetes")
    assert len(per_day) == 2
    row = per_subject.iloc[0]
    assert row["n_complete_days"] == 2
    assert row["auc_per_min"] == pytest.approx(100)
    assert row["prop_normo"] == pytest.approx(1)
    assert row["fasting_proxy"] == pytest.approx(100)
