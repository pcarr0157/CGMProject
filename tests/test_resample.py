import numpy as np
import pandas as pd

from glucoscope.resample import DaySettings, flag_outliers, is_night, resample_minutes, split_days


def test_resample_interpolates_linearly(readings):
    r = readings([100, 110])
    m = resample_minutes(r["time"], r["glucose"])
    assert len(m) == 6
    np.testing.assert_allclose(m["glucose"], [100, 102, 104, 106, 108, 110])


def test_resample_leaves_long_gaps_missing():
    t = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10"])
    m = resample_minutes(t, pd.Series([100.0, 120.0]), max_gap_minutes=7.5)
    assert m["glucose"].iloc[0] == 100 and m["glucose"].iloc[-1] == 120
    assert m["glucose"].iloc[1:-1].isna().all()
    m2 = resample_minutes(t, pd.Series([100.0, 120.0]), max_gap_minutes=15)
    assert m2["glucose"].notna().all()


def test_night_flags():
    t = pd.Series(pd.to_datetime(["2020-01-01 22:59", "2020-01-01 23:00", "2020-01-02 06:29", "2020-01-02 06:30"]))
    assert list(is_night(t, DaySettings())) == [False, True, True, False]


def test_complete_days(readings):
    # 576 readings from 23:00 end at 22:55 two days later: day 1 lacks its closing minute
    r = readings(np.full(2 * 288, 100.0))
    days = split_days(resample_minutes(r["time"], r["glucose"]))
    valid = days.loc[days["valid_day"], "day"].unique()
    assert list(valid) == [0]
    r2 = readings(np.full(2 * 288 + 1, 100.0))  # one more reading closes day 1
    days2 = split_days(resample_minutes(r2["time"], r2["glucose"]))
    assert list(days2.loc[days2["valid_day"], "day"].unique()) == [0, 1]


def test_missing_minute_invalidates_day(readings):
    r = readings(np.full(289 + 1, 100.0))
    r = r.drop(index=100)  # 10-minute gap > 7.5
    days = split_days(resample_minutes(r["time"], r["glucose"]))
    assert not days["valid_day"].any()


def test_outlier_needs_jump_on_both_sides():
    rng = np.random.default_rng(0)
    g = 100 + rng.normal(0, 1, 500).cumsum() * 0.1
    g[250] += 40  # isolated spike
    g[400:] += 40  # a step, not an outlier
    flags = flag_outliers(g)
    assert flags[250] and flags.sum() == 1
