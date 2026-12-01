"""Quality control, following GLU (Millard et al. 2020): resample, split into days, flag outliers.

This is a port of the R functions in https://github.com/MRCIEU/GLU (MIT licence):
``getDays.R`` (resampling and day splitting), ``markLargeDeviations.R`` (outliers)
and ``getDayGlucoseValues.R`` (night/day subsets). Where the R code loops row by
row, this version uses vectorised numpy, but the rules are the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time as dtime

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DaySettings:
    """When nights and day periods start. Defaults are GLU's."""

    night_start: str = "23:00"  # night is [night_start, day_start)
    day_start: str = "06:30"
    day_period_start: str | None = None  # a "day" runs from here for 24 h; GLU default = night_start
    epoch_minutes: float = 5.0  # the device's sampling interval
    # Longest gap between two readings that we bridge with a straight line.
    # None = GLU's rule, 1.5 sampling intervals (7.5 min). See resample_minutes.
    max_gap_minutes: float | None = None

    @property
    def gap_limit(self) -> float:
        return self.max_gap_minutes if self.max_gap_minutes is not None else 1.5 * self.epoch_minutes

    @property
    def period_start(self) -> str:
        return self.day_period_start or self.night_start


def resample_minutes(times: pd.Series, glucose: pd.Series, max_gap_minutes: float = 7.5) -> pd.DataFrame:
    """Linearly interpolate one person's readings onto a 1-minute grid.

    GLU rule: a minute between two adjacent readings gets the straight-line value
    between them, unless the two readings are more than ``max_gap_minutes`` apart.
    Then the minute is missing (NaN), because a straight line across a real gap
    would be made-up data. GLU uses 1.5 sampling intervals (7.5 min for a
    5-minute device), so a single dropped reading already breaks the day.

    Why 1-minute steps: every later formula (AUC, time in range, sGVP) can then
    treat each row as one minute, whatever device the data came from.
    """
    t = pd.to_datetime(times).to_numpy(dtype="datetime64[ns]")
    g = np.asarray(glucose, dtype=float)
    if len(t) == 0:
        return pd.DataFrame({"time": pd.Series(dtype="datetime64[ns]"), "glucose": pd.Series(dtype=float)})

    one_min = np.timedelta64(1, "m")
    start = t[0].astype("datetime64[m]")
    if start < t[0]:
        start = start + one_min
    end = t[-1].astype("datetime64[m]")
    grid = np.arange(start, end + one_min, one_min).astype("datetime64[ns]")

    # index of the reading at or before each grid minute
    left = np.searchsorted(t, grid, side="right") - 1
    right = np.minimum(left + 1, len(t) - 1)
    exact = t[left] == grid
    gap_min = (t[right] - t[left]) / one_min
    frac = np.where(gap_min > 0, ((grid - t[left]) / one_min) / np.where(gap_min > 0, gap_min, 1), 0.0)
    values = g[left] + (g[right] - g[left]) * frac
    too_long = gap_min > max_gap_minutes
    values = np.where(exact, g[left], np.where(too_long, np.nan, values))
    return pd.DataFrame({"time": grid, "glucose": values})


def _clock(s: str) -> dtime:
    h, m = s.split(":")
    return dtime(int(h), int(m))


def is_night(times: pd.Series, settings: DaySettings) -> np.ndarray:
    """True for minutes in the night period (default 23:00 to 06:30)."""
    t = pd.to_datetime(times)
    minute_of_day = t.dt.hour * 60 + t.dt.minute
    ns, ds = _clock(settings.night_start), _clock(settings.day_start)
    ns_m, ds_m = ns.hour * 60 + ns.minute, ds.hour * 60 + ds.minute
    if ns_m > ds_m:  # night wraps past midnight (the usual case)
        return ((minute_of_day >= ns_m) | (minute_of_day < ds_m)).to_numpy()
    return ((minute_of_day >= ns_m) & (minute_of_day < ds_m)).to_numpy()


def split_days(minutes: pd.DataFrame, settings: DaySettings = DaySettings()) -> pd.DataFrame:
    """Assign each minute to a 24-hour "day period" and mark complete days.

    A day period starts at ``settings.period_start`` (23:00 by default, so each
    day begins with its night). Following GLU's "complete days" approach, a day
    is *valid* only if all 1,441 minutes from its start to the next day's start
    (both ends included) have a value. Partial first and last days are invalid.

    Returns the minute table with extra columns: ``day`` (integer day index,
    numbered from the first period), ``day_start`` (timestamp), ``is_night`` and
    ``valid_day``.
    """
    df = minutes.copy()
    if df.empty:
        for c in ("day", "day_start", "is_night", "valid_day"):
            df[c] = pd.Series(dtype=object)
        return df
    ps = _clock(settings.period_start)
    first = df["time"].iloc[0]
    anchor = first.normalize() + pd.Timedelta(hours=ps.hour, minutes=ps.minute)
    if anchor > first:
        anchor -= pd.Timedelta(days=1)
    offset_min = ((df["time"] - anchor) / pd.Timedelta(minutes=1)).astype(int)
    df["day"] = offset_min // 1440
    df["day_start"] = anchor + pd.to_timedelta(df["day"] * 1440, unit="m")
    df["is_night"] = is_night(df["time"], settings)

    # A day is complete when its 1440 own minutes plus the next day's first minute exist.
    present = df.dropna(subset=["glucose"])
    counts = present.groupby("day").size()
    starts_present = set(present.loc[offset_min[present.index] % 1440 == 0, "day"])
    valid = {d for d, n in counts.items() if n == 1440 and (d + 1) in starts_present}
    df["valid_day"] = df["day"].isin(valid)
    return df


def day_segment(
    day: pd.DataFrame,
    next_start_value: float | None,
    part: str = "all",
    interp: bool = False,
    settings: DaySettings = DaySettings(),
) -> pd.DataFrame:
    """The minutes of one valid day that a metric should use, as GLU's getDayGlucoseValues.

    ``part`` is "all", "night" or "day". GLU has two flavours:
    - ``interp=False`` (time in range, MAD, fasting proxy): only the day's own minutes.
    - ``interp=True`` (AUC, sGVP): also include the first minute *after* each
      segment, so the line segment that crosses the boundary is counted once.
    """
    d = day[["time", "glucose", "is_night"]].reset_index(drop=True)
    if interp and next_start_value is not None:
        last = d.iloc[[-1]].copy()
        last["time"] = last["time"] + pd.Timedelta(minutes=1)
        last["glucose"] = next_start_value
        last["is_night"] = is_night(last["time"], settings)
        d = pd.concat([d, last], ignore_index=True)
    if part == "all":
        return d
    want_night = part == "night"
    mask = d["is_night"].to_numpy() == want_night
    if interp:
        prev = np.r_[False, mask[:-1]]
        mask = mask | prev  # one extra minute after the segment ends
    # Metrics only use pairs of rows exactly one minute apart, so a stray row
    # that is not adjacent to the segment adds nothing.
    return d[mask]


def flag_outliers(glucose: np.ndarray, k: float = 5.0) -> np.ndarray:
    """GLU outlier rule: a point that jumps more than k*SD away from BOTH neighbours.

    SD here is the standard deviation of minute-to-minute *differences*, not of the
    glucose values. The paper explains why: glucose values are often skewed but
    their differences are close to normal. Outliers are only flagged, never removed;
    GLU leaves that decision to the researcher.
    """
    g = np.asarray(glucose, dtype=float)
    if len(g) < 3:
        return np.zeros(len(g), dtype=bool)
    diff_after = np.r_[g[1:] - g[:-1], np.nan]
    diff_before = np.r_[np.nan, g[1:] - g[:-1]]
    allowable = k * np.nanstd(diff_after, ddof=1)
    with np.errstate(invalid="ignore"):
        return (np.abs(diff_before) > allowable) & (np.abs(diff_after) > allowable)
