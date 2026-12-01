"""GLU summary variables (Millard et al. 2020, IJE 49:744), ported to Python.

For every *complete* day, and for its night-time and daytime parts, we compute:

=========================  ===========================================================
AUC per minute             average glucose over time (trapezoid rule / minutes)
time in hypo/normo/hyper   share of time below / between / above two thresholds
MAD                        median absolute deviation: spread that ignores order in time
sGVP                       "standardised glycaemic variability percentage": how wiggly
                           the trace is, independent of its overall spread
fasting proxy              lowest 30-minute average during the night
=========================  ===========================================================

Each person's result is the mean over their complete days, as in GLU.

Units: the Hall et al. data are mg/dL. GLU's thresholds are defined in mmol/L
and multiplied by 18 for mg/dL data, which we copy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .io import MGDL_PER_MMOL
from .resample import DaySettings, day_segment, flag_outliers, resample_minutes, split_days


@dataclass(frozen=True)
class Thresholds:
    """Glucose cut-offs in mg/dL. hypo: value < low. hyper: value >= high."""

    low: float
    high: float
    name: str = "custom"


# GLU's presets (validateOptions.R). "general" is the default for a population
# not selected for diabetes or pregnancy, which matches the Hall et al. cohort.
PRESETS = {
    "general": Thresholds(3.3 * MGDL_PER_MMOL, 10.0 * MGDL_PER_MMOL, "general"),
    "diabetes": Thresholds(3.9 * MGDL_PER_MMOL, 10.0 * MGDL_PER_MMOL, "diabetes"),
    "pregnancy": Thresholds(3.5 * MGDL_PER_MMOL, 7.8 * MGDL_PER_MMOL, "pregnancy"),
}


# ---------------------------------------------------------------- single-trace metrics


def _one_minute_pairs(seg: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Start and end values of every consecutive pair of rows exactly 1 minute apart."""
    t = seg["time"].to_numpy(dtype="datetime64[ns]")
    g = seg["glucose"].to_numpy(dtype=float)
    if len(g) < 2:
        return np.array([]), np.array([])
    ok = (t[1:] - t[:-1]) == np.timedelta64(1, "m")
    ok &= ~np.isnan(g[1:]) & ~np.isnan(g[:-1])
    return g[:-1][ok], g[1:][ok]


def auc_per_minute(seg: pd.DataFrame) -> float:
    """Area under the curve divided by duration, i.e. time-weighted mean glucose."""
    a, b = _one_minute_pairs(seg)
    if len(a) == 0:
        return np.nan
    return float(np.sum((a + b) / 2) / len(a))


def time_in_ranges(seg: pd.DataFrame, th: Thresholds) -> tuple[float, float, float]:
    """Proportion of time in hypo-, normo- and hyper-glycaemia.

    Between two readings glucose is assumed to move in a straight line, so when a
    one-minute segment crosses a threshold its time is split at the crossing
    point. This is GLU's ``timePropPart``. Counting whole readings instead would
    give nearly the same answer at 1-minute resolution, but this is exact.
    """
    t = seg["time"].to_numpy(dtype="datetime64[ns]")
    g = seg["glucose"].to_numpy(dtype=float)
    if len(g) < 2:
        return (np.nan, np.nan, np.nan)
    dt = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
    lo, hi = np.minimum(g[:-1], g[1:]), np.maximum(g[:-1], g[1:])
    keep = ~np.isnan(lo) & ~np.isnan(hi)
    lo, hi, dt = lo[keep], hi[keep], dt[keep]
    span = hi - lo
    flat = span == 0
    span = np.where(flat, 1.0, span)

    # length of [lo, hi] lying in each band, as a fraction of the whole span
    in_low = np.clip(np.minimum(hi, th.low) - lo, 0, None) / span
    in_high = np.clip(hi - np.maximum(lo, th.high), 0, None) / span
    in_norm = np.clip(np.minimum(hi, th.high) - np.maximum(lo, th.low), 0, None) / span
    # a flat segment sits entirely in the band containing its value
    in_low = np.where(flat, (lo < th.low).astype(float), in_low)
    in_high = np.where(flat, (lo >= th.high).astype(float), in_high)
    in_norm = np.where(flat, ((lo >= th.low) & (lo < th.high)).astype(float), in_norm)

    parts = np.array([np.sum(in_low * dt), np.sum(in_norm * dt), np.sum(in_high * dt)])
    total = parts.sum()
    return tuple(parts / total) if total > 0 else (np.nan, np.nan, np.nan)


def mad(values: np.ndarray) -> float:
    """Median absolute deviation (no 1.4826 scaling, as GLU: ``mad(constant=1)``)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan
    return float(np.median(np.abs(v - np.median(v))))


def sgvp(seg: pd.DataFrame) -> float:
    """Standardised glycaemic variability percentage.

    Picture the trace drawn on paper with 1 minute on the x-axis equal to 1 unit of
    *standardised* glucose on the y-axis. Measure the length of the line, divide
    by its width, subtract 1 and multiply by 100. A flat trace scores 0; a trace
    whose line is twice its width scores 100.

    Standardising first ((glucose - median) / MAD, per segment) removes overall
    spread, so sGVP captures how often glucose changes direction rather than how
    far it travels. That keeps it distinct from MAD.
    """
    g = seg["glucose"].to_numpy(dtype=float)
    m = mad(g)
    if not np.isfinite(m) or m == 0:
        return np.nan
    z = seg.assign(glucose=(g - np.nanmedian(g)) / m)
    a, b = _one_minute_pairs(z)
    if len(a) == 0:
        return np.nan
    length = np.sum(np.sqrt((b - a) ** 2 + 1.0))
    return float((length / len(a) - 1) * 100)


def fasting_proxy(night: pd.DataFrame) -> float:
    """Lowest mean of 30 consecutive minutes during the night (GLU's fasting proxy)."""
    g = night["glucose"].dropna().to_numpy(dtype=float)
    if len(g) < 30:
        return np.nan
    rolling = np.convolve(g, np.ones(30) / 30, mode="valid")
    return float(rolling.min())


# ---------------------------------------------------------------- per person


def day_metrics(day: pd.DataFrame, next_start_value: float, th: Thresholds, settings: DaySettings) -> dict:
    """All GLU variables for one complete day: whole day, night (_nt) and daytime (_dt)."""
    out: dict = {"day_start": day["time"].iloc[0]}
    for part, suffix in (("all", ""), ("night", "_nt"), ("day", "_dt")):
        plain = day_segment(day, next_start_value, part, interp=False, settings=settings)
        interp = day_segment(day, next_start_value, part, interp=True, settings=settings)
        lo, no, hi = time_in_ranges(plain, th)
        out[f"auc_per_min{suffix}"] = auc_per_minute(interp)
        out[f"prop_hypo{suffix}"] = lo
        out[f"prop_normo{suffix}"] = no
        out[f"prop_hyper{suffix}"] = hi
        out[f"mad{suffix}"] = mad(plain["glucose"].to_numpy())
        out[f"sgvp{suffix}"] = sgvp(interp)
    out["fasting_proxy"] = fasting_proxy(day_segment(day, next_start_value, "night", settings=settings))
    out["n_outliers"] = int(flag_outliers(day["glucose"].to_numpy()).sum())
    return out


def subject_days(readings: pd.DataFrame, settings: DaySettings = DaySettings()) -> pd.DataFrame:
    """Resample one person's readings to minutes and split them into day periods."""
    minutes = resample_minutes(readings["time"], readings["glucose"], settings.gap_limit)
    return split_days(minutes, settings)


def glu_summary(
    data: pd.DataFrame,
    thresholds: Thresholds | str = "general",
    settings: DaySettings = DaySettings(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run GLU on a tidy table of many people.

    Returns ``(per_day, per_subject)``. ``per_day`` has one row per complete day;
    ``per_subject`` averages those days (GLU's "meanXPerDay" columns) and adds
    how many days were complete.
    """
    th = PRESETS[thresholds] if isinstance(thresholds, str) else thresholds
    day_rows = []
    totals = []
    for sid, readings in data.groupby("subject_id", sort=True):
        minutes = subject_days(readings, settings)
        n_days = minutes["day"].nunique()
        valid = sorted(minutes.loc[minutes["valid_day"], "day"].unique())
        by_day = {d: g for d, g in minutes.groupby("day")}
        for d in valid:
            nxt = by_day[d + 1]["glucose"].iloc[0]
            row = day_metrics(by_day[d], nxt, th, settings)
            row["subject_id"] = sid
            day_rows.append(row)
        totals.append({"subject_id": sid, "n_day_periods": n_days, "n_complete_days": len(valid)})

    per_day = pd.DataFrame(day_rows)
    counts = pd.DataFrame(totals).set_index("subject_id")
    if per_day.empty:
        return per_day, counts.reset_index()
    cols = [c for c in per_day.columns if c not in ("subject_id", "day_start")]
    per_day = per_day[["subject_id", "day_start", *cols]]
    means = per_day.groupby("subject_id")[cols].mean()
    means["n_outliers"] = per_day.groupby("subject_id")["n_outliers"].sum()
    per_subject = counts.join(means).reset_index()
    per_subject.insert(1, "thresholds", th.name)
    return per_day, per_subject
