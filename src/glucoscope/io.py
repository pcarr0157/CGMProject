"""Loading CGM data into one tidy table.

Every other module expects the same shape of data, a "long" table with one row
per sensor reading:

    subject_id : str             who the reading belongs to
    time       : datetime64      local clock time of the reading
    glucose    : float           sensor glucose in mg/dL
    censored   : str or ""       "low" / "high" when the sensor hit its limit

Keeping one tidy format means a new device only needs a new loader here; the
metrics and the clustering code never change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Dexcom G4 receivers report readings outside their range as text.
# The sensor range is 40-400 mg/dL, so we substitute the limit and keep a flag.
DEXCOM_LOW_MGDL = 40.0
DEXCOM_HIGH_MGDL = 400.0

MGDL_PER_MMOL = 18.0  # the factor GLU uses; the exact value is 18.016


def load_hall2018(path: str | Path) -> pd.DataFrame:
    """Load the CGM data published with Hall et al. 2018 (PLOS Biology, S1 Data).

    The file has four columns: DisplayTime, GlucoseValue, subjectId, InternalTime.

    Choice: we use ``DisplayTime`` as the timestamp. ``InternalTime`` is offset from
    it by a constant 7-9 hours for most people, which suggests it is UTC, while
    ``DisplayTime`` is the receiver's local clock. Splitting days into night and
    daytime needs local time, so DisplayTime is the right one. One subject
    (1636-69-001) has a receiver clock set two years in the past for its first
    session; that does not matter for anything here because we only use time of
    day and time differences.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    return tidy(
        raw,
        time_col="DisplayTime",
        glucose_col="GlucoseValue",
        subject_col="subjectId",
        time_format="%m/%d/%Y %H:%M",
    )


def tidy(
    raw: pd.DataFrame,
    time_col: str,
    glucose_col: str,
    subject_col: str | None = None,
    time_format: str | None = None,
    units: str = "mg/dL",
) -> pd.DataFrame:
    """Convert any CGM export into the tidy format described at the top of this file."""
    out = pd.DataFrame()
    out["subject_id"] = raw[subject_col].astype(str) if subject_col else "subject"
    out["time"] = pd.to_datetime(raw[time_col], format=time_format)

    text = raw[glucose_col].astype(str).str.strip().str.lower()
    out["censored"] = np.where(text == "low", "low", np.where(text == "high", "high", ""))
    glucose = pd.to_numeric(raw[glucose_col], errors="coerce").astype(float)
    glucose = glucose.where(text != "low", DEXCOM_LOW_MGDL)
    glucose = glucose.where(text != "high", DEXCOM_HIGH_MGDL)
    if units.lower().startswith("mmol"):
        glucose = glucose * MGDL_PER_MMOL
    out["glucose"] = glucose

    out = out.dropna(subset=["time", "glucose"])
    # Duplicate timestamps happen when a receiver re-syncs; keep the first.
    out = out.drop_duplicates(subset=["subject_id", "time"], keep="first")
    out = out.sort_values(["subject_id", "time"]).reset_index(drop=True)
    return out[["subject_id", "time", "glucose", "censored"]]
