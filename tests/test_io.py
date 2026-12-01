import pandas as pd

from glucoscope.io import DEXCOM_LOW_MGDL, tidy


def test_tidy_handles_low_text_duplicates_and_order():
    raw = pd.DataFrame(
        {
            "t": ["1/1/2020 0:10", "1/1/2020 0:05", "1/1/2020 0:05", "1/1/2020 0:15"],
            "g": ["100", "Low", "90", "High"],
            "id": ["a", "a", "a", "a"],
        }
    )
    out = tidy(raw, "t", "g", "id", "%m/%d/%Y %H:%M")
    assert list(out["glucose"]) == [DEXCOM_LOW_MGDL, 100.0, 400.0]  # sorted, first duplicate kept
    assert list(out["censored"]) == ["low", "", "high"]


def test_tidy_converts_mmol():
    raw = pd.DataFrame({"t": ["2020-01-01 00:00"], "g": ["5.5"]})
    out = tidy(raw, "t", "g", units="mmol/L")
    assert out["glucose"].iloc[0] == 5.5 * 18
