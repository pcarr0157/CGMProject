import numpy as np
import pandas as pd
import pytest


def make_readings(values, start="2020-01-01 23:00", every_min=5, subject="s1"):
    """Tidy readings at a fixed interval."""
    t = pd.date_range(start, periods=len(values), freq=f"{every_min}min")
    return pd.DataFrame({"subject_id": subject, "time": t, "glucose": np.asarray(values, float), "censored": ""})


@pytest.fixture
def readings():
    return make_readings
