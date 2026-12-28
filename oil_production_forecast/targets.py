import pandas as pd

from .data import KEY


def targets(history):
    features = history.copy()
    features["forecast_month"] = history.month + pd.offsets.MonthBegin()
    facts = history[KEY + ["oil_m3"]].rename(
        columns={"month": "forecast_month", "oil_m3": "actual"}
    )
    return features.merge(
        facts, on=["field", "well", "forecast_month"], how="left", validate="1:1"
    )
