import pandas as pd

from .data import KEY, VOLUMES
from .targets import targets

CATEGORIES = ["field", "basin", "environment"]


def features(history, windows):
    frame = targets(history)
    result = frame.copy()
    result["days"] = frame.month.dt.days_in_month
    result["next_days"] = frame.forecast_month.dt.days_in_month
    history = frame.set_index(KEY).oil_m3
    lags = [frame.oil_m3]
    for offset in range(1, max(windows + [2])):
        keys = frame[KEY].copy()
        keys["month"] -= pd.offsets.MonthBegin(offset)
        lag = history.reindex(pd.MultiIndex.from_frame(keys))
        lags.append(pd.Series(lag.to_numpy(), index=frame.index))
    result["change"] = frame.oil_m3 - lags[1]
    for window in windows:
        result[f"mean_{window}"] = pd.concat(lags[:window], axis=1).mean(axis=1)
    for name in CATEGORIES:
        result[name] = result[name].fillna("unknown")
    return result


def columns(windows, variant):
    names = [
        "oil_m3",
        "change",
        "days",
        "next_days",
        *[f"mean_{window}" for window in windows],
    ]
    if variant in ("location", "full"):
        names.extend(CATEGORIES)
    if variant == "full":
        names.extend(VOLUMES[1:])
    return names


def baseline(frame):
    return frame.oil_m3 / frame.days * frame.next_days
