from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor

from .data import COLUMNS, KEY, VOLUMES, normalize
from .features import features
from .model import feature_settings, predict
from .storage import MODEL, restore


def parse(raw, month, history):
    if set(raw.columns) != set(COLUMNS):
        raise ValueError(f"Expected {COLUMNS}")
    frame = normalize(raw)
    reason = pd.Series("invalid month or oil", index=raw.index)
    reason.loc[frame.index] = ""
    reason.loc[~raw.month.str.fullmatch(r"\d{4}-\d{2}")] = "invalid month"
    reason.loc[
        frame.index[
            ~frame.month.between(month - pd.offsets.MonthBegin(history - 1), month)
        ]
    ] = "outside history"
    for name in VOLUMES[1:]:
        reason.loc[
            reason.eq("") & raw[name].ne("") & frame[name].reindex(raw.index).isna()
        ] = f"invalid {name}"
    for name in ("field", "well"):
        reason.loc[raw[name].str.strip().eq("")] = f"missing {name}"
    reason.loc[~raw.environment.isin(["", "Sea", "Land"])] = "invalid environment"
    reason.loc[frame.index[frame.duplicated(KEY, keep=False)]] = "duplicate key"
    rejected = raw.assign(line=raw.index + 2, reason=reason)
    return frame.loc[reason[reason.eq("")].index], rejected[reason.ne("")]


def infer(cfg, source, month, output="forecast.csv", errors="rejected.csv"):
    cutoff = pd.Timestamp(month)
    if cutoff.strftime("%Y-%m") != month:
        raise ValueError("Expected YYYY-MM")
    raw = pd.read_csv(Path(source), dtype=str, keep_default_na=False)
    model = CatBoostRegressor()
    model.load_model(str(restore(MODEL, "models")))
    windows, history_length = feature_settings(model, cfg.prediction.history)
    history, rejected = parse(raw, cutoff, history_length)
    rejected.to_csv(errors, index=False)
    frame = features(history, windows)
    latest = frame[frame.month == cutoff]
    result = latest[["field", "well", "forecast_month"]].copy()
    result["forecast_month"] = result.forecast_month.dt.strftime("%Y-%m")
    result["predicted_oil_m3"] = (
        predict(model, latest, cfg.prediction) if len(latest) else []
    )
    result.to_csv(output, index=False)
