from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

from .data import clean, read_database
from .features import baseline, columns, features
from .model import fit, predict
from .storage import DATABASE, restore


def config(*overrides):
    with initialize_config_dir(
        config_dir=str(Path("configs").resolve()), version_base=None
    ):
        return compose(config_name="config", overrides=list(overrides))


def dataset(cfg):
    settings = cfg.processing
    raw = read_database(restore(DATABASE, "data"), settings.start)
    history = clean(raw)
    frame = features(history[history.month >= settings.start], list(settings.windows))
    return frame.dropna(subset=["actual"])


def scores(frame):
    result = {}
    for name in ("baseline", "model"):
        error = frame[name] - frame.actual
        result.update(
            {
                name + "_mae": error.abs().mean(),
                name + "_rmse": (error**2).mean() ** 0.5,
                name + "_bias": error.mean(),
            }
        )
    return result


def evaluate(frame, cfg, variant, start, end):
    names = columns(cfg.processing.windows, variant)
    parts = []
    curves = {}
    for month in pd.date_range(start, end, freq="MS"):
        train = frame[frame.forecast_month < month]
        valid = frame[frame.forecast_month == month].copy()
        model = fit(train, names, cfg.model, valid)
        valid["baseline"] = baseline(valid)
        valid["model"] = predict(model, valid, cfg.prediction)
        parts.append(valid)
        curves[month.strftime("%Y-%m")] = model.get_evals_result()
    return pd.concat(parts), curves


def validate(frame, cfg, variant):
    end = pd.Timestamp(cfg.processing.test) - pd.offsets.MonthBegin()
    return evaluate(frame, cfg, variant, cfg.processing.validation, end)
