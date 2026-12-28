import json

import numpy as np
from catboost import CatBoostRegressor
from omegaconf import OmegaConf

from .features import CATEGORIES, baseline, columns


def fit(train, names, settings, valid=None):
    model = CatBoostRegressor(**OmegaConf.to_container(settings))
    evaluation = (
        None if valid is None else (valid[names], valid.actual - baseline(valid))
    )
    model.fit(
        train[names],
        train.actual - baseline(train),
        cat_features=[name for name in CATEGORIES if name in names],
        eval_set=evaluation,
    )
    return model


def fit_final(frame, cfg):
    windows = list(cfg.processing.windows)
    variant = cfg.processing.variant
    history = cfg.prediction.history
    if history < max([2, *windows]):
        raise ValueError("prediction.history must cover all feature windows")
    train = frame[frame.forecast_month <= cfg.processing.end]
    model = fit(train, columns(windows, variant), cfg.model)
    model.get_metadata()["feature_config"] = json.dumps(
        {"windows": windows, "variant": variant, "history": history}
    )
    return model


def feature_settings(model, default_history):
    saved = model.get_metadata().get("feature_config")
    if saved is None:
        # Older CBM files encode their rolling windows in the feature names.
        windows = [
            int(name.removeprefix("mean_"))
            for name in model.feature_names_
            if name.startswith("mean_")
        ]
        return windows, max([default_history, 2, *windows])
    settings = json.loads(saved)
    windows = settings["windows"]
    if columns(windows, settings["variant"]) != model.feature_names_:
        raise ValueError("Saved feature configuration differs from model inputs")
    return windows, settings["history"]


def predict(model, frame, settings):
    return np.maximum(
        settings.floor,
        baseline(frame)
        + model.predict(
            frame[model.feature_names_], thread_count=settings.thread_count
        ),
    )
