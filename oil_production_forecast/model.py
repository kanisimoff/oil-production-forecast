import numpy as np
from catboost import CatBoostRegressor
from omegaconf import OmegaConf

from .features import CATEGORIES, baseline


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


def predict(model, frame, settings):
    return np.maximum(
        settings.floor,
        baseline(frame)
        + model.predict(
            frame[model.feature_names_], thread_count=settings.thread_count
        ),
    )
