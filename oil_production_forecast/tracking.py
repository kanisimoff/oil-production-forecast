import subprocess
import time

import mlflow
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

from .storage import MODEL, dvc
from .training import scores

BATCH_SIZE = 1000


def log_curves(run_id, curves):
    client = MlflowClient()
    timestamp = time.time_ns() // 1_000_000
    for month, splits in curves.items():
        for split, series in splits.items():
            for name, values in series.items():
                points = [
                    Metric(f"{month}/{split}/{name}", value, timestamp, step)
                    for step, value in enumerate(values, start=1)
                ]
                for start in range(0, len(points), BATCH_SIZE):
                    client.log_batch(run_id, metrics=points[start : start + BATCH_SIZE])


def record(cfg, valid, curves, model=None, *, stage="train", variant=None):
    mlflow.set_tracking_uri(cfg.tracking.uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    settings = OmegaConf.to_container(cfg, resolve=True)
    if variant is not None:
        settings["processing"]["variant"] = variant
    tags = {"mlflow.source.git.commit": commit, "stage": stage}
    with mlflow.start_run(
        run_name=f"{stage}-{settings['processing']['variant']}", tags=tags
    ) as run:
        for section, params in settings.items():
            mlflow.log_params(
                {f"{section}.{key}": value for key, value in params.items()}
            )
        mlflow.log_metrics(scores(valid))
        for month, group in valid.groupby("forecast_month"):
            mlflow.log_metrics(
                {
                    f"{month:%Y-%m}/forecast/{name}": value
                    for name, value in scores(group).items()
                }
            )
        log_curves(run.info.run_id, curves)
        if model is None:
            return
        MODEL.parent.mkdir(exist_ok=True)
        model.save_model(str(MODEL))
        dvc("add", str(MODEL))
        dvc("push", str(MODEL), "-r", "models")
        mlflow.log_artifacts("plots", artifact_path="plots")
        mlflow.log_artifact(f"{MODEL}.dvc")
