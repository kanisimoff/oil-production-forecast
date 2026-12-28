import subprocess

import mlflow
from omegaconf import OmegaConf

from .storage import MODEL, dvc
from .training import scores


def record(cfg, valid, curves, model):
    mlflow.set_tracking_uri(cfg.tracking.uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with mlflow.start_run(tags={"mlflow.source.git.commit": commit}):
        for section, params in OmegaConf.to_container(cfg, resolve=True).items():
            mlflow.log_params(
                {f"{section}.{key}": value for key, value in params.items()}
            )
        mlflow.log_metrics(scores(valid))
        for split, series in curves.items():
            for metric, values in series.items():
                mlflow.log_metrics({f"{split}_{metric}": values[-1]})
        MODEL.parent.mkdir(exist_ok=True)
        model.save_model(str(MODEL))
        dvc("add", str(MODEL))
        dvc("push", str(MODEL), "-r", "models")
        mlflow.log_artifacts("plots", artifact_path="plots")
        mlflow.log_artifact(f"{MODEL}.dvc")
