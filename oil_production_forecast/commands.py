import fire

from .inference import infer as forecast
from .report import summarize
from .training import config, dataset, validate


def train(*overrides):
    cfg = config(*overrides)
    frame = dataset(cfg)
    valid, curves = validate(frame, cfg, cfg.processing.variant)
    summarize(valid, "validation")


def infer(source, month, output="forecast.csv", errors="rejected.csv"):
    forecast(config(), source, month, output, errors)


def main():
    fire.Fire({"train": train, "infer": infer})


if __name__ == "__main__":
    main()
