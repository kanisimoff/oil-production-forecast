import fire

from .features import columns
from .inference import infer as forecast
from .model import fit
from .plots import draw
from .report import summarize
from .tracking import record
from .training import config, dataset, validate


def train(*overrides):
    cfg = config(*overrides)
    frame = dataset(cfg)
    valid, curves = validate(frame, cfg, cfg.processing.variant)
    summarize(valid, "validation")
    draw(valid, curves[max(curves)])
    names = columns(cfg.processing.windows, cfg.processing.variant)
    final = fit(frame[frame.forecast_month <= cfg.processing.end], names, cfg.model)
    record(cfg, valid, curves, final)


def infer(source, month, output="forecast.csv", errors="rejected.csv"):
    forecast(config(), source, month, output, errors)


def main():
    fire.Fire({"train": train, "infer": infer})


if __name__ == "__main__":
    main()
