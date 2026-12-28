from itertools import product

from oil_production_forecast.tracking import record
from oil_production_forecast.training import config, dataset, scores, validate


def main():
    cfg = config()
    frame = dataset(cfg)
    grid = cfg.experiments.grid
    for depth, rate, iterations in product(grid.depths, grid.rates, grid.iterations):
        cfg.model.depth = depth
        cfg.model.learning_rate = rate
        cfg.model.iterations = iterations
        valid, curves = validate(frame, cfg, cfg.processing.variant)
        record(cfg, valid, curves, stage="tune")
        metrics = scores(valid)
        print(
            depth,
            rate,
            iterations,
            metrics["model_mae"],
            metrics["model_rmse"],
            flush=True,
        )


if __name__ == "__main__":
    main()
