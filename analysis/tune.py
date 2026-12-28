from itertools import product

from oil_production_forecast.training import config, dataset, scores, validate


def main():
    cfg = config()
    frame = dataset(cfg)
    for depth, rate, iterations in product([4, 5, 7], [0.05, 0.1], [100, 250]):
        cfg.model.depth = depth
        cfg.model.learning_rate = rate
        cfg.model.iterations = iterations
        valid, _ = validate(frame, cfg, "history")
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
