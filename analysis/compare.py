from oil_production_forecast.training import config, dataset, scores, validate


def main():
    cfg = config()
    settings = cfg.experiments.comparison
    cfg.model.depth = settings.depth
    cfg.model.iterations = settings.iterations
    cfg.model.learning_rate = settings.learning_rate
    frame = dataset(cfg)
    for variant in settings.variants:
        valid, _ = validate(frame, cfg, variant)
        print(variant, scores(valid), flush=True)


if __name__ == "__main__":
    main()
