from oil_production_forecast.report import summarize
from oil_production_forecast.training import config, dataset, evaluate


def main():
    cfg = config()
    settings = cfg.processing
    test, _ = evaluate(dataset(cfg), cfg, settings.variant, settings.test, settings.end)
    summarize(test, "test")


if __name__ == "__main__":
    main()
