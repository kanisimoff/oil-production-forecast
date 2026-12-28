from oil_production_forecast.training import config, dataset, scores, validate


def main():
    cfg = config("model.depth=5", "model.iterations=100")
    frame = dataset(cfg)
    for variant in ("history", "location", "full"):
        valid, _ = validate(frame, cfg, variant)
        print(variant, scores(valid), flush=True)


if __name__ == "__main__":
    main()
