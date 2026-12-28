import pandas as pd

from oil_production_forecast.data import KEY, clean, normalize, read_database
from oil_production_forecast.storage import DATABASE
from oil_production_forecast.targets import targets
from oil_production_forecast.training import config


def main():
    cfg = config()
    settings = cfg.processing
    coverage = cfg.experiments.coverage
    raw = read_database(DATABASE, settings.start)
    raw = raw[raw.month >= settings.start].copy()
    for frame in (raw, normalize(raw)):
        groups = frame.groupby(KEY)
        print(
            groups.Installation.nunique(dropna=False)[groups.size() > 1].value_counts()
        )
    pairs = targets(clean(raw))
    valid = pairs[
        (pairs.forecast_month >= settings.validation)
        & (pairs.forecast_month < settings.test)
    ].copy()
    valid["matched"] = valid.actual.notna()
    raw["month"] = pd.to_datetime(raw.month)
    reports = pd.MultiIndex.from_frame(raw[KEY])
    keys = pd.MultiIndex.from_frame(valid[["field", "well", "forecast_month"]])
    print(pd.crosstab(keys.isin(reports), valid.matched))
    print(
        valid.groupby(
            pd.cut(valid.oil_m3, list(coverage.bins)), observed=True
        ).matched.agg(["size", "mean"])
    )
    print(
        valid.groupby("field")
        .matched.agg(["size", "mean"])
        .nlargest(coverage.top_fields, "size")
    )


if __name__ == "__main__":
    main()
