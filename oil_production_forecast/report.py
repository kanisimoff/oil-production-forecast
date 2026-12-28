from pathlib import Path

import pandas as pd

from .training import scores


def summarize(frame, split):
    folder = Path("outputs") / split
    folder.mkdir(parents=True, exist_ok=True)
    print(
        split,
        len(frame),
        {key: round(value, 3) for key, value in scores(frame).items()},
    )
    for keys in [["forecast_month"], ["field"], ["field", "well"]]:
        groups = frame.groupby(keys)
        table = (
            groups[["baseline", "model", "actual"]]
            .apply(lambda group: scores(group))
            .apply(pd.Series)
        )
        table["count"] = groups.size()
        table.to_csv(folder / ("_".join(keys) + ".csv"))
        if keys == ["forecast_month"]:
            print(table.to_string())
    errors = frame.assign(error=frame.model - frame.actual)
    print(
        errors.loc[
            errors.error.abs().nlargest(5).index,
            ["field", "well", "forecast_month", "actual", "baseline", "model", "error"],
        ].to_string()
    )
