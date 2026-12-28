"""Run with Python, pandas and matplotlib. Pass the extracted Kaggle SQLite path."""

import sqlite3
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from oil_production_forecast.training import config


def main(database):
    cfg = config()
    settings = cfg.processing
    validation = pd.Timestamp(settings.validation)
    test = pd.Timestamp(settings.test)
    with sqlite3.connect(
        database.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        data = pd.read_sql_query(
            "SELECT Year, Month, Field, Well, [Oil (m³)] AS oil FROM production",
            connection,
        )
    data["date"] = pd.to_datetime({"year": data.Year, "month": data.Month, "day": 1})
    print(len(data), data.date.min(), data.date.max(), data.oil.isna().sum())
    print(data.groupby("Year").Well.nunique().tail(3))
    print(
        data.oil.map(type).value_counts(),
        data.loc[data.oil.map(lambda value: isinstance(value, str)), "oil"].head(),
    )
    data["oil"] = pd.to_numeric(data.oil, errors="coerce")
    history = data[data.date >= settings.start].dropna().copy()
    keys = ["Field", "Well", "date"]
    history = history[~history.duplicated(keys, keep=False) & (history.oil >= 0)]
    print(len(history), history.oil.describe(), history.oil.eq(0).sum())
    previous = history.rename(columns={"oil": "forecast"})
    previous["date"] += pd.offsets.MonthBegin()
    pairs = history.merge(previous[keys + ["forecast"]], on=keys, validate="1:1")
    valid = pairs[pairs.date.between(validation, test, inclusive="left")].copy()
    valid["error"] = (valid.oil - valid.forecast).abs()
    print(len(valid), valid.error.mean(), (valid.error**2).mean() ** 0.5)
    eligible = (
        (history.date + pd.offsets.MonthBegin())
        .between(validation, test, inclusive="left")
        .sum()
    )
    print("Eligible", eligible, "coverage", len(valid) / eligible)
    adjusted = (
        valid.forecast
        * valid.date.dt.days_in_month
        / (valid.date - pd.offsets.MonthBegin()).dt.days_in_month
    )
    for prediction in (valid.forecast, adjusted):
        residual = prediction - valid.oil
        print(residual.abs().mean(), (residual**2).mean() ** 0.5, residual.mean())
    valid["adjusted_error"] = (adjusted - valid.oil).abs()
    print(valid.groupby("date")[["error", "adjusted_error"]].mean())
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    counts = (
        data[data.date >= cfg.experiments.eda.plot_start].groupby("date").oil.count()
    )
    axes[0].plot(counts.index, counts, color="#11796b", linewidth=2)
    axes[0].set(title="Записи с указанной добычей", ylabel="Строк за месяц")
    axes[0].tick_params(axis="x", rotation=35)
    monthly = valid.groupby("date")[["error", "adjusted_error"]].mean()
    monthly.index = monthly.index.strftime("%m.%Y")
    monthly.columns = ["Прошлый объём", "С поправкой на дни"]
    monthly.plot.bar(ax=axes[1], rot=0, color=["#315883", "#11796b"])
    axes[1].set(title="Два базовых прогноза", xlabel="", ylabel="MAE, м³ на скважину")
    axes[1].set_ylim(0, monthly.max().max() * 1.35)
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.savefig(Path(__file__).with_name("production.png"), dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
