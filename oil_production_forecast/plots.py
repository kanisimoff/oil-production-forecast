from pathlib import Path

import matplotlib.pyplot as plt


def draw(valid, curves):
    folder = Path("plots")
    folder.mkdir(exist_ok=True)
    for metric in ["MAE", "RMSE"]:
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for split, label in [("learn", "Обучение"), ("validation", "Валидация")]:
            values = curves[split][metric]
            axis.plot(range(1, len(values) + 1), values, label=label)
        axis.set(
            title=f"{metric} поправки • последний месяц валидации",
            xlabel="Итерация",
            ylabel="м³",
        )
        axis.legend()
        figure.savefig(folder / f"{metric.lower()}.png", dpi=140)
        plt.close(figure)
    errors = valid[["baseline", "model"]].sub(valid.actual, axis=0).abs()
    monthly = errors.groupby(valid.forecast_month.dt.strftime("%Y-%m")).mean()
    monthly.columns = ["Календарный прогноз", "CatBoost"]
    axis = monthly.plot.bar(rot=0, figsize=(8, 4), color=["#546889", "#168471"])
    axis.set(title="Ошибка прогноза по месяцам валидации", xlabel="", ylabel="MAE, м³")
    axis.figure.tight_layout()
    axis.figure.savefig(folder / "monthly.png", dpi=140)
    plt.close(axis.figure)
