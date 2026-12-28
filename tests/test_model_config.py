import pandas as pd
import pytest

from oil_production_forecast import inference
from oil_production_forecast.data import COLUMNS, clean
from oil_production_forecast.features import features
from oil_production_forecast.model import fit_final, predict
from oil_production_forecast.training import config


def test_inference_restores_training_windows(tmp_path, monkeypatch):
    cfg = config(
        "processing.windows=[2,4]", "prediction.history=4", "model.iterations=5"
    )
    raw = pd.DataFrame(
        [
            [f"2020-{month:02d}", "A", "001", "B", "Sea", oil, 1, 0, 0]
            for month, oil in enumerate([80, 15, 10, 50, 30, 120, 70], start=1)
        ],
        columns=COLUMNS,
    )
    frame = features(clean(raw), [2, 4])
    model = fit_final(frame.dropna(subset=["actual"]), cfg)
    expected = predict(model, frame.tail(1), cfg.prediction).iloc[0]
    path = tmp_path / "model.cbm"
    model.save_model(str(path))
    monkeypatch.setattr(inference, "restore", lambda *_: path)
    source = tmp_path / "history.csv"
    output = tmp_path / "forecast.csv"
    errors = tmp_path / "errors.csv"
    raw.to_csv(source, index=False)

    inference.infer(config(), source, "2020-07", output, errors)

    result = pd.read_csv(output)
    assert result.forecast_month.tolist() == ["2020-08"]
    assert result.predicted_oil_m3.iloc[0] == pytest.approx(expected)
    assert pd.read_csv(errors).reason.tolist() == ["outside history"] * 3
