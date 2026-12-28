import pandas as pd
import pytest

from oil_production_forecast import training
from oil_production_forecast.data import COLUMNS
from oil_production_forecast.features import columns, features
from oil_production_forecast.inference import parse


@pytest.fixture
def reports():
    return pd.DataFrame(
        [
            [month, field, well, "B", "Sea", str(oil), "", "", ""]
            for month, field, well, oil in [
                ("2019-10", "A", "1", 600),
                ("2019-12", "A", "1", 90),
                ("2020-01", "A", "2", 700),
                ("2020-01", "B", "1", 800),
                ("2020-02", "A", "1", 30),
                ("2020-03", "A", "1", 0),
            ]
        ],
        columns=COLUMNS,
    )


def test_training_matches_inference_with_missing_january(monkeypatch, reports):
    monkeypatch.setattr(training, "restore", lambda *_: None)
    monkeypatch.setattr(training, "read_database", lambda *_: reports)
    cfg = training.config()
    trained = training.dataset(cfg)
    assert len(trained) == 1
    row = trained.iloc[0]
    assert row.actual == 0
    assert pd.isna(row.change)
    assert row.mean_3 == 60
    assert row.mean_6 == 240
    cutoff = pd.Timestamp("2020-02")
    past, _ = parse(reports, cutoff, 12)
    served = features(past, [3, 6])
    names = columns([3, 6], "history")
    pd.testing.assert_frame_equal(
        trained[names].reset_index(drop=True),
        served.loc[served.month == cutoff, names].reset_index(drop=True),
    )


def test_future_volume_only_changes_target(reports):
    def february():
        history, _ = parse(reports, pd.Timestamp("2020-03"), 12)
        frame = features(history, [3, 6])
        return frame[frame.month.eq("2020-02")].iloc[0]

    before = february()
    reports.loc[reports.month.eq("2020-03"), "oil_m3"] = "999"
    after = february()
    assert after.actual == 999
    pd.testing.assert_series_equal(before.drop("actual"), after.drop("actual"))
