import pandas as pd

from oil_production_forecast.data import COLUMNS
from oil_production_forecast.inference import parse


def test_invalid_rows():
    raw = pd.DataFrame(
        [
            ["2020-12", "A", "001", "B", "Land", oil, "0", "0", "0"]
            for oil in ["0", "-1", "bad", "inf"]
        ],
        columns=COLUMNS,
    )
    good, rejected = parse(raw, pd.Timestamp("2020-12"), 12)
    assert good.well.tolist() == ["001"]
    assert len(rejected) == 3
    assert rejected.reason.eq("invalid month or oil").all()
