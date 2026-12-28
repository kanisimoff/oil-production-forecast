import pandas as pd

from oil_production_forecast.targets import targets


def test_calendar():
    history = pd.DataFrame(
        {
            "field": "A",
            "well": ["1", "1", "1", "2"],
            "month": pd.to_datetime(
                ["2019-12-01", "2020-01-01", "2020-03-01", "2020-01-01"]
            ),
            "oil_m3": [10, 0, 5, 8],
        }
    )
    result = targets(history)
    assert result.actual.iloc[0] == 0
    assert result.actual.iloc[1:].isna().all()
