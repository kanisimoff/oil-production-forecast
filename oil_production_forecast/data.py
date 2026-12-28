import sqlite3

import numpy as np
import pandas as pd

KEY = ["field", "well", "month"]
VOLUMES = ["oil_m3", "water_m3", "associated_gas_mm3", "non_associated_gas_mm3"]
COLUMNS = ["month", "field", "well", "basin", "environment", *VOLUMES]


def read_database(path, start):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return pd.read_sql_query(
            """
        SELECT printf('%04d-%02d',Year,Month) as month, Field as field,
        Well as well, Basin as basin, Environment as environment, Installation,
        [Oil (m³)] as oil_m3, [Water (m³)] as water_m3,
        [Associated petroleum gas (Mm³)] as associated_gas_mm3,
        [Non-associated petroleum gas (Mm³)] as non_associated_gas_mm3
        FROM production WHERE Year >= ?
        """,
            connection,
            params=(int(start[:4]),),
        )


def normalize(raw):
    frame = raw.copy()
    frame["month"] = pd.to_datetime(frame.month, format="%Y-%m", errors="coerce")
    for name in VOLUMES:
        values = pd.to_numeric(frame[name], errors="coerce").astype(float)
        frame[name] = values.where(np.isfinite(values) & (values >= 0))
    return frame.dropna(subset=KEY + ["oil_m3"])


def clean(raw):
    frame = normalize(raw)
    return frame.loc[~frame.duplicated(KEY, keep=False), COLUMNS].sort_values(KEY)
