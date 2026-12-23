"""Parking violations reported to Bengaluru Traffic Police, as a sign of pressure on the kerb.

The records run from November 2023 to April 2024 and are almost all wrong or
no-parking reports. Vehicle numbers in the source are not kept.
"""

from pathlib import Path

import pandas as pd

from . import records
from .cities import City

URL = "https://www.kaggle.com/api/v1/datasets/download/raj713335/bangalore-police-traffic-violation-dataset-2023"
MEMBER = "bangalore-police-traffic-violation-dataset-2023.csv"
KEPT_COLUMNS = {
    "latitude": "lat",
    "longitude": "lng",
    "created_datetime": "reported",
    "validation_status": "status",
}
# Reports the police threw out.
DISMISSED = frozenset({"rejected", "duplicate"})


def fetch(path: Path) -> None:
    """Download the reports and save the ones that stood, with position and date only."""
    rows = records.fetch_columns(URL, MEMBER, KEPT_COLUMNS)
    rows[~rows["status"].isin(DISMISSED)].drop(columns="status").to_parquet(path, index=False)


def cell_counts(path: Path, city: City) -> pd.DataFrame:
    """Per hexagon: parking violations reported there; empty for a city the reports do not cover."""
    rows = records.inside(pd.read_parquet(path), city)
    if rows.empty:
        return pd.DataFrame()
    return pd.DataFrame({"parking_fines": records.count_per_cell(rows)})
