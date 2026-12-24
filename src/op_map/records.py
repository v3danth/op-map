"""Shared handling for located record sets: trimming a download and counting records per hexagon."""

import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from .cities import City
from .grid import cells_of
from .partial import download

# A position shared by more cases than this is a stand-in, usually the police
# station's own address, and says nothing about where the case happened.
MAX_RECORDS_AT_ONE_POINT = 20
POSITION_DIGITS = 5
# A record set covers a city only if it has this many records there. A state's
# file always has a few stray positions in other states; they are not coverage.
MIN_RECORDS_FOR_A_CITY = 1000


def fetch_columns(url: str, member: str, columns: dict[str, str]) -> pd.DataFrame:
    """Download a zipped table and keep only the named columns, renamed.

    Published record sets carry personal details (officer names, vehicle
    numbers) that the analysis has no use for; they are never written to disk.
    """
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "records.zip"
        download(url, archive)
        with zipfile.ZipFile(archive) as bundle, bundle.open(member) as handle:
            rows = pd.read_csv(handle, usecols=list(columns), low_memory=False).rename(columns=columns)
    located = rows.dropna(subset=["lat", "lng"])
    return located[(located["lat"] != 0) & (located["lng"] != 0)]


def inside(rows: pd.DataFrame, city: City) -> pd.DataFrame:
    """The records in the city box; none when there are too few to mean the city is covered."""
    found = rows[rows["lat"].between(city.south, city.north) & rows["lng"].between(city.west, city.east)]
    return found if len(found) >= MIN_RECORDS_FOR_A_CITY else found.iloc[:0]


def without_stand_ins(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop records piled on one exact position."""
    position = (
        rows["lat"].round(POSITION_DIGITS).astype(str) + "," + rows["lng"].round(POSITION_DIGITS).astype(str)
    )
    return rows[position.map(position.value_counts()) <= MAX_RECORDS_AT_ONE_POINT]


def count_per_cell(rows: pd.DataFrame) -> pd.Series:
    """How many records fall in each hexagon."""
    return pd.Series(cells_of(rows["lat"], rows["lng"]), dtype=object).value_counts().astype(float)
