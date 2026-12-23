"""A second opinion on population density: Kontur's modelled residents per 400 m hexagon.

Kontur spreads census and satellite-derived counts over H3 hexagons one size up
from the ones used here, so each hexagon simply reads its parent's density.
"""

import gzip
import shutil
import sqlite3
import tempfile
from pathlib import Path

import h3
import pandas as pd

from .partial import download

URL = (
    "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com"
    "/kontur_datasets/kontur_population_IN_20231101.gpkg.gz"
)
KONTUR_RESOLUTION = 8
ROWS = "select h3, population from population"


def extract(packed: Path, path: Path) -> None:
    """Pull the hexagon ids and counts out of the packed GeoPackage; the outlines are not needed."""
    with tempfile.TemporaryDirectory() as folder:
        unpacked = Path(folder) / "population.gpkg"
        with gzip.open(packed, "rb") as source, unpacked.open("wb") as target:
            shutil.copyfileobj(source, target)
        with sqlite3.connect(unpacked) as database:
            rows = pd.read_sql_query(ROWS, database)
    rows.to_parquet(path, index=False)


def fetch(path: Path) -> None:
    """Download the country file and keep the per-hexagon counts."""
    with tempfile.TemporaryDirectory() as folder:
        packed = Path(folder) / "population.gpkg.gz"
        download(URL, packed)
        extract(packed, path)


def density(cells: pd.Index, path: Path) -> pd.Series:
    """Residents per sq km of the Kontur hexagon each hexagon sits in; a gap where Kontur has nobody."""
    people = pd.read_parquet(path).set_index("h3")["population"]
    parents = pd.Series([h3.cell_to_parent(cell, KONTUR_RESOLUTION) for cell in cells], index=cells)
    km2 = parents.map(lambda parent: h3.cell_area(parent, unit="km^2"))
    return (parents.map(people) / km2).rename("people_per_km2_alt")
