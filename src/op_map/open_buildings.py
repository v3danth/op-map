"""Building footprints from Google Open Buildings, which outlines nearly every roof in Indian cities."""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import s2cell

from .cities import City

logger = logging.getLogger(__name__)

# The dataset is published as one file per level-6 S2 cell (roughly 150 km across).
URL = (
    "https://storage.googleapis.com/open-buildings-data/v3/"
    "polygons_s2_level_6_gzip_no_header/{token}_buildings.csv.gz"
)
S2_LEVEL = 6
COLUMNS = ("latitude", "longitude", "area_in_meters", "confidence", "geometry", "full_plus_code")
KEPT_COLUMNS = ("latitude", "longitude", "confidence", "geometry")
ROWS_PER_CHUNK = 500_000
TOKEN_SAMPLES_PER_SIDE = 12


def tokens(city: City) -> list[str]:
    """The S2 cells the city box touches, found by sampling points across it."""
    return sorted(
        {
            s2cell.lat_lon_to_token(lat, lng, S2_LEVEL)
            for lat in np.linspace(city.south, city.north, TOKEN_SAMPLES_PER_SIDE)
            for lng in np.linspace(city.west, city.east, TOKEN_SAMPLES_PER_SIDE)
        }
    )


def rows_in_city(token: str, city: City) -> pd.DataFrame:
    """Stream one regional file and keep only the rows inside the city box."""
    kept = [
        chunk[
            chunk["latitude"].between(city.south, city.north)
            & chunk["longitude"].between(city.west, city.east)
        ]
        for chunk in pd.read_csv(
            URL.format(token=token),
            names=COLUMNS,
            usecols=KEPT_COLUMNS,
            compression="gzip",
            chunksize=ROWS_PER_CHUNK,
        )
    ]
    return pd.concat(kept, ignore_index=True)


def fetch(city: City, path: Path) -> None:
    """Download the city's footprints and save them as GeoParquet."""
    rows = pd.concat([rows_in_city(token, city) for token in tokens(city)], ignore_index=True)
    logger.info("%d footprints inside %s", len(rows), city.name)
    outlines = gpd.GeoDataFrame(
        {"confidence": rows["confidence"]},
        geometry=gpd.GeoSeries.from_wkt(rows["geometry"]),
        crs=4326,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    outlines.to_parquet(path)
