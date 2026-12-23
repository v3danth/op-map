"""The hexagon grid every signal is measured on, and the neighbourhood smoothing over it."""

from collections.abc import Iterable

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from .cities import City

# About 0.1 sq km per hexagon: small enough to resolve a single layout.
RESOLUTION = 9
# Each hexagon is described by itself plus this many rings of neighbours, so
# ratios such as "share of four-way junctions" rest on enough streets to be stable.
SMOOTHING_RINGS = 1


def city_cells(city: City) -> list[str]:
    """Every hexagon whose centre falls inside the city box."""
    box = h3.LatLngPoly(
        [
            (city.south, city.west),
            (city.south, city.east),
            (city.north, city.east),
            (city.north, city.west),
        ]
    )
    return sorted(h3.polygon_to_cells(box, RESOLUTION))


def cells_of(lats: Iterable[float], lngs: Iterable[float]) -> list[str]:
    """The hexagon containing each point."""
    return [h3.latlng_to_cell(lat, lng, RESOLUTION) for lat, lng in zip(lats, lngs, strict=True)]


def cell_polygons(cells: list[str]) -> gpd.GeoDataFrame:
    """Hexagon outlines in longitude/latitude, indexed by cell id."""
    outlines = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]) for cell in cells]
    return gpd.GeoDataFrame(index=pd.Index(cells, name="cell"), geometry=outlines, crs=4326)


def cell_centres(cells: list[str]) -> pd.DataFrame:
    """Latitude and longitude of each hexagon centre, indexed by cell id."""
    centres = np.array([h3.cell_to_latlng(cell) for cell in cells])
    return pd.DataFrame({"lat": centres[:, 0], "lng": centres[:, 1]}, index=pd.Index(cells, name="cell"))


def neighbourhood_sum(sums: pd.DataFrame, cells: list[str], rings: int = SMOOTHING_RINGS) -> pd.DataFrame:
    """Add up each column over a hexagon and its surrounding rings.

    Works only for columns that are totals or counts; ratios are taken afterwards.
    """
    known = set(cells)
    pairs = pd.DataFrame(
        [
            (cell, neighbour)
            for cell in cells
            for neighbour in h3.grid_disk(cell, rings)
            if neighbour in known
        ],
        columns=["cell", "neighbour"],
    )
    joined = pairs.merge(sums, left_on="neighbour", right_index=True, how="left")
    totals = joined.drop(columns="neighbour").groupby("cell").sum()
    return totals.reindex(cells).fillna(0.0)
