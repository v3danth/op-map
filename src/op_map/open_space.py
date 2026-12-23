"""Parks and lakes: how far each hexagon is from the nearest one."""

from collections.abc import Callable
from typing import Any

import geopandas as gpd
import pandas as pd

from . import overpass
from .cities import City
from .landuse import polygons
from .overpass import Elements

Tags = dict[str, Any]

PARK_LEISURE = frozenset(overpass.PARK_LEISURE.split("|"))
# Water that is not somewhere people would choose to live beside.
NOT_A_LAKE = frozenset({"river", "canal", "drain", "stream", "ditch", "wastewater", "basin", "moat"})
# Smaller than these, a mapped area is a traffic island or a tank rather than a park or a lake.
MIN_AREA_M2 = {"park": 1_000, "lake": 20_000}


def is_park(tags: Tags) -> bool:
    return tags.get("leisure") in PARK_LEISURE


def is_lake(tags: Tags) -> bool:
    return tags.get("natural") == "water" and tags.get("water") not in NOT_A_LAKE


KINDS: dict[str, Callable[[Tags], bool]] = {"park": is_park, "lake": is_lake}


def areas(elements: Elements, kind: str, city: City) -> gpd.GeoDataFrame:
    """Outlines of one kind of open space, in metres, with the too-small ones dropped."""
    chosen = [element for element in elements if KINDS[kind](element.get("tags", {}))]
    shapes = polygons(chosen).to_crs(city.utm_epsg)
    return shapes[shapes.geometry.area >= MIN_AREA_M2[kind]]


def distances(centres: pd.DataFrame, elements: Elements, city: City) -> pd.DataFrame:
    """Per hexagon: km from its centre to the edge of the nearest park and the nearest lake."""
    here = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(centres["lng"], centres["lat"]), index=centres.index, crs=4326
    ).to_crs(city.utm_epsg)
    columns = {}
    for kind in KINDS:
        nearest = gpd.sjoin_nearest(here, areas(elements, kind, city), distance_col="metres")
        columns[f"{kind}_km"] = nearest.groupby(level=0)["metres"].min() / 1000
    return pd.DataFrame(columns, index=centres.index)
