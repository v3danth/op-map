"""Railway lines and big roads that are being built or proposed, as distances.

A proposed line is a plan, not a promise: some are years away and some never
get built. Private building activity comes from the sale listings instead.
"""

import geopandas as gpd
import pandas as pd

from .cities import City
from .landuse import line
from .overpass import Elements
from .places import Kinds, Tags

STAGES = ("construction", "proposed")
RAIL_MODES = frozenset({"subway", "light_rail", "rail", "monorail"})
ROAD_CLASSES = frozenset({"motorway", "trunk", "primary", "secondary"})
LINK_SUFFIX = "_link"


def planned(tags: Tags, key: str) -> str:
    """What a not-yet-open way will be, under either way mappers write it down."""
    stage = tags.get(key, "")
    if stage in STAGES:
        return tags.get(stage, "")
    return next((tags[f"{stage}:{key}"] for stage in STAGES if f"{stage}:{key}" in tags), "")


def is_rail(tags: Tags) -> bool:
    return planned(tags, "railway") in RAIL_MODES


def is_road(tags: Tags) -> bool:
    return planned(tags, "highway").removesuffix(LINK_SUFFIX) in ROAD_CLASSES


KINDS: Kinds = {"upcoming_rail": is_rail, "upcoming_road": is_road}


def lines(elements: Elements, kind: str, city: City) -> gpd.GeoDataFrame:
    """The ways of one kind as lines in the city's projection."""
    test = KINDS[kind]
    shapes = [
        line(el["geometry"])
        for el in elements
        if test(el.get("tags", {})) and len(el.get("geometry", [])) >= 2
    ]
    return gpd.GeoDataFrame(geometry=shapes, crs=4326).to_crs(city.utm_epsg)


def distances(centres: pd.DataFrame, elements: Elements, city: City) -> pd.DataFrame:
    """Per hexagon: km from its centre to the nearest upcoming railway line and upcoming big road."""
    here = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(centres["lng"], centres["lat"]), index=centres.index, crs=4326
    ).to_crs(city.utm_epsg)
    columns = {}
    for kind in KINDS:
        ways = lines(elements, kind, city)
        if ways.empty:
            continue
        nearest = gpd.sjoin_nearest(here, ways, distance_col="metres")
        columns[f"{kind}_km"] = nearest.groupby(level=0)["metres"].min() / 1000
    return pd.DataFrame(columns, index=centres.index)
