"""Share of each hexagon taken by land nobody lives on: industry, defence, rail yards, airports."""

from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from .cities import City
from .overpass import Elements

Geometry = list[dict[str, float]]


def line(geometry: Geometry) -> LineString:
    """An OSM way's points as a line in longitude/latitude."""
    return LineString([(point["lon"], point["lat"]) for point in geometry])


def outlines(element: dict[str, Any]) -> list[Geometry]:
    """The pieces of one area's outer boundary: the way itself, or a relation's outer members."""
    if element["type"] == "way":
        return [element["geometry"]] if "geometry" in element else []
    return [
        member["geometry"]
        for member in element.get("members", [])
        if member.get("role") != "inner" and "geometry" in member
    ]


def polygons(elements: Elements) -> gpd.GeoDataFrame:
    """Mapped areas as polygons in longitude/latitude.

    Large estates are often drawn as several ways joined end to end, so each
    area's pieces are stitched into rings rather than assumed closed.
    """
    shapes = [
        shape
        for element in elements
        if (pieces := [line(piece) for piece in outlines(element) if len(piece) >= 2])
        for shape in polygonize(unary_union(pieces))
    ]
    return gpd.GeoDataFrame(geometry=shapes, crs=4326)


def non_residential_share(hexagons: gpd.GeoDataFrame, elements: Elements, city: City) -> pd.Series:
    """Fraction of each hexagon's area covered by non-residential land."""
    land = polygons(elements).to_crs(city.utm_epsg)
    land["geometry"] = land.geometry.buffer(0)
    merged = gpd.GeoDataFrame(geometry=[land.geometry.union_all()], crs=city.utm_epsg).explode(
        index_parts=False
    )
    cells = hexagons.to_crs(city.utm_epsg).reset_index()
    pieces = gpd.overlay(cells, merged, how="intersection")
    covered = pieces.assign(covered=pieces.geometry.area).groupby("cell")["covered"].sum()
    share = covered.reindex(hexagons.index).fillna(0.0) / cells.set_index("cell").geometry.area
    return share.rename("non_residential_share")
