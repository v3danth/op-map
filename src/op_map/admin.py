"""Which ward, constituency, taluk and district each hexagon is in, and how crowded its ward is."""

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.ops import polygonize, unary_union

from .landuse import line, outlines
from .overpass import Elements

# OpenStreetMap's admin_level for each kind of area in India.
LEVELS = {"5": "district", "6": "taluk"}


def centre_points(centres: pd.DataFrame) -> gpd.GeoDataFrame:
    """Hexagon centres as points."""
    return gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(centres["lng"], centres["lat"]), index=centres.index, crs=4326
    )


def containing(centres: pd.DataFrame, areas: gpd.GeoDataFrame) -> pd.DataFrame:
    """The row of the area each hexagon centre falls in; hexagons outside every area are left out."""
    joined = gpd.sjoin(centre_points(centres), areas, predicate="within").drop(
        columns=["geometry", "index_right"]
    )
    return joined[~joined.index.duplicated()]


def ward_facts(centres: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Per hexagon: its ward, assembly constituency and the ward's residents at the 2001 census."""
    wards = gpd.read_file(path)
    facts = gpd.GeoDataFrame(
        {
            "ward": wards["WARD_NAME"].str.strip() + " (" + wards["WARD_NO"].astype(int).astype(str) + ")",
            "constituency": wards["ASS_CONST1"].str.strip(),
            "ward_people": wards["POP_TOTAL"],
        },
        geometry=wards.geometry,
        crs=wards.crs or 4326,
    ).to_crs(4326)
    return containing(centres, facts).reindex(centres.index)


def spread_people(facts: pd.DataFrame, built_m2: pd.Series) -> pd.Series:
    """Residents per hexagon: each ward's census count shared out by where its homes are.

    A hexagon gets the share of its ward's residents that matches its share of
    the ward's residential roof area. Floors are not known, so a tower block
    counts the same as a house of the same footprint.
    """
    share = built_m2 / built_m2.groupby(facts["ward"]).transform("sum")
    return (facts["ward_people"] * share).rename("people")


def named_areas(elements: Elements, level: str) -> gpd.GeoDataFrame:
    """Boundary relations of one admin level as named polygons, stitched from their member ways."""
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        pieces = [line(piece) for piece in outlines(el) if len(piece) >= 2]
        if tags.get("admin_level") != level or not pieces:
            continue
        rows.append(
            {
                "name": tags.get("name:en") or tags.get("name", ""),
                "geometry": unary_union(list(polygonize(unary_union(pieces)))),
            }
        )
    return gpd.GeoDataFrame(rows, columns=["name", "geometry"], geometry="geometry", crs=4326)


def area_names(centres: pd.DataFrame, elements: Elements) -> pd.DataFrame:
    """Per hexagon: the district and taluk it is in."""
    columns = {
        kind: containing(centres, named_areas(elements, level))["name"] for level, kind in LEVELS.items()
    }
    return pd.DataFrame(columns, index=centres.index)
