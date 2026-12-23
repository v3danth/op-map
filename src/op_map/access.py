"""Proximity signals: how close each hexagon is to transit, main roads, hospitals, colleges and offices."""

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from .cities import City

NEARBY_RADIUS_M = 2000
LABEL_RADIUS_M = 2500
# Kinds measured by distance to the nearest one, and kinds measured by how many are nearby.
NEAREST_KINDS = ("metro", "railway")
COUNTED_KINDS = ("hospital", "institution", "office")
LABEL_PLACES = frozenset({"suburb", "neighbourhood", "quarter"})
# Beyond this many kernel radii a point's weight is too small to matter.
KERNEL_REACH = 3


def metres(lats: np.ndarray, lngs: np.ndarray, city: City) -> np.ndarray:
    """Positions as an (n, 2) array of metres in the city's projection."""
    xs, ys = Transformer.from_crs(4326, city.utm_epsg, always_xy=True).transform(lngs, lats)
    return np.column_stack([xs, ys])


def centre_metres(centres: pd.DataFrame, city: City) -> np.ndarray:
    """Hexagon centres in metres."""
    return metres(centres["lat"].to_numpy(), centres["lng"].to_numpy(), city)


def nearest_km(centres: pd.DataFrame, lats: np.ndarray, lngs: np.ndarray, city: City) -> np.ndarray:
    """Km from each hexagon centre to the closest of the given points."""
    return cKDTree(metres(lats, lngs, city)).query(centre_metres(centres, city))[0] / 1000


def count_nearby(
    centres: pd.DataFrame, lats: np.ndarray, lngs: np.ndarray, city: City, radius_m: float = NEARBY_RADIUS_M
) -> np.ndarray:
    """How many of the given points lie within the radius of each hexagon centre."""
    tree = cKDTree(metres(lats, lngs, city))
    return tree.query_ball_point(centre_metres(centres, city), radius_m, return_length=True).astype(float)


def proximity(centres: pd.DataFrame, pois: pd.DataFrame, city: City, suffix: str = "") -> pd.DataFrame:
    """Per hexagon: km to the nearest station of each kind, and counts of nearby facilities."""
    columns: dict[str, np.ndarray] = {}
    for kind in NEAREST_KINDS + COUNTED_KINDS:
        chosen = pois[pois["kind"] == kind]
        if chosen.empty:
            continue
        lats, lngs = chosen["lat"].to_numpy(), chosen["lng"].to_numpy()
        if kind in NEAREST_KINDS:
            columns[f"{kind}_km{suffix}"] = nearest_km(centres, lats, lngs, city)
        else:
            columns[f"{kind}s_nearby{suffix}"] = count_nearby(centres, lats, lngs, city)
    return pd.DataFrame(columns, index=centres.index)


def kernel_mean(
    centres: pd.DataFrame,
    points: pd.DataFrame,
    values: np.ndarray,
    city: City,
    radius_m: float,
    min_weight: float,
) -> np.ndarray:
    """Average of point values around each hexagon, nearer points counting more.

    Left empty where too few points are close enough to trust the average.
    """
    here = cKDTree(centre_metres(centres, city))
    there = cKDTree(metres(points["lat"].to_numpy(), points["lng"].to_numpy(), city))
    pairs = here.sparse_distance_matrix(there, KERNEL_REACH * radius_m, output_type="coo_matrix").tocsr()
    pairs.data = np.exp(-(pairs.data**2) / (2 * radius_m**2))
    mass = np.asarray(pairs.sum(axis=1)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = pairs @ values / mass
    mean[mass < min_weight] = np.nan
    return mean


def nearest_place(centres: pd.DataFrame, pois: pd.DataFrame, city: City) -> pd.Series:
    """The named locality closest to each hexagon, so a reader can tell where a hexagon is."""
    named = pois[(pois["kind"] == "place") & pois["place"].isin(LABEL_PLACES)]
    tree = cKDTree(metres(named["lat"].to_numpy(), named["lng"].to_numpy(), city))
    here = metres(centres["lat"].to_numpy(), centres["lng"].to_numpy(), city)
    distance, index = tree.query(here)
    names = named["name"].to_numpy()[index]
    return pd.Series(np.where(distance <= LABEL_RADIUS_M, names, ""), index=centres.index, name="locality")
