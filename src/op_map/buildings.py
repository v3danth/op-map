"""Building-footprint signals: plot size, how tightly land is built over, and street width.

Two footprint sources are used for what each does best. Hand-traced outlines
(Overture, mostly OpenStreetMap) keep a large house under trees as one shape, so
they give plot size. Machine-detected roofs (Google Open Buildings) miss far fewer
buildings in dense areas, so they give built-up cover and street width.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from .cities import City
from .grid import cells_of
from .streets import StreetSamples

# Smaller outlines are sheds, kiosks and detection noise.
MIN_FOOTPRINT_M2 = 15
# Larger outlines are factories, malls and campuses; counting them at this size
# keeps them from passing as generous house plots.
MAX_PLOT_FOOTPRINT_M2 = 600
# How far to look for a building on each side of a street's centre line.
STREET_SIDE_REACH_M = 25


def footprints(path: Path, city: City) -> gpd.GeoDataFrame:
    """Building outlines in the city's metric projection, with area and centre point."""
    frame = gpd.read_parquet(path, columns=["geometry"]).to_crs(city.utm_epsg)
    frame["area_m2"] = frame.geometry.area
    frame = frame[frame["area_m2"] >= MIN_FOOTPRINT_M2].reset_index(drop=True)
    centres = frame.geometry.centroid
    frame["x"], frame["y"] = centres.x, centres.y
    lng, lat = Transformer.from_crs(city.utm_epsg, 4326, always_xy=True).transform(
        frame["x"].to_numpy(), frame["y"].to_numpy()
    )
    frame["cell"] = cells_of(lat, lng)
    return frame


def plot_sums(frame: gpd.GeoDataFrame) -> pd.DataFrame:
    """Per hexagon: outline count and summed log-area, for a typical plot size.

    The log sum gives a geometric mean later, so one large building cannot make
    a hexagon of small houses look like large plots.
    """
    return (
        frame.assign(
            plot_outlines=1.0,
            log_area=np.log(frame["area_m2"].clip(upper=MAX_PLOT_FOOTPRINT_M2)),
        )
        .groupby("cell")[["plot_outlines", "log_area"]]
        .sum()
    )


def cover_sums(frame: gpd.GeoDataFrame) -> pd.DataFrame:
    """Per hexagon: how many roofs there are and how much ground they cover."""
    return (
        frame.assign(buildings=1.0, built_m2=frame["area_m2"])
        .groupby("cell")[["buildings", "built_m2"]]
        .sum()
    )


def nearest_along(
    tree: shapely.STRtree, shapes: np.ndarray, origin: np.ndarray, reach: np.ndarray
) -> np.ndarray:
    """Distance from each origin to the closest building its probe line touches; NaN if none."""
    probes = shapely.linestrings(np.stack([origin, origin + reach], axis=1))
    probe_index, shape_index = tree.query(probes, predicate="intersects")
    gap = shapely.distance(shapely.points(origin[probe_index]), shapes[shape_index])
    nearest = np.full(len(origin), np.inf)
    np.minimum.at(nearest, probe_index, gap)
    return np.where(np.isinf(nearest), np.nan, nearest)


def street_width_sums(frame: gpd.GeoDataFrame, samples: StreetSamples, city: City) -> pd.DataFrame:
    """Per hexagon: summed building-to-building width at points along local streets.

    A probe runs out sideways from the centre line in both directions; only
    points with a building on each side count, so a street past vacant plots
    does not read as a boulevard.
    """
    xs, ys = Transformer.from_crs(4326, city.utm_epsg, always_xy=True).transform(samples.lng, samples.lat)
    origin = np.column_stack([xs, ys])
    sideways = STREET_SIDE_REACH_M * np.column_stack([-samples.north, samples.east])
    shapes = frame.geometry.to_numpy()
    tree = shapely.STRtree(shapes)
    width = nearest_along(tree, shapes, origin, sideways) + nearest_along(tree, shapes, origin, -sideways)
    lined = ~np.isnan(width)
    measured = pd.DataFrame(
        {
            "cell": cells_of(samples.lat[lined], samples.lng[lined]),
            "width_m": width[lined],
            "width_samples": 1.0,
        }
    )
    return measured.groupby("cell").sum()
