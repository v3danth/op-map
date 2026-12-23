"""Tree-cover signal: dry-season greenness of the ground in and around the houses."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation

from .canopy_height import TREE_HEIGHT_M
from .cities import City
from .imagery import NDVI_SCALE

# In the dry season grass and scrub have browned, so greenness above this is mostly tree canopy.
CANOPY_NDVI = 0.40
# Only count pixels this close to a building, so a farm or lake edge inside a
# hexagon is not mistaken for a leafy street.
NEAR_BUILDING_PIXELS = 4
NO_CELL = -1


def lived_in_pixels(
    path: Path, hexagons: gpd.GeoDataFrame, building_x: np.ndarray, building_y: np.ndarray, city: City
) -> tuple[np.ndarray, np.ndarray]:
    """Raster values on lived-in ground, and the position of the hexagon each one falls in."""
    with rasterio.open(path) as source:
        values = source.read(1)
        valid = values != source.nodata
        transform, crs, shape = source.transform, source.crs, source.shape

    outlines = hexagons.to_crs(crs).geometry
    cell_index = rasterize(
        zip(outlines, range(len(outlines)), strict=True),
        out_shape=shape,
        transform=transform,
        fill=NO_CELL,
        dtype="int32",
    )

    xs, ys = Transformer.from_crs(city.utm_epsg, crs, always_xy=True).transform(building_x, building_y)
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    built = np.zeros(shape, dtype=bool)
    built[rows[inside], cols[inside]] = True
    lived_in = binary_dilation(built, iterations=NEAR_BUILDING_PIXELS)

    use = valid & lived_in & (cell_index != NO_CELL)
    return values[use].astype(np.float32), cell_index[use]


def canopy_sums(
    path: Path, hexagons: gpd.GeoDataFrame, building_x: np.ndarray, building_y: np.ndarray, city: City
) -> pd.DataFrame:
    """Per hexagon: lived-in pixels, how many are canopy, and their summed greenness."""
    values, index = lived_in_pixels(path, hexagons, building_x, building_y, city)
    ndvi = np.clip(values / NDVI_SCALE, 0, 1)
    size = len(hexagons)
    return pd.DataFrame(
        {
            "lived_px": np.bincount(index, minlength=size).astype(float),
            "canopy_px": np.bincount(index, weights=ndvi >= CANOPY_NDVI, minlength=size),
            "ndvi_sum": np.bincount(index, weights=ndvi, minlength=size),
        },
        index=hexagons.index,
    )


def tall_canopy_sums(
    path: Path, hexagons: gpd.GeoDataFrame, building_x: np.ndarray, building_y: np.ndarray, city: City
) -> pd.DataFrame:
    """Per hexagon, from the canopy-height map: lived-in blocks and how many stand under tall trees."""
    heights, index = lived_in_pixels(path, hexagons, building_x, building_y, city)
    size = len(hexagons)
    return pd.DataFrame(
        {
            "height_px": np.bincount(index, minlength=size).astype(float),
            "tall_px": np.bincount(index, weights=heights >= TREE_HEIGHT_M, minlength=size),
        },
        index=hexagons.index,
    )
