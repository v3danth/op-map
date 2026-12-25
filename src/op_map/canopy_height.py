"""Second tree-cover source: Meta and WRI's one-metre canopy height map.

The map is far finer than the analysis needs and slow to download in full, so
only one height is read per ten-metre block. The server is slow: allow about
twenty minutes a city.
"""

import logging
import math
from pathlib import Path

import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from rasterio.windows import transform as window_transform

from .cities import City
from .partial import completed

logger = logging.getLogger(__name__)

TILE_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{tile}.tif"
# The map is cut into web-map tiles at this zoom level, named by quadkey.
TILE_ZOOM = 9
# Vegetation at least this tall is a tree rather than a hedge or a crop.
TREE_HEIGHT_M = 3
# Source pixels per side of a saved block; the source is about 1.2 m per pixel.
BLOCK = 8


def quadkey(lat: float, lng: float) -> tuple[int, int]:
    """Column and row of the web-map tile that holds a position."""
    scale = 2**TILE_ZOOM
    column = int((lng + 180) / 360 * scale)
    row = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * scale)
    return column, row


def tile_name(column: int, row: int) -> str:
    """A tile's quadkey: one base-four digit per zoom level."""
    return "".join(str(((column >> bit) & 1) + 2 * ((row >> bit) & 1)) for bit in reversed(range(TILE_ZOOM)))


def tiles(city: City) -> list[str]:
    """Quadkeys of every tile the city's box touches."""
    west, north = quadkey(city.north, city.west)
    east, south = quadkey(city.south, city.east)
    return [tile_name(col, row) for row in range(north, south + 1) for col in range(west, east + 1)]


def fetch_tile(tile: str, city: City, path: Path) -> None:
    """Save the city's part of one tile at reduced resolution, heights in metres."""
    with rasterio.open(TILE_URL.format(tile=tile)) as source:
        bounds = transform_bounds("EPSG:4326", source.crs, *city.bbox)
        window = from_bounds(*bounds, transform=source.transform).round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, source.width, source.height))
        rows, cols = int(window.height) // BLOCK, int(window.width) // BLOCK
        # Asking for fewer pixels than the window holds makes the reader sample one row in every BLOCK.
        heights = source.read(1, window=window, out_shape=(rows, cols))
        transform = window_transform(window, source.transform) * Affine.scale(
            window.width / cols, window.height / rows
        )
        profile = {"crs": source.crs, "dtype": heights.dtype, "nodata": source.nodata}
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        transform=transform,
        compress="deflate",
        **profile,
    ) as target:
        target.write(heights, 1)


def fetch(city: City) -> list[Path]:
    """Download every canopy-height tile over the city that is not already saved."""
    city.trees.mkdir(parents=True, exist_ok=True)
    paths = []
    for tile in tiles(city):
        path = city.trees / f"canopy_height_{tile}.tif"
        if not path.exists():
            logger.info("downloading canopy height tile %s for %s", tile, city.name)
            with completed(path) as part:
                fetch_tile(tile, city, part)
        paths.append(path)
    return paths
