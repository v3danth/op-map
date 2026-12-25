"""Sentinel-2 greenness: pick clear dry-season scenes and save NDVI rasters for the city."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.windows import Window, from_bounds

from .cities import City

logger = logging.getLogger(__name__)

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
MAX_CLOUD_PERCENT = 5
MAX_NODATA_PERCENT = 20
# Scenes processed since 2022 store reflectance shifted up by this amount.
BOA_OFFSET = 1000
NDVI_SCALE = 10000
NDVI_NODATA = -32768


def clear_scenes(city: City) -> dict[str, Any]:
    """The least cloudy scene per satellite tile, so a city that spans tiles is fully covered."""
    search = Client.open(STAC_URL).search(
        collections=[COLLECTION],
        bbox=list(city.bbox),
        datetime=city.dry_season,
        query={"eo:cloud_cover": {"lt": MAX_CLOUD_PERCENT}},
    )
    best: dict[str, Any] = {}
    for item in search.items():
        props = item.properties
        if props.get("s2:nodata_pixel_percentage", 0) > MAX_NODATA_PERCENT:
            continue
        tile = f"{props['mgrs:utm_zone']}{props['mgrs:latitude_band']}{props['mgrs:grid_square']}"
        current = best.get(tile)
        if current is None or props["eo:cloud_cover"] < current.properties["eo:cloud_cover"]:
            best[tile] = item
    if not best:
        raise RuntimeError(f"no clear Sentinel-2 scene for {city.name} in {city.dry_season}")
    return best


def read_band(href: str, city: City) -> tuple[np.ndarray, Any, Any]:
    """Read only the city's window of one band; returns values, transform and CRS."""
    with rasterio.open(href) as source:
        to_scene = Transformer.from_crs(4326, source.crs, always_xy=True)
        xs, ys = to_scene.transform(
            [city.west, city.east, city.west, city.east],
            [city.south, city.south, city.north, city.north],
        )
        window = from_bounds(min(xs), min(ys), max(xs), max(ys), source.transform)
        window = window.round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, source.width, source.height))
        values = source.read(1, window=window).astype(np.float32)
        return values, source.window_transform(window), source.crs


def ndvi(item: Any, city: City) -> tuple[np.ndarray, Any, Any]:
    """Greenness index in [-1, 1]; NaN where the scene has no data."""
    red, transform, crs = read_band(item.assets["red"].href, city)
    nir, _, _ = read_band(item.assets["nir"].href, city)
    missing = (red == 0) | (nir == 0)
    if not item.properties.get("earthsearch:boa_offset_applied", False):
        red, nir = red - BOA_OFFSET, nir - BOA_OFFSET
    red, nir = np.clip(red, 1, None), np.clip(nir, 1, None)
    index = (nir - red) / (nir + red)
    index[missing] = np.nan
    return index, transform, crs


def fetch_ndvi(city: City) -> list[Path]:
    """Save one NDVI raster per satellite tile that touches the city."""
    city.trees.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for tile, item in clear_scenes(city).items():
        try:
            index, transform, crs = ndvi(item, city)
        except rasterio.errors.WindowError:
            logger.info("tile %s does not overlap the city box", tile)
            continue
        if index.size == 0 or np.isnan(index).all():
            continue
        scaled = np.where(np.isnan(index), NDVI_NODATA, np.round(index * NDVI_SCALE)).astype(np.int16)
        path = city.trees / f"ndvi_{tile}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=scaled.shape[0],
            width=scaled.shape[1],
            count=1,
            dtype="int16",
            crs=crs,
            transform=transform,
            nodata=NDVI_NODATA,
            compress="deflate",
        ) as target:
            target.write(scaled, 1)
            target.update_tags(scene=item.id, cloud_cover=str(item.properties["eo:cloud_cover"]))
        logger.info("saved %s from scene %s (%s)", path, item.id, index.shape)
        paths.append(path)
    return paths
