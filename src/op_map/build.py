"""Assemble every signal for a city into one table of scored hexagons."""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import reduce
from pathlib import Path

import geopandas as gpd
import pandas as pd

from . import (
    access,
    admin,
    buildings,
    canopy,
    civic,
    crime,
    dining,
    fetch,
    gazetteer,
    grid,
    landuse,
    market,
    open_space,
    overpass,
    places,
    population,
    score,
    streets,
    upcoming,
    value,
    violations,
    wealth,
)
from .cities import City

logger = logging.getLogger(__name__)

RasterSums = Callable[..., pd.DataFrame]


@contextmanager
def timed(stage: str) -> Iterator[None]:
    """Log how long a stage took, so a slow build says where the time went."""
    start = time.perf_counter()
    yield
    logger.info("%s took %.1f s", stage, time.perf_counter() - start)


def cells_path(city: City) -> Path:
    """Where the finished hexagon table is stored."""
    return city.derived / "cells.parquet"


def cell_totals(
    city: City, hexagons: gpd.GeoDataFrame, seg: streets.Segments, counted: list[pd.DataFrame]
) -> pd.DataFrame:
    """Raw per-hexagon totals from streets, buildings, imagery and record counts, before any smoothing."""
    with timed("reading building footprints"):
        plots = buildings.plot_sums(buildings.footprints(fetch.traced_buildings_path(city), city))
        roofs = buildings.footprints(fetch.detected_buildings_path(city), city)
    logger.info("%d detected building footprints", len(roofs))
    samples = streets.sample_points(seg, seg.is_local)
    logger.info("%d street-width sample points", len(samples.lat))
    roof_x, roof_y = roofs["x"].to_numpy(), roofs["y"].to_numpy()

    def raster_sums(paths: list[Path], sums: RasterSums) -> pd.DataFrame:
        """Totals over every raster of one kind; an empty table when none has been downloaded."""
        parts = [sums(path, hexagons, roof_x, roof_y, city) for path in paths]
        return reduce(pd.DataFrame.add, parts) if parts else pd.DataFrame(index=hexagons.index)

    with timed("street plan"):
        street_plan = [streets.junction_sums(seg), streets.alignment_sums(seg), streets.wiggle_sums(seg)]
    with timed("street width"):
        widths = buildings.street_width_sums(roofs, samples, city)
    if not fetch.canopy_height_paths(city):
        logger.warning("no tree-height tiles for %s: scoring without tree cover", city.name)
    with timed("tree cover"):
        greenery = [
            raster_sums(fetch.ndvi_paths(city), canopy.canopy_sums),
            raster_sums(fetch.canopy_height_paths(city), canopy.tall_canopy_sums),
        ]
    tables = [*street_plan, plots, buildings.cover_sums(roofs), widths, *greenery, *counted]
    totals = pd.concat([table.reindex(hexagons.index) for table in tables], axis=1).fillna(0.0)
    return totals.assign(window_cells=1.0)


def road_distances(centres: pd.DataFrame, seg: streets.Segments, city: City) -> pd.DataFrame:
    """Per hexagon: km to the nearest main road, and to the nearest highway."""
    chosen = {"main_road_km": seg.is_main, "highway_km": seg.is_highway}
    columns = {}
    for column, flags in chosen.items():
        samples = streets.sample_points(seg, flags)
        if len(samples.lat):
            columns[column] = access.nearest_km(centres, samples.lat, samples.lng, city)
    return pd.DataFrame(columns, index=centres.index)


def ward_facts(centres: pd.DataFrame, city: City) -> pd.DataFrame:
    """Ward, constituency and ward residents, for a city whose ward outlines have been downloaded."""
    path = fetch.wards_path(city)
    return admin.ward_facts(centres, path) if path.exists() else pd.DataFrame(index=centres.index)


def residents(wards: pd.DataFrame, raw: pd.DataFrame, non_residential: pd.Series) -> list[pd.DataFrame]:
    """Estimated residents per hexagon, where the city has ward census counts."""
    if "ward_people" not in wards:
        return []
    return [admin.spread_people(wards, raw["built_m2"] * (1 - non_residential)).to_frame()]


def listing_signals(city: City, centres: pd.DataFrame, pois: pd.DataFrame) -> pd.DataFrame:
    """Restaurant cost, rents and sale prices, each smoothed from listings around the hexagon.

    A listing source that has nothing for this city simply leaves its column out.
    """
    postcodes = gazetteer.postcode_centres(overpass.load(fetch.osm_path(city, "postcodes")))
    localities = gazetteer.localities(pois, city)
    eateries = gazetteer.locate(
        dining.restaurants(fetch.shared_path("restaurants"), city), postcodes, localities
    )
    eateries_alt = gazetteer.locate(
        dining.zomato_restaurants(fetch.shared_path("restaurants_alt"), city), postcodes, localities
    )
    logger.info("%d restaurants placed on the map, %d from the second list", len(eateries), len(eateries_alt))
    sales = market.sales(fetch.shared_path("sales"), city)
    priced = {
        "rent_per_sqft": market.one_per_place(market.rents(fetch.shared_path("rents"), city)),
        "home_price_per_sqft": market.one_per_place(sales[~sales["is_plot"]]),
        "land_price_per_sqft": market.one_per_place(sales[sales["is_plot"]]),
        "rent_per_sqft_alt": gazetteer.locate(
            market.named_rents(fetch.shared_path("rents_alt"), city), {}, localities
        ),
    }
    logger.info("priced places: %s", {key: len(listings) for key, listings in priced.items()})
    columns = {
        "dining_cost": dining.dining_cost(centres, eateries, city) if len(eateries) else None,
        "dining_cost_alt": dining.dining_cost(centres, eateries_alt, city) if len(eateries_alt) else None,
        **{
            key: market.price_near(centres, listings, city) if len(listings) else None
            for key, listings in priced.items()
        },
        "new_homes_share": market.share_under_construction(centres, sales[~sales["is_plot"]], city)
        if len(sales)
        else None,
    }
    return pd.DataFrame(
        {key: column for key, column in columns.items() if column is not None}, index=centres.index
    )


def score_city(city: City) -> pd.DataFrame:
    """Compute all signals and the affluence score, and save the table."""
    cells = grid.city_cells(city)
    hexagons = grid.cell_polygons(cells)
    centres = grid.cell_centres(cells)
    logger.info("%d hexagons over %s", len(cells), city.name)

    seg = streets.segments(overpass.load(fetch.osm_path(city, "streets")))
    logger.info("%d street segments", len(seg.start))
    cases = crime.cases(fetch.crime_path(), city)
    counted = [crime.cell_counts(cases), violations.cell_counts(fetch.violations_path(), city)]
    logger.info("%d located police cases", len(cases))
    wards = ward_facts(centres, city)
    non_residential = landuse.non_residential_share(
        hexagons, overpass.load(fetch.osm_path(city, "landuse")), city
    )
    raw = cell_totals(city, hexagons, seg, counted)
    raw = pd.concat([raw, *residents(wards, raw, non_residential)], axis=1).fillna(0.0)
    totals = grid.neighbourhood_sum(raw, cells)
    pois = places.points(overpass.load(fetch.osm_path(city, "pois")))
    with timed("restaurant cost, rents and prices"):
        listings = listing_signals(city, centres, pois)

    frame = pd.concat(
        [
            centres,
            access.nearest_place(centres, pois, city),
            score.signals(totals),
            access.proximity(centres, pois, city),
            access.proximity(
                centres, places.overture_points(fetch.overture_places_path(city)), city, suffix="_alt"
            ),
            road_distances(centres, seg, city),
            civic.nearness(centres, overpass.load(fetch.osm_path(city, "civic")), city),
            upcoming.distances(centres, overpass.load(fetch.osm_path(city, "upcoming")), city),
            admin.area_names(centres, overpass.load(fetch.osm_path(city, "boundaries"))),
            wards,
            crime.stations(cases, centres, city),
            population.density(centres.index, fetch.population_path()),
            open_space.distances(centres, overpass.load(fetch.osm_path(city, "open_space")), city),
            listings,
            wealth.relative_wealth(centres, fetch.shared_path("wealth"), city),
            non_residential,
        ],
        axis=1,
    )
    scored = frame[score.is_scored(frame)]
    ranks = score.percentiles(scored)
    gaps = value.gaps(scored, ranks)
    ranks = ranks.join(score.percentiles(gaps))
    frame = (
        frame.join(gaps)
        .join(ranks.add_suffix("_rank"))
        .assign(score=score.composite(ranks, score.default_weights()))
    )
    logger.info("share of price spread the signals explain on held-out areas: %s", value.fit_quality(frame))
    path = cells_path(city)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    logger.info("%d of %d hexagons scored; saved %s", len(scored), len(frame), path)
    return frame
