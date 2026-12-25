"""Download every raw input for a city, skipping files that are already present."""

import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import canopy_height, crime, imagery, open_buildings, overpass, population, violations
from .cities import DATA_ROOT, City
from .partial import completed, download

logger = logging.getLogger(__name__)

SHARED_RAW = DATA_ROOT / "shared" / "raw"
HUGGING_FACE = "https://huggingface.co/datasets"
# National or single-city files shared by every city: where each is kept and where a public copy lives.
SHARED_FILES: dict[str, tuple[str, str]] = {
    # Swiggy restaurant listing: name, area, cost for two, address.
    "restaurants": (
        "restaurants/swiggy_restaurants.csv",
        f"{HUGGING_FACE}/keertana-sri/zomato-data/resolve/main/restaurant.csv",
    ),
    # Zomato listing for Bengaluru only; a second opinion on restaurant cost.
    "restaurants_alt": (
        "restaurants/zomato_bangalore.csv",
        f"{HUGGING_FACE}/Yashavanth-L/BangaloreZomatoData.csv/resolve/main/BangaloreZomatoData.csv",
    ),
    # Makaan.com homes and plots for sale in eight cities, with positions.
    "sales": (
        "prices/makaan_sales.csv",
        f"{HUGGING_FACE}/InsiyaMaryam/Makaan-data/resolve/main/Makaan_cleaned_final.csv",
    ),
    # NoBroker homes to let in Bengaluru, 2017-18, with positions.
    "rents": (
        "prices/nobroker_rent.csv",
        "https://raw.githubusercontent.com/hdkjain/rtu_hackathon_nobroker/master/newdata.csv",
    ),
    # Magicbricks homes to let in six cities, 2022, by locality name.
    "rents_alt": (
        "prices/magicbricks_rent.csv",
        f"{HUGGING_FACE}/kidu14/House_Rent_Dataset/resolve/main/House_Rent_Dataset_Original.csv",
    ),
    # Meta Relative Wealth Index for India and Pakistan, from the Humanitarian Data Exchange.
    "wealth": (
        "people/relative_wealth_index.csv",
        "https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/resource/"
        "977923ab-c65a-4203-b216-e4b7483d56a5/download/ind_pak_relative_wealth_index.csv",
    ),
}

OSM_LAYERS: dict[str, Callable[[City], overpass.Elements]] = {
    "streets": overpass.fetch_streets,
    "pois": overpass.fetch_pois,
    "landuse": overpass.fetch_landuse,
    "open_space": overpass.fetch_open_space,
    "postcodes": overpass.fetch_postcodes,
    "civic": overpass.fetch_civic,
    "upcoming": overpass.fetch_upcoming,
    "boundaries": overpass.fetch_boundaries,
}


def osm_path(city: City, layer: str) -> Path:
    """Where one OpenStreetMap layer is stored."""
    return city.raw / "openstreetmap" / f"{layer}.json.gz"


def shared_path(name: str) -> Path:
    """Where one shared file is stored."""
    return SHARED_RAW / SHARED_FILES[name][0]


def crime_path() -> Path:
    """Located police case records, cut down to what the analysis reads."""
    return SHARED_RAW / "police" / "karnataka_fir_points.parquet"


def violations_path() -> Path:
    """Located traffic-police violation reports, cut down to what the analysis reads."""
    return SHARED_RAW / "police" / "bengaluru_traffic_violations.parquet"


def population_path() -> Path:
    """Kontur's modelled residents per hexagon, for the whole country."""
    return SHARED_RAW / "people" / "kontur_population_india.parquet"


def wards_path(city: City) -> Path:
    """Ward outlines with census population."""
    return city.raw / "areas" / "wards.geojson"


# Record sets that are trimmed as they are downloaded: where each is kept and what fetches it.
TRIMMED_RECORDS: tuple[tuple[Callable[[], Path], Callable[[Path], None]], ...] = (
    (crime_path, crime.fetch),
    (violations_path, violations.fetch),
    (population_path, population.fetch),
)


def traced_buildings_path(city: City) -> Path:
    """Overture footprints: hand-traced where OpenStreetMap has them."""
    return city.raw / "buildings" / "overture_buildings.parquet"


def detected_buildings_path(city: City) -> Path:
    """Google Open Buildings footprints: machine-detected, near-complete."""
    return city.raw / "buildings" / "google_buildings.parquet"


def overture_places_path(city: City) -> Path:
    """Overture Places: a second list of hospitals, colleges and offices."""
    return city.raw / "places" / "overture_places.parquet"


def ndvi_paths(city: City) -> list[Path]:
    """The greenness rasters already downloaded for the city."""
    return sorted(city.trees.glob("ndvi_*.tif"))


def canopy_height_paths(city: City) -> list[Path]:
    """The canopy-height rasters already downloaded for the city."""
    return sorted(city.trees.glob("canopy_height_*.tif"))


def fetch_osm(city: City) -> None:
    """Download each missing OpenStreetMap layer."""
    for layer, fetcher in OSM_LAYERS.items():
        path = osm_path(city, layer)
        if path.exists():
            continue
        logger.info("downloading OSM %s for %s", layer, city.name)
        with completed(path) as part:
            overpass.save(fetcher(city), part)


def fetch_overture(city: City, kind: str, path: Path) -> None:
    """Download one Overture layer for the city with Overture's own command-line tool."""
    if path.exists():
        return
    bbox = ",".join(str(value) for value in city.bbox)
    logger.info("downloading Overture %s layer for %s", kind, city.name)
    with completed(path) as part:
        command = [sys.executable, "-m", "overturemaps", "download", f"--bbox={bbox}"]
        subprocess.run([*command, "-f", "geoparquet", f"--type={kind}", "-o", str(part)], check=True)
        # The tool leaves a resume marker beside a finished download.
        part.with_name(part.name + ".state").unlink(missing_ok=True)


def fetch_detected_buildings(city: City) -> None:
    """Download Google Open Buildings footprints."""
    path = detected_buildings_path(city)
    if path.exists():
        return
    logger.info("downloading detected building footprints for %s", city.name)
    with completed(path) as part:
        open_buildings.fetch(city, part)


def fetch_shared() -> None:
    """Download each missing shared file."""
    for name, (_, url) in SHARED_FILES.items():
        path = shared_path(name)
        if path.exists():
            continue
        logger.info("downloading %s", path.name)
        with completed(path) as part:
            download(url, part)


def fetch_core(city: City) -> None:
    """Download everything a city needs to be built, leaving out the slow tree-height tiles."""
    fetch_shared()
    for where, fetcher in TRIMMED_RECORDS:
        if not where().exists():
            logger.info("downloading %s", where().name)
            with completed(where()) as part:
                fetcher(part)
    if city.wards_url and not wards_path(city).exists():
        logger.info("downloading ward outlines for %s", city.name)
        with completed(wards_path(city)) as part:
            download(city.wards_url, part)
    fetch_overture(city, "building", traced_buildings_path(city))
    fetch_overture(city, "place", overture_places_path(city))
    fetch_detected_buildings(city)
    if not ndvi_paths(city):
        imagery.fetch_ndvi(city)
    fetch_osm(city)


def fetch_all(city: City) -> None:
    """Download everything, the tree-height tiles last: they take about twenty minutes each."""
    fetch_core(city)
    canopy_height.fetch(city)
