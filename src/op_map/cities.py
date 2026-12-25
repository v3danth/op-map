"""The cities the analysis covers; adding a city is one row in CITIES."""

from pathlib import Path
from typing import NamedTuple

DATA_ROOT = Path("data")
OUT_ROOT = Path("out")


class City(NamedTuple):
    """A study area: a bounding box plus the settings that differ by city."""

    key: str
    name: str
    west: float
    south: float
    east: float
    north: float
    utm_epsg: int
    dry_season: str
    listing_names: tuple[str, ...]
    # Ward outlines with census population, where someone has published them.
    wards_url: str | None = None
    # Where listing sites pin an address they could not place, as (lat, lng): the city's middle, not a home.
    stand_in_points: tuple[tuple[float, float], ...] = ()

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Bounds as (west, south, east, north), the order most tools expect."""
        return (self.west, self.south, self.east, self.north)

    @property
    def raw(self) -> Path:
        """Folder for downloaded source files."""
        return DATA_ROOT / self.key / "raw"

    @property
    def trees(self) -> Path:
        """Folder for the greenness and tree-height rasters."""
        return self.raw / "trees"

    @property
    def derived(self) -> Path:
        """Folder for tables computed from the raw files."""
        return DATA_ROOT / self.key / "derived"


CITIES: dict[str, City] = {
    city.key: city
    for city in (
        City(
            key="bangalore",
            name="Bengaluru",
            west=77.44,
            south=12.82,
            east=77.80,
            north=13.15,
            utm_epsg=32643,
            dry_season="2026-02-01/2026-03-31",
            listing_names=("Bangalore",),
            stand_in_points=((12.9716, 77.5946),),
            wards_url=(
                "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data"
                "/master/Bangalore/BBMP_oldWards.geojson"
            ),
        ),
        City(
            key="mumbai",
            name="Mumbai",
            west=72.77,
            south=18.88,
            east=73.10,
            north=19.30,
            utm_epsg=32643,
            dry_season="2026-02-01/2026-03-31",
            listing_names=("Mumbai",),
            stand_in_points=((19.0760, 72.8777),),
        ),
        City(
            key="delhi",
            name="Delhi",
            west=76.84,
            south=28.40,
            east=77.35,
            north=28.88,
            utm_epsg=32643,
            dry_season="2026-02-01/2026-03-31",
            # The box takes in the edges of Gurgaon and Noida, which the listings file separately.
            listing_names=("Delhi", "Gurgaon", "Noida", "Noida-1"),
            stand_in_points=((28.6353, 77.2250),),
        ),
        City(
            key="chennai",
            name="Chennai",
            west=80.05,
            south=12.85,
            east=80.33,
            north=13.25,
            utm_epsg=32644,
            dry_season="2026-02-01/2026-03-31",
            listing_names=("Chennai",),
            stand_in_points=((13.0604, 80.2496),),
        ),
        City(
            key="hyderabad",
            name="Hyderabad",
            west=78.25,
            south=17.25,
            east=78.65,
            north=17.60,
            utm_epsg=32644,
            dry_season="2026-02-01/2026-03-31",
            listing_names=("Hyderabad",),
            stand_in_points=((17.3850, 78.4867),),
        ),
    )
}


def city(key: str) -> City:
    """Look a city up by key, naming the valid keys when it is unknown."""
    try:
        return CITIES[key]
    except KeyError:
        raise ValueError(f"unknown city {key!r}; choose from {tuple(CITIES)}") from None
