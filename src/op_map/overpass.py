"""OpenStreetMap downloads through the Overpass API: streets, points of interest, land use."""

import gzip
import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

from .cities import City

logger = logging.getLogger(__name__)

ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
USER_AGENT = "op-map/0.1 (urban form research script)"
REQUEST_TIMEOUT_S = 600
RETRY_WAIT_S = 20
# How many times to go round the mirrors; the wait grows each round, since a busy
# public server needs minutes, not seconds, to clear.
RETRY_ROUNDS = 4
# Small tiles with a modest memory request: a busy public server admits a query by
# what it asks for, and turns away one that claims gigabytes.
STREET_TILES_PER_SIDE = 3

# Public streets a car can use. Service roads are left out because driveways
# and parking aisles create junctions that say nothing about the street plan.
STREET_CLASSES = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street"

STREETS_QUERY = """
[out:json][timeout:180][maxsize:536870912];
way["highway"~"^({classes})(_link)?$"]({bbox});
out body qt;
>;
out skel qt;
"""

POIS_QUERY = """
[out:json][timeout:300];
(
  nwr["railway"~"^(station|halt)$"]({bbox});
  nwr["amenity"~"^(hospital|university|college|research_institute)$"]({bbox});
  nwr["office"]({bbox});
  nwr["building"="office"]({bbox});
  node["place"~"^(suburb|neighbourhood|quarter|village|locality|town)$"]["name"]({bbox});
);
out center tags;
"""

# Police stations and the roadside kit that marks a busy road.
CIVIC_QUERY = """
[out:json][timeout:300];
(
  nwr["amenity"="police"]({bbox});
  node["highway"~"^(traffic_signals|speed_camera)$"]({bbox});
  nwr["man_made"="surveillance"]({bbox});
  node["barrier"="toll_booth"]({bbox});
);
out center tags;
"""

# Railways and roads being built or proposed. Mappers mark them either as
# railway=construction + construction=subway or with a construction: prefix.
UPCOMING_QUERY = """
[out:json][timeout:300];
(
  way["railway"~"^(construction|proposed)$"]({bbox});
  way["highway"~"^(construction|proposed)$"]({bbox});
  way["construction:railway"]({bbox});
  way["proposed:railway"]({bbox});
  way["construction:highway"]({bbox});
  way["proposed:highway"]({bbox});
);
out geom;
"""

# Districts (level 5) and taluks (level 6).
BOUNDARIES_QUERY = """
[out:json][timeout:300];
relation["boundary"="administrative"]["admin_level"~"^(5|6)$"]({bbox});
out geom;
"""

LANDUSE_QUERY = """
[out:json][timeout:300];
(
  way["landuse"~"^({kinds})$"]({bbox});
  relation["landuse"~"^({kinds})$"]({bbox});
  way["aeroway"="aerodrome"]({bbox});
  relation["aeroway"="aerodrome"]({bbox});
  way["military"]({bbox});
);
out geom;
"""
NON_RESIDENTIAL_LANDUSE = "industrial|military|railway|quarry|landfill"

# Parks and water bodies, with their tags so lakes can be told apart from rivers and drains.
OPEN_SPACE_QUERY = """
[out:json][timeout:300];
(
  way["leisure"~"^({leisure})$"]({bbox});
  relation["leisure"~"^({leisure})$"]({bbox});
  way["natural"="water"]({bbox});
  relation["natural"="water"]({bbox});
);
out geom;
"""
PARK_LEISURE = "park|garden|golf_course|nature_reserve"

# Anything mapped with a six-digit PIN code; used to work out where each PIN code is.
POSTCODES_QUERY = """
[out:json][timeout:300];
nwr["addr:postcode"~"^[1-9][0-9]{{5}}$"]({bbox});
out center tags;
"""

Elements = list[dict[str, Any]]


def run(query: str) -> Elements:
    """Run one Overpass query, trying each mirror in turn so one busy server does not stop the job."""
    errors: list[str] = []
    for attempt, endpoint in enumerate(ENDPOINTS * RETRY_ROUNDS):
        try:
            response = requests.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT_S,
            )
            response.raise_for_status()
            return response.json()["elements"]
        except (requests.RequestException, ValueError) as error:
            errors.append(f"{endpoint}: {error}")
            logger.warning("overpass attempt %d failed: %s", attempt + 1, error)
            time.sleep(RETRY_WAIT_S * (1 + attempt // len(ENDPOINTS)))
    raise RuntimeError("all Overpass mirrors failed: " + "; ".join(errors))


def overpass_bbox(west: float, south: float, east: float, north: float) -> str:
    """Overpass wants south,west,north,east."""
    return f"{south},{west},{north},{east}"


def tiles(city: City, per_side: int) -> list[tuple[float, float, float, float]]:
    """Split the city box into a grid so each street download stays small enough to finish."""
    width = (city.east - city.west) / per_side
    height = (city.north - city.south) / per_side
    return [
        (
            city.west + col * width,
            city.south + row * height,
            city.west + (col + 1) * width,
            city.south + (row + 1) * height,
        )
        for row in range(per_side)
        for col in range(per_side)
    ]


def fetch_streets(city: City) -> Elements:
    """All street ways and their nodes; ways that cross tile edges are kept once."""
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for tile in tiles(city, STREET_TILES_PER_SIDE):
        query = STREETS_QUERY.format(classes=STREET_CLASSES, bbox=overpass_bbox(*tile))
        elements = run(query)
        logger.info("street tile %s: %d elements", tile, len(elements))
        seen.update(((el["type"], el["id"]), el) for el in elements)
    return list(seen.values())


def fetch_pois(city: City) -> Elements:
    """Stations, hospitals, colleges, offices and named places."""
    return run(POIS_QUERY.format(bbox=overpass_bbox(*city.bbox)))


def fetch_landuse(city: City) -> Elements:
    """Industrial, military, railway and airport land, used to flag non-residential cells."""
    return run(LANDUSE_QUERY.format(kinds=NON_RESIDENTIAL_LANDUSE, bbox=overpass_bbox(*city.bbox)))


def fetch_open_space(city: City) -> Elements:
    """Parks, gardens and water bodies as outlines."""
    return run(OPEN_SPACE_QUERY.format(leisure=PARK_LEISURE, bbox=overpass_bbox(*city.bbox)))


def fetch_civic(city: City) -> Elements:
    """Police stations, traffic signals, cameras and toll booths."""
    return run(CIVIC_QUERY.format(bbox=overpass_bbox(*city.bbox)))


def fetch_upcoming(city: City) -> Elements:
    """Railway lines and roads under construction or proposed, as outlines."""
    return run(UPCOMING_QUERY.format(bbox=overpass_bbox(*city.bbox)))


def fetch_boundaries(city: City) -> Elements:
    """District and taluk boundaries, as outlines."""
    return run(BOUNDARIES_QUERY.format(bbox=overpass_bbox(*city.bbox)))


def fetch_postcodes(city: City) -> Elements:
    """Mapped addresses that carry a PIN code."""
    return run(POSTCODES_QUERY.format(bbox=overpass_bbox(*city.bbox)))


def save(elements: Elements, path: Path) -> None:
    """Write elements as gzipped JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(elements, handle)


def load(path: Path) -> Elements:
    """Read elements written by save."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)
