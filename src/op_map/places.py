"""Points of interest, sorted into the kinds the analysis uses.

OpenStreetMap is the main source; Overture Places (gathered by Meta, Microsoft
and others) is an independent second list of the same kinds.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from .overpass import Elements

Tags = dict[str, Any]

RAPID_TRANSIT = frozenset({"subway", "light_rail", "monorail"})
HIGHER_EDUCATION = frozenset({"university", "college", "research_institute"})
STATION = frozenset({"station", "halt"})
# Overture's category names for the kinds that can be cross-checked against OpenStreetMap.
OVERTURE_KINDS: dict[str, frozenset[str]] = {
    "hospital": frozenset({"hospital", "specialty_hospital"}),
    "institution": frozenset({"college_university", "research_institute"}),
    "office": frozenset({"corporate_or_business_office", "b2b_office_and_professional_service"}),
}
# Overture scores how sure it is that a place exists; below this many are stale or duplicates.
MIN_PLACE_CONFIDENCE = 0.5


def is_metro(tags: Tags) -> bool:
    """A metro stop, however the city's mappers tagged it."""
    return tags.get("railway") in STATION and (
        tags.get("station") in RAPID_TRANSIT
        or tags.get("subway") == "yes"
        or "metro" in tags.get("network", "").lower()
    )


def is_railway(tags: Tags) -> bool:
    """A mainline or suburban railway station."""
    return tags.get("railway") in STATION and not is_metro(tags)


def is_hospital(tags: Tags) -> bool:
    return tags.get("amenity") == "hospital"


def is_institution(tags: Tags) -> bool:
    """Universities, colleges and research institutes."""
    return tags.get("amenity") in HIGHER_EDUCATION


def is_office(tags: Tags) -> bool:
    """A workplace: anything mapped as an office, or an office building."""
    return "office" in tags or tags.get("building") == "office"


def is_named_place(tags: Tags) -> bool:
    return "place" in tags and "name" in tags


Kinds = dict[str, Callable[[Tags], bool]]

KINDS: Kinds = {
    "metro": is_metro,
    "railway": is_railway,
    "hospital": is_hospital,
    "institution": is_institution,
    "office": is_office,
    "place": is_named_place,
}


def kind_of(tags: Tags, kinds: Kinds = KINDS) -> str | None:
    """The first kind whose test the tags pass."""
    return next((kind for kind, test in kinds.items() if test(tags)), None)


def points(elements: Elements, kinds: Kinds = KINDS) -> pd.DataFrame:
    """One row per point of interest: kind, name, place rank and position."""
    rows = [
        {
            "kind": kind,
            "name": el["tags"].get("name:en") or el["tags"].get("name", ""),
            "place": el["tags"].get("place", ""),
            "lat": el.get("lat", el.get("center", {}).get("lat")),
            "lng": el.get("lon", el.get("center", {}).get("lon")),
        }
        for el in elements
        if (kind := kind_of(el.get("tags", {}), kinds)) is not None
    ]
    frame = pd.DataFrame(rows, columns=["kind", "name", "place", "lat", "lng"])
    return frame.dropna(subset=["lat", "lng"]).reset_index(drop=True)


def overture_points(path: Path) -> pd.DataFrame:
    """Hospitals, colleges and offices from Overture Places: kind and position."""
    table = pq.read_table(path, columns=["basic_category", "confidence", "bbox"]).to_pandas()
    kind_of_category = {category: kind for kind, names in OVERTURE_KINDS.items() for category in names}
    frame = pd.DataFrame(
        {
            "kind": table["basic_category"].map(kind_of_category),
            "lat": table["bbox"].map(lambda box: box["ymin"]),
            "lng": table["bbox"].map(lambda box: box["xmin"]),
        }
    )
    return frame[frame["kind"].notna() & (table["confidence"] >= MIN_PLACE_CONFIDENCE)].reset_index(drop=True)
