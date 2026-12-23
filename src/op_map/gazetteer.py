"""Put listings on the map when they give a PIN code or a locality name instead of a position.

Restaurant and rent listings often carry only an address. A listing is placed
at the centre of its PIN code when it has one, and otherwise at the named
locality it is filed under.
"""

import re

import numpy as np
import pandas as pd

from .cities import City
from .overpass import Elements

MIN_PLACE_NAME_LENGTH = 4
# A PIN code is trusted only when this many mapped addresses agree on where it is.
MIN_POSTCODE_ADDRESSES = 5
# Only well-known kinds of place are used for names; when two share a name the
# more prominent kind wins.
PLACE_RANK = ("suburb", "town", "quarter", "neighbourhood")
LAYOUT_SUFFIX = " layout"
NOT_WORD = re.compile(r"[^a-z0-9]+")
POSTCODE = r"\b([1-9]\d{5})\b"

Positions = dict[str, tuple[float, float]]


def normalise(text: str) -> str:
    """Lower-case with punctuation dropped, so 'J.P. Nagar' and 'JP Nagar' compare equal."""
    return NOT_WORD.sub(" ", text.lower().replace(".", "")).strip()


def postcode_centres(elements: Elements) -> Positions:
    """Where each PIN code is: the median position of mapped addresses that carry it."""
    tagged = pd.DataFrame(
        [
            (
                el["tags"]["addr:postcode"],
                el.get("lat", el.get("center", {}).get("lat")),
                el.get("lon", el.get("center", {}).get("lon")),
            )
            for el in elements
        ],
        columns=["postcode", "lat", "lng"],
    ).dropna()
    grouped = tagged.groupby("postcode").agg(
        count=("lat", "size"), lat=("lat", "median"), lng=("lng", "median")
    )
    trusted = grouped[grouped["count"] >= MIN_POSTCODE_ADDRESSES]
    positions = zip(trusted["lat"], trusted["lng"], strict=True)
    return {str(code): position for code, position in zip(trusted.index, positions, strict=True)}


def localities(pois: pd.DataFrame, city: City) -> Positions:
    """Normalised locality name to position; 'HSR Layout' also answers to 'HSR'."""
    named = pois[(pois["kind"] == "place") & pois["place"].isin(PLACE_RANK)].copy()
    named["rank"] = named["place"].map({kind: rank for rank, kind in enumerate(PLACE_RANK)})
    named["key"] = named["name"].map(normalise)
    named = named.sort_values("rank").drop_duplicates("key")
    skip = {normalise(name) for name in (*city.listing_names, city.name)}
    lookup = {
        key: (lat, lng)
        for key, lat, lng in zip(named["key"], named["lat"], named["lng"], strict=True)
        if len(key) >= MIN_PLACE_NAME_LENGTH and key not in skip
    }
    stems = {
        key.removesuffix(LAYOUT_SUFFIX): position
        for key, position in lookup.items()
        if key.endswith(LAYOUT_SUFFIX)
    }
    return stems | lookup


def locate(frame: pd.DataFrame, postcodes: Positions, localities: Positions) -> pd.DataFrame:
    """Give each restaurant a position; those with neither a known PIN code nor a known area are dropped."""
    longest_first = sorted(localities, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, longest_first)) + r")\b")

    def position(postcode: object, area: str) -> tuple[float, float] | None:
        if postcode in postcodes:
            return postcodes[str(postcode)]
        found = pattern.search(area)
        return localities[found.group(0)] if found else None

    pairs = zip(frame["postcode"], frame["area"], strict=True)
    spots = [position(postcode, area) for postcode, area in pairs]
    placed = [spot is not None for spot in spots]
    lat_lng = np.array([spot for spot in spots if spot is not None]).reshape(-1, 2)
    return frame[placed].assign(lat=lat_lng[:, 0], lng=lat_lng[:, 1])
