"""Police stations and roadside traffic kit from OpenStreetMap, as distances and counts.

Signals and cameras stand in for traffic that nobody publishes: they are put
where the traffic is. Coverage depends on what volunteers have mapped.
"""

import pandas as pd

from .access import count_nearby, nearest_km
from .cities import City
from .overpass import Elements
from .places import Kinds, Tags, points

CLOSE_RADIUS_M = 1000
# Cameras that watch a street, as opposed to a shop's own door.
STREET_CAMERAS = frozenset({"public", "outdoor", "traffic"})


def is_police(tags: Tags) -> bool:
    return tags.get("amenity") == "police"


def is_signal(tags: Tags) -> bool:
    return tags.get("highway") == "traffic_signals"


def is_camera(tags: Tags) -> bool:
    watches_street = tags.get("man_made") == "surveillance" and tags.get("surveillance") in STREET_CAMERAS
    return tags.get("highway") == "speed_camera" or watches_street


def is_toll(tags: Tags) -> bool:
    return tags.get("barrier") == "toll_booth"


KINDS: Kinds = {"police": is_police, "signal": is_signal, "camera": is_camera, "toll": is_toll}
NEAREST = {"police": "police_km", "toll": "toll_km"}
COUNTED = {"signal": "signals_nearby", "camera": "cameras_nearby"}


def nearness(centres: pd.DataFrame, elements: Elements, city: City) -> pd.DataFrame:
    """Per hexagon: km to the nearest police station and toll booth, and signals and cameras within a km."""
    found = points(elements, KINDS)
    columns = {}
    for kind, column in (NEAREST | COUNTED).items():
        chosen = found[found["kind"] == kind]
        if chosen.empty:
            continue
        lats, lngs = chosen["lat"].to_numpy(), chosen["lng"].to_numpy()
        columns[column] = (
            nearest_km(centres, lats, lngs, city)
            if kind in NEAREST
            else count_nearby(centres, lats, lngs, city, CLOSE_RADIUS_M)
        )
    return pd.DataFrame(columns, index=centres.index)
