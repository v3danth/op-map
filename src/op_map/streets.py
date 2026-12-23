"""Street-plan signals: how often streets cross properly, how straight they run and how they line up."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from .grid import cells_of
from .overpass import Elements

EARTH_RADIUS_M = 6_371_000
# Streets people live on; their width is what separates a planned layout from a lane.
LOCAL_CLASSES = frozenset({"residential", "living_street", "unclassified", "tertiary"})
# Roads that carry through traffic rather than serve the houses on them.
MAIN_CLASSES = frozenset({"motorway", "trunk", "primary"})
# National and state highways and expressways.
HIGHWAY_CLASSES = frozenset({"motorway", "trunk"})
LINK_SUFFIX = "_link"
SAMPLE_SPACING_M = 20
# A street counts as running north-south or east-west within this many degrees.
CARDINAL_TOLERANCE_DEG = 10
CROSSROADS_DEGREE = 4
JUNCTION_DEGREE = 3


class Segments(NamedTuple):
    """Every straight piece of street between two consecutive OSM nodes."""

    start: np.ndarray
    end: np.ndarray
    way: np.ndarray
    is_local: np.ndarray
    is_main: np.ndarray
    is_highway: np.ndarray
    start_lat: np.ndarray
    start_lng: np.ndarray
    end_lat: np.ndarray
    end_lng: np.ndarray


class StreetSamples(NamedTuple):
    """Points along streets with the street's direction as a unit vector."""

    lat: np.ndarray
    lng: np.ndarray
    east: np.ndarray
    north: np.ndarray


def segments(elements: Elements) -> Segments:
    """Break street ways into node-to-node pieces with coordinates attached."""
    nodes = {el["id"]: (el["lat"], el["lon"]) for el in elements if el["type"] == "node"}
    starts: list[int] = []
    ends: list[int] = []
    ways: list[int] = []
    local: list[bool] = []
    main: list[bool] = []
    highways: list[bool] = []
    for way, el in enumerate(el for el in elements if el["type"] == "way"):
        refs = [ref for ref in el["nodes"] if ref in nodes]
        highway = el.get("tags", {}).get("highway", "")
        pieces = len(refs) - 1
        starts.extend(refs[:-1])
        ends.extend(refs[1:])
        ways.extend([way] * pieces)
        local.extend([highway in LOCAL_CLASSES] * pieces)
        main.extend([highway.removesuffix(LINK_SUFFIX) in MAIN_CLASSES] * pieces)
        highways.extend([highway.removesuffix(LINK_SUFFIX) in HIGHWAY_CLASSES] * pieces)
    start_pos = np.array([nodes[ref] for ref in starts])
    end_pos = np.array([nodes[ref] for ref in ends])
    return Segments(
        np.array(starts, dtype=np.int64),
        np.array(ends, dtype=np.int64),
        np.array(ways, dtype=np.int64),
        np.array(local, dtype=bool),
        np.array(main, dtype=bool),
        np.array(highways, dtype=bool),
        start_pos[:, 0],
        start_pos[:, 1],
        end_pos[:, 0],
        end_pos[:, 1],
    )


def offsets_m(seg: Segments) -> tuple[np.ndarray, np.ndarray]:
    """East and north extent of each segment in metres (flat-earth is fine at street scale)."""
    mid_lat = np.radians((seg.start_lat + seg.end_lat) / 2)
    east = np.radians(seg.end_lng - seg.start_lng) * np.cos(mid_lat) * EARTH_RADIUS_M
    north = np.radians(seg.end_lat - seg.start_lat) * EARTH_RADIUS_M
    return east, north


def junction_sums(seg: Segments) -> pd.DataFrame:
    """Per hexagon: junctions and how many of them are proper crossroads.

    A node's degree is the number of street pieces that meet there.
    """
    _node_ids, first_seen, degree = np.unique(
        np.concatenate([seg.start, seg.end]), return_index=True, return_counts=True
    )
    lat = np.concatenate([seg.start_lat, seg.end_lat])[first_seen]
    lng = np.concatenate([seg.start_lng, seg.end_lng])[first_seen]
    keep = degree >= JUNCTION_DEGREE
    frame = pd.DataFrame(
        {
            "cell": cells_of(lat[keep], lng[keep]),
            "junctions": 1.0,
            "crossroads": (degree[keep] >= CROSSROADS_DEGREE).astype(float),
        }
    )
    return frame.groupby("cell").sum()


def alignment_sums(seg: Segments) -> pd.DataFrame:
    """Per hexagon: street length and the pieces of a grid-alignment score.

    Multiplying a bearing by four maps north, east, south and west onto the same
    angle, so streets of a rectangular grid add up while a tangle cancels out.
    """
    east, north = offsets_m(seg)
    length = np.hypot(east, north)
    bearing = np.arctan2(north, east)
    folded = 4 * bearing
    off_axis = np.abs((np.degrees(bearing) + 45) % 90 - 45)
    frame = pd.DataFrame(
        {
            "cell": cells_of((seg.start_lat + seg.end_lat) / 2, (seg.start_lng + seg.end_lng) / 2),
            "street_m": length,
            "local_street_m": length * seg.is_local,
            "grid_cos": length * np.cos(folded),
            "grid_sin": length * np.sin(folded),
            "cardinal_m": length * (off_axis <= CARDINAL_TOLERANCE_DEG),
        }
    )
    return frame.groupby("cell").sum()


def wiggle_sums(seg: Segments) -> pd.DataFrame:
    """Per hexagon: degrees of back-and-forth turning along its streets.

    A way's turns are added up with their sign. A straight street, a steady
    curve or circle, and a single clean corner all turn one way only, so
    nothing cancels and they count as zero; a lane that zig-zags turns left
    and right, and the part that cancels is its wiggle. Each way's wiggle is
    shared among its nodes in proportion to how sharply it turns at each.
    """
    east, north = offsets_m(seg)
    bearing = np.degrees(np.arctan2(north, east))
    same_way = seg.way[1:] == seg.way[:-1]
    turn = ((bearing[1:] - bearing[:-1] + 180) % 360 - 180)[same_way]
    way = seg.way[:-1][same_way]
    ways = int(seg.way.max()) + 1 if len(seg.way) else 0
    total = np.bincount(way, weights=np.abs(turn), minlength=ways)
    net = np.abs(np.bincount(way, weights=turn, minlength=ways))
    cancelled = np.divide(total - net, total, out=np.zeros(ways), where=total > 0)
    frame = pd.DataFrame(
        {
            "cell": cells_of(seg.end_lat[:-1][same_way], seg.end_lng[:-1][same_way]),
            "wiggle_deg": np.abs(turn) * cancelled[way],
        }
    )
    return frame.groupby("cell").sum()


def sample_points(seg: Segments, chosen: np.ndarray) -> StreetSamples:
    """Points every few metres along the chosen street pieces, for measuring width and distance."""
    east, north = offsets_m(seg)
    length = np.hypot(east, north)
    use = chosen & (length > 0)
    east, north, length = east[use], north[use], length[use]
    count = np.maximum(1, np.round(length / SAMPLE_SPACING_M)).astype(int)
    owner = np.repeat(np.arange(len(count)), count)
    step = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    fraction = (step + 0.5) / count[owner]
    lat0, lat1 = seg.start_lat[use][owner], seg.end_lat[use][owner]
    lng0, lng1 = seg.start_lng[use][owner], seg.end_lng[use][owner]
    return StreetSamples(
        lat0 + fraction * (lat1 - lat0),
        lng0 + fraction * (lng1 - lng0),
        (east / length)[owner],
        (north / length)[owner],
    )
