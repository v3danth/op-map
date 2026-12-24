"""Turn per-hexagon totals into readable signals and one affluence score."""

from typing import NamedTuple

import h3
import numpy as np
import pandas as pd

from .grid import RESOLUTION

HEXAGON_M2 = h3.average_hexagon_area(RESOLUTION, unit="m^2")
# A hexagon is scored only if its neighbourhood is actually built up and lived in.
MIN_BUILT_SHARE = 0.08
MIN_BUILDINGS = 60
MIN_PLOT_OUTLINES = 30
MIN_JUNCTIONS = 8
MIN_STREET_M = 500
MIN_WIDTH_SAMPLES = 20
MIN_LIVED_PIXELS = 100
MIN_PEOPLE = 200
MAX_NON_RESIDENTIAL_SHARE = 0.4


class Signal(NamedTuple):
    """One measurable hint of affluence and how much it counts by default."""

    key: str
    label: str
    unit: str
    higher_is_richer: bool
    weight: float
    group: str
    digits: int
    note: str


# Headings the map page files signals under. Prices and cross-checks start at
# weight zero: they are there to judge the score, not to feed it.
GROUPS: dict[str, str] = {
    "plan": "Street plan",
    "homes": "Homes and surroundings",
    "access": "Access",
    "prices": "Market prices (not in the score)",
    "value": "Price gap (not in the score)",
    "safety": "Crime and policing (not in the score)",
    "traffic": "Traffic (not in the score)",
    "upcoming": "Upcoming projects (not in the score)",
    "area": "Area facts (not in the score)",
    "checks": "Second sources (not in the score)",
}

# Groups whose layers are facts about a place rather than hints of affluence;
# the map says which way their colours run instead of "darker looks richer".
NEUTRAL_GROUPS = frozenset({"value", "safety", "traffic", "upcoming", "area"})
# Record counts that are shown per sq km of neighbourhood.
COUNTED_PER_KM2 = (
    "property_crimes",
    "violent_crimes",
    "crimes_against_women",
    "road_accidents",
    "fatal_accidents",
    "parking_fines",
)
CRIME_COUNTS = ("property_crimes", "violent_crimes", "crimes_against_women")
M2_PER_KM2 = 1_000_000

SIGNALS: tuple[Signal, ...] = (
    Signal(
        "crossroads_share",
        "Proper crossroads",
        "% of junctions",
        True,
        1.0,
        "plan",
        0,
        "Share of junctions where four streets meet, the mark of a planned layout.",
    ),
    Signal(
        "grid_alignment",
        "Grid regularity",
        "0-1",
        True,
        0.0,
        "plan",
        2,
        "How consistently streets run at right angles to each other.",
    ),
    Signal(
        "street_wiggle",
        "Irregular streets",
        "deg of zig-zag per km",
        False,
        1.0,
        "plan",
        0,
        "Back-and-forth turning along streets. Straight streets, steady curves and circles score zero.",
    ),
    Signal(
        "cardinal_share",
        "North-south alignment",
        "% of street length",
        True,
        0.0,
        "plan",
        0,
        "Share of street length running within 10 degrees of north-south or east-west.",
    ),
    Signal(
        "street_width_m",
        "Street width",
        "m",
        True,
        1.5,
        "plan",
        1,
        "Building-to-building gap across local streets.",
    ),
    Signal(
        "plot_size_m2",
        "Plot size",
        "sq m",
        True,
        1.5,
        "homes",
        0,
        "Typical building footprint, a stand-in for plot size.",
    ),
    Signal(
        "tree_cover",
        "Tree cover",
        "% under trees",
        True,
        2.0,
        "homes",
        0,
        "Share of the ground around houses under canopy at least 3 m tall, from Meta's canopy height map.",
    ),
    Signal(
        "park_km",
        "Park distance",
        "km",
        False,
        1.0,
        "homes",
        2,
        "Distance to the edge of the nearest park or garden.",
    ),
    Signal(
        "lake_km", "Lake distance", "km", False, 0.0, "homes", 2, "Distance to the edge of the nearest lake."
    ),
    Signal(
        "dining_cost",
        "Restaurant cost",
        "Rs for two",
        True,
        1.5,
        "homes",
        0,
        "Typical cost of a meal for two at nearby restaurants.",
    ),
    Signal(
        "metro_km", "Metro distance", "km", False, 0.5, "access", 1, "Distance to the nearest metro station."
    ),
    Signal(
        "railway_km",
        "Railway distance",
        "km",
        False,
        0.25,
        "access",
        1,
        "Distance to the nearest railway station.",
    ),
    Signal(
        "main_road_km",
        "Main road distance",
        "km",
        False,
        0.25,
        "access",
        2,
        "Distance to the nearest highway or arterial road.",
    ),
    Signal(
        "hospitals_nearby",
        "Hospitals nearby",
        "within 2 km",
        True,
        0.5,
        "access",
        0,
        "Hospitals within two kilometres.",
    ),
    Signal(
        "institutions_nearby",
        "Institutions nearby",
        "within 2 km",
        True,
        0.5,
        "access",
        0,
        "Universities, colleges and research institutes within two kilometres.",
    ),
    Signal(
        "offices_nearby",
        "Offices nearby",
        "within 2 km",
        True,
        0.5,
        "access",
        0,
        "Mapped offices and office buildings within two kilometres.",
    ),
    Signal(
        "rent_per_sqft",
        "Rent",
        "Rs per sq ft a month",
        True,
        0.0,
        "prices",
        1,
        "Asking rent in NoBroker listings from 2017-18, each location counted once.",
    ),
    Signal(
        "home_price_per_sqft",
        "Home price",
        "Rs per sq ft",
        True,
        0.0,
        "prices",
        0,
        "Asking price of flats and houses in Makaan listings, each location counted once.",
    ),
    Signal(
        "land_price_per_sqft",
        "Plot price",
        "Rs per sq ft",
        True,
        0.0,
        "prices",
        0,
        "Asking price of residential plots in Makaan listings, each location counted once.",
    ),
    Signal(
        "home_price_gap",
        "Home price below expected",
        "% below expected",
        True,
        0.0,
        "value",
        0,
        "Asking prices for homes against what the other signals suggest; negative is dearer than expected.",
    ),
    Signal(
        "land_price_gap",
        "Plot price below expected",
        "% below expected",
        True,
        0.0,
        "value",
        0,
        "Asking prices for plots against what the other signals suggest; negative is dearer than expected.",
    ),
    Signal(
        "rent_gap",
        "Rent below expected",
        "% below expected",
        True,
        0.0,
        "value",
        0,
        "Asking rents against what the other signals suggest; negative is dearer than expected.",
    ),
    Signal(
        "crimes_per_km2",
        "Recorded crime",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "safety",
        0,
        "Theft, burglary, assault and crimes against women in police case records. Busy streets record more.",
    ),
    Signal(
        "property_crimes_per_km2",
        "Theft and burglary",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "safety",
        0,
        "Theft, burglary, robbery and trespass cases.",
    ),
    Signal(
        "violent_crimes_per_km2",
        "Violent crime",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "safety",
        0,
        "Hurt, murder and attempts, intimidation, kidnapping and rioting cases.",
    ),
    Signal(
        "crimes_against_women_per_km2",
        "Crimes against women",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "safety",
        1,
        "Molestation, rape, harassment and cruelty-by-husband cases.",
    ),
    Signal(
        "crimes_per_1000",
        "Recorded crime per resident",
        "cases per 1,000 residents, 2016-24",
        False,
        0.0,
        "safety",
        1,
        "Recorded crime per estimated resident; overstated where an area has grown since 2001.",
    ),
    Signal(
        "police_km",
        "Police station distance",
        "km",
        False,
        0.0,
        "safety",
        2,
        "Distance to the nearest police station mapped in OpenStreetMap.",
    ),
    Signal(
        "road_accidents_per_km2",
        "Road accidents",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "traffic",
        0,
        "Road accident cases in police records; follows heavy, fast traffic.",
    ),
    Signal(
        "fatal_accidents_per_km2",
        "Fatal road accidents",
        "cases per sq km, 2016-24",
        False,
        0.0,
        "traffic",
        1,
        "Road accident cases in which someone died.",
    ),
    Signal(
        "parking_fines_per_km2",
        "Parking violations",
        "reports per sq km, Nov 2023-Apr 2024",
        False,
        0.0,
        "traffic",
        0,
        "Wrong-parking reports upheld by Bengaluru Traffic Police; a sign of crowded kerbs.",
    ),
    Signal(
        "signals_nearby",
        "Traffic signals",
        "within 1 km",
        True,
        0.0,
        "traffic",
        0,
        "Signalled junctions mapped in OpenStreetMap; they are put where traffic is heavy.",
    ),
    Signal(
        "cameras_nearby",
        "Street cameras",
        "within 1 km",
        True,
        0.0,
        "traffic",
        0,
        "Traffic, speed and public street cameras mapped in OpenStreetMap.",
    ),
    Signal(
        "highway_km",
        "Highway distance",
        "km",
        False,
        0.0,
        "traffic",
        2,
        "Distance to the nearest national or state highway or expressway.",
    ),
    Signal(
        "toll_km",
        "Toll booth distance",
        "km",
        False,
        0.0,
        "traffic",
        1,
        "Distance to the nearest toll booth.",
    ),
    Signal(
        "upcoming_rail_km",
        "Upcoming metro or rail line",
        "km",
        False,
        0.0,
        "upcoming",
        2,
        "Nearest metro or railway line under construction or proposed. A proposal is not a promise.",
    ),
    Signal(
        "upcoming_road_km",
        "Upcoming big road",
        "km",
        False,
        0.0,
        "upcoming",
        2,
        "Distance to the nearest highway or arterial road under construction or proposed.",
    ),
    Signal(
        "new_homes_share",
        "Homes under construction",
        "% of sale listings",
        True,
        0.0,
        "upcoming",
        0,
        "Share of nearby homes for sale that are not built yet: where private builders are active.",
    ),
    Signal(
        "people_per_km2",
        "Population density",
        "residents per sq km, 2001 census",
        False,
        0.0,
        "area",
        0,
        "Each ward's 2001 census residents spread over its hexagons by residential roof area.",
    ),
    Signal(
        "wealth_index",
        "Meta wealth index",
        "index",
        True,
        0.0,
        "checks",
        2,
        "Meta's Relative Wealth Index, modelled on a 2.4 km grid.",
    ),
    Signal(
        "people_per_km2_alt",
        "Population density, Kontur",
        "residents per sq km, 2023",
        False,
        0.0,
        "checks",
        0,
        "Kontur's modelled residents on 400 m hexagons, from census counts and satellite-mapped buildings.",
    ),
    Signal(
        "tree_cover_alt",
        "Greenness, satellite",
        "% green",
        True,
        0.0,
        "checks",
        0,
        "Share of the ground around houses green in the dry season; counts lawns, crops and scrub too.",
    ),
    Signal(
        "dining_cost_alt",
        "Restaurant cost, Zomato",
        "Rs for two",
        True,
        0.0,
        "checks",
        0,
        "The same measure from a Zomato listing.",
    ),
    Signal(
        "rent_per_sqft_alt",
        "Rent, Magicbricks",
        "Rs per sq ft a month",
        True,
        0.0,
        "checks",
        1,
        "Asking rent in Magicbricks listings from 2022, placed by locality name.",
    ),
    Signal(
        "hospitals_nearby_alt",
        "Hospitals, Overture",
        "within 2 km",
        True,
        0.0,
        "checks",
        0,
        "Hospitals within two kilometres in Overture Places.",
    ),
    Signal(
        "institutions_nearby_alt",
        "Institutions, Overture",
        "within 2 km",
        True,
        0.0,
        "checks",
        0,
        "Colleges and research institutes within two kilometres in Overture Places.",
    ),
    Signal(
        "offices_nearby_alt",
        "Offices, Overture",
        "within 2 km",
        True,
        0.0,
        "checks",
        0,
        "Corporate offices within two kilometres in Overture Places.",
    ),
)
SIGNAL_KEYS = tuple(signal.key for signal in SIGNALS)


def ratio(top: pd.Series, bottom: pd.Series, minimum: float = 1.0) -> pd.Series:
    """Divide, leaving a gap where there is too little underneath to trust the answer."""
    return (top / bottom).where(bottom >= minimum)


def signals(totals: pd.DataFrame) -> pd.DataFrame:
    """Readable per-hexagon values from neighbourhood totals."""
    frame = pd.DataFrame(
        {
            "crossroads_share": 100 * ratio(totals["crossroads"], totals["junctions"], MIN_JUNCTIONS),
            "grid_alignment": ratio(
                (totals["grid_cos"] ** 2 + totals["grid_sin"] ** 2) ** 0.5, totals["street_m"], MIN_STREET_M
            ),
            "street_wiggle": ratio(totals["wiggle_deg"], totals["street_m"] / 1000, MIN_STREET_M / 1000),
            "cardinal_share": 100 * ratio(totals["cardinal_m"], totals["street_m"], MIN_STREET_M),
            "street_width_m": ratio(totals["width_m"], totals["width_samples"], MIN_WIDTH_SAMPLES),
            "plot_size_m2": np.exp(ratio(totals["log_area"], totals["plot_outlines"], MIN_PLOT_OUTLINES)),
            "tree_cover_alt": 100 * ratio(totals["canopy_px"], totals["lived_px"], MIN_LIVED_PIXELS),
            "built_share": totals["built_m2"] / (totals["window_cells"] * HEXAGON_M2),
            "buildings": totals["buildings"],
        }
    )
    # Trees are read from canopy height rather than greenness, which cannot tell a tree from a field.
    # The height map is slow to download, so a city can be scored without it; the build warns when it is.
    if "tall_px" in totals:
        frame["tree_cover"] = 100 * ratio(totals["tall_px"], totals["height_px"], MIN_LIVED_PIXELS)
    km2 = totals["window_cells"] * HEXAGON_M2 / M2_PER_KM2
    for count in COUNTED_PER_KM2:
        if count in totals:
            frame[f"{count}_per_km2"] = totals[count] / km2
    if set(CRIME_COUNTS) <= set(totals):
        frame["crimes_per_km2"] = totals[list(CRIME_COUNTS)].sum(axis=1) / km2
    if "people" in totals:
        frame["people_per_km2"] = ratio(totals["people"], km2, 0).where(totals["people"] >= MIN_PEOPLE)
    if {"crimes_per_km2", "people_per_km2"} <= set(frame):
        frame["crimes_per_1000"] = 1000 * frame["crimes_per_km2"] / frame["people_per_km2"]
    return frame


def is_scored(frame: pd.DataFrame) -> pd.Series:
    """Built-up residential hexagons; farmland, lakes, factories and cantonments are left out."""
    return (
        (frame["built_share"] >= MIN_BUILT_SHARE)
        & (frame["buildings"] >= MIN_BUILDINGS)
        & (frame["non_residential_share"] <= MAX_NON_RESIDENTIAL_SHARE)
    )


def percentiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Each signal as a 0-100 rank within the city, turned so that higher always means richer."""
    ranked = {
        signal.key: frame[signal.key].rank(pct=True, ascending=signal.higher_is_richer) * 100
        for signal in SIGNALS
        if signal.key in frame
    }
    return pd.DataFrame(ranked, index=frame.index)


def composite(ranks: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted average of the ranks; a missing signal is skipped rather than counted as zero."""
    weight = pd.Series(weights).reindex(ranks.columns).fillna(0.0)
    present = ranks.notna() * weight
    return (ranks.fillna(0.0) * weight).sum(axis=1) / present.sum(axis=1)


def default_weights() -> dict[str, float]:
    """The starting weights from the signal table."""
    return {signal.key: signal.weight for signal in SIGNALS}
