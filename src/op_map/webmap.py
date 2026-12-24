"""Write the scored hexagons as one self-contained interactive map page."""

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import pandas as pd

from .cities import OUT_ROOT, City
from .score import GROUPS, NEUTRAL_GROUPS, SIGNALS
from .value import EXPECTED_PREFIX, TARGETS

TEMPLATE = "webmap.html"
# The page's stylesheet and script live in their own files and are folded into
# the one HTML file, so the map still opens straight off disk.
INLINED = {"__STYLE__": "webmap.css", "__SCRIPT__": "webmap.js"}
# A named locality is ranked only when at least this many scored hexagons sit nearest to it.
MIN_LOCALITY_CELLS = 4
# Area names shown for a pinned hexagon, with the heading each goes under.
LABELS: dict[str, str] = {
    "ward": "Ward",
    "constituency": "Assembly constituency",
    "taluk": "Taluk",
    "district": "District",
    "police_station": "Police station",
}
# A locality "should be expensive" when its expected home price is in the top third.
EXPENSIVE_QUANTILE = 2 / 3
HOME_PRICE, HOME_GAP = "home_price_per_sqft", "home_price_gap"
# What the underpriced table shows beside the prices, to help judge each lead.
CONTEXT_COLUMNS = (
    "crimes_per_km2",
    "crimes_per_1000",
    "road_accidents_per_km2",
    "people_per_km2",
    "metro_km",
    "upcoming_rail_km",
    "new_homes_share",
)
# Where the numbers come from. Each source is named only on the page of a city
# that has the column it feeds, so no page credits data it does not show.
SOURCES: tuple[tuple[str, str], ...] = (
    (
        "score",
        "OpenStreetMap (streets, stations, hospitals, institutions, offices, parks, lakes, localities)",
    ),
    ("plot_size_m2", "Overture Maps and Google Open Buildings footprints"),
    ("tree_cover", "Meta canopy height map"),
    ("dining_cost", "a public Swiggy restaurant listing placed by PIN code"),
    ("home_price_per_sqft", "Makaan sale listings"),
    ("rent_per_sqft", "NoBroker rent listings (2017-18)"),
    ("crimes_per_km2", "Karnataka State Police case records, 2016-24 (crime and road accidents)"),
    ("parking_fines_per_km2", "Bengaluru Traffic Police parking reports, 2023-24"),
    ("ward", "DataMeet ward outlines with 2001 census residents"),
    ("people_per_km2_alt", "Kontur population"),
    ("hospitals_nearby_alt", "Overture Places"),
    ("tree_cover_alt", "Sentinel-2 dry-season imagery"),
    ("wealth_index", "Meta Relative Wealth Index"),
    ("dining_cost_alt", "a Zomato listing"),
    ("rent_per_sqft_alt", "Magicbricks rent listings (2022)"),
)


def sources(frame: pd.DataFrame) -> str:
    """One sentence crediting the sources behind the columns this city has values for."""
    used = [name for column, name in SOURCES if column in frame and frame[column].notna().any()]
    return "Sources: " + "; ".join(used) + "."


def map_path(city: City) -> Path:
    """Where the map page for a city is written."""
    return OUT_ROOT / f"{city.key}.html"


def table_path(city: City) -> Path:
    """Where the scored hexagons are written as a spreadsheet-friendly table."""
    return OUT_ROOT / f"{city.key}_hexagons.csv"


def ranking_path(city: City) -> Path:
    """Where the ranked list of localities is written."""
    return OUT_ROOT / f"{city.key}_localities.csv"


def underpriced_path(city: City) -> Path:
    """Where the list of localities that look dearer than they are is saved."""
    return OUT_ROOT / f"{city.key}_underpriced.csv"


def label_column(names: pd.Series) -> dict[str, Any]:
    """One area name per hexagon, each distinct name written once; null where a hexagon has none."""
    distinct = sorted(set(names.dropna()))
    position = {name: index for index, name in enumerate(distinct)}
    return {"names": distinct, "of": [position.get(name) for name in names]}


def column(values: pd.Series, digits: int) -> list[float | int | None]:
    """One signal as a JSON-ready list: rounded, whole numbers as integers, gaps as null.

    JSON has no NaN, and "87.0" costs two more characters than "87" seven
    thousand times over.
    """
    rounded = values.round(digits)
    return [None if pd.isna(value) else int(value) if digits == 0 else float(value) for value in rounded]


def payload(frame: pd.DataFrame) -> dict[str, Any]:
    """Only the scored hexagons and the columns the page draws, one list per column.

    Columns rather than one record per hexagon: the signal names are written
    once instead of once per hexagon, which makes the page several times smaller.
    """
    scored = frame[frame["score"].notna()]
    present = [signal for signal in SIGNALS if signal.key in scored]
    localities = sorted(set(scored["locality"]))
    position = {name: index for index, name in enumerate(localities)}
    return {
        "signals": [signal._asdict() for signal in present],
        "groups": GROUPS,
        "cells": list(scored.index),
        "localities": localities,
        "locality_of": [position[name] for name in scored["locality"]],
        "values": {s.key: column(scored[s.key], s.digits) for s in present},
        "ranks": {s.key: column(scored[f"{s.key}_rank"], 0) for s in present},
        "labels": {
            key: {"title": title, **label_column(scored[key])}
            for key, title in LABELS.items()
            if key in scored
        },
        "neutral_groups": sorted(NEUTRAL_GROUPS),
        "expensive_quantile": EXPENSIVE_QUANTILE,
        "min_locality_cells": MIN_LOCALITY_CELLS,
        "sources": sources(scored),
    }


def template() -> str:
    """The page with its stylesheet and script folded in, data still to be filled."""
    package = files(__package__)
    page = package.joinpath(TEMPLATE).read_text(encoding="utf-8")
    for marker, name in INLINED.items():
        page = page.replace(marker, package.joinpath(name).read_text(encoding="utf-8"))
    return page


def write_map(frame: pd.DataFrame, city: City) -> Path:
    """Fill the page template with the city's data and save it."""
    title = f"{city.name} affluence signals"
    # A "</" inside inline JSON would end the script tag early.
    data = json.dumps(payload(frame), separators=(",", ":")).replace("</", "<\\/")
    page = template().replace("__TITLE__", title).replace("__PAYLOAD__", data)
    path = map_path(city)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def write_table(frame: pd.DataFrame, city: City) -> Path:
    """Save the scored hexagons with their signals, ranks and score as CSV."""
    path = table_path(city)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[frame["score"].notna()].round(3).to_csv(path)
    return path


def locality_ranking(frame: pd.DataFrame) -> pd.DataFrame:
    """Every named locality with enough hexagons, best score first, with its average signals."""
    scored = frame[frame["score"].notna() & (frame["locality"] != "")]
    columns = ["score", *(signal.key for signal in SIGNALS if signal.key in scored)]
    grouped = scored.groupby("locality")
    table = grouped[columns].mean().assign(hexagons=grouped.size())
    table = table[table["hexagons"] >= MIN_LOCALITY_CELLS].sort_values("score", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def write_ranking(frame: pd.DataFrame, city: City) -> Path:
    """Save the full locality ranking as CSV."""
    path = ranking_path(city)
    path.parent.mkdir(parents=True, exist_ok=True)
    locality_ranking(frame).round(2).to_csv(path)
    return path


def most_common(names: pd.Series) -> str:
    """The name most of a locality's hexagons carry."""
    counts = names.dropna().value_counts()
    return "" if counts.empty else str(counts.index[0])


def underpriced_localities(frame: pd.DataFrame) -> pd.DataFrame:
    """Localities whose signals point to high prices but whose listings are cheaper, biggest gap first.

    Kept: localities whose expected home price is in the city's top third and
    whose listed home price is below it. Plot and rent gaps and a few facts
    about the place sit alongside, since a gap can also mean a drawback the
    signals do not see.
    """
    scored = frame[frame["score"].notna() & (frame["locality"] != "") & frame[HOME_GAP].notna()]
    grouped = scored.groupby("locality")
    prices = [
        column for gap, price in TARGETS.items() for column in (f"{EXPECTED_PREFIX}{price}", price, gap)
    ]
    numbers = ["score", *prices, *CONTEXT_COLUMNS]
    table = grouped[[column for column in numbers if column in scored]].mean().assign(hexagons=grouped.size())
    for label in LABELS:
        if label in scored:
            table[label] = grouped[label].agg(most_common)
    table = table[table["hexagons"] >= MIN_LOCALITY_CELLS]
    expected = table[f"{EXPECTED_PREFIX}{HOME_PRICE}"]
    kept = table[(expected >= expected.quantile(EXPENSIVE_QUANTILE)) & (table[HOME_GAP] > 0)]
    gaps = [gap for gap in TARGETS if gap in kept]
    kept = kept.assign(
        prices_cheaper=(kept[gaps] > 0).sum(axis=1), prices_known=kept[gaps].notna().sum(axis=1)
    )
    kept = kept.sort_values(HOME_GAP, ascending=False)
    kept.insert(0, "rank", range(1, len(kept) + 1))
    return kept


def write_underpriced(frame: pd.DataFrame, city: City) -> Path:
    """Save the underpriced localities as CSV."""
    path = underpriced_path(city)
    path.parent.mkdir(parents=True, exist_ok=True)
    underpriced_localities(frame).round(2).to_csv(path)
    return path
