"""Command line: download a city's data, score it, and write its map."""

import argparse
import logging
from collections.abc import Callable, Sequence

import pandas as pd

from . import build, fetch, webmap
from .cities import CITIES, City, city

logger = logging.getLogger(__name__)

EXAMPLES = """examples:
  op-map fetch bangalore    download streets, buildings, imagery and restaurants
  op-map fetch-core delhi   the same without the slow tree-height tiles
  op-map build bangalore    compute the signals and the score
  op-map map bangalore      write the interactive map page
  op-map all bangalore      do all three in order
"""


def run_fetch(place: City) -> None:
    fetch.fetch_all(place)


def run_fetch_core(place: City) -> None:
    fetch.fetch_core(place)


def run_build(place: City) -> None:
    build.score_city(place)


def run_map(place: City) -> None:
    cells = pd.read_parquet(build.cells_path(place))
    writers = (webmap.write_map, webmap.write_table, webmap.write_ranking, webmap.write_underpriced)
    for path in (write(cells, place) for write in writers):
        logger.info("wrote %s", path)


def run_all(place: City) -> None:
    for step in (run_fetch, run_build, run_map):
        step(place)


COMMANDS: dict[str, tuple[Callable[[City], None], str]] = {
    "fetch": (run_fetch, "download the raw data for a city"),
    "fetch-core": (run_fetch_core, "download all but the slow tree-height tiles, enough to build a city"),
    "build": (run_build, "compute signals and scores from the raw data"),
    "map": (run_map, "write the interactive map page and a CSV of the hexagons"),
    "all": (run_all, "fetch, build and map"),
}


def parser() -> argparse.ArgumentParser:
    """Sub-commands and city choices both come from their tables, so help never goes stale."""
    top = argparse.ArgumentParser(
        prog="op-map",
        description="Map neighbourhood affluence signals from street layout, buildings and imagery.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = top.add_subparsers(dest="command")
    for name, (_, summary) in COMMANDS.items():
        commands.add_parser(name, help=summary).add_argument("city", choices=tuple(CITIES))
    return top


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the process exit code."""
    top = parser()
    args = top.parse_args(argv)
    if args.command is None:
        top.print_help()
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    COMMANDS[args.command][0](city(args.city))
    return 0
