"""Checks on the pure pieces: street measures, smoothing, scoring, tiles and text matching."""

import shutil
import subprocess
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from op_map import (
    access,
    admin,
    canopy_height,
    civic,
    cli,
    crime,
    gazetteer,
    grid,
    market,
    open_space,
    partial,
    places,
    population,
    records,
    score,
    streets,
    upcoming,
    value,
    webmap,
)
from op_map.cities import CITIES, city

ORIGIN_LAT, ORIGIN_LNG = 12.97, 77.59
STEP = 0.001


def way(way_id: int, refs: list[int], highway: str = "residential") -> dict:
    return {"type": "way", "id": way_id, "nodes": refs, "tags": {"highway": highway}}


def node(node_id: int, row: int, col: int) -> dict:
    return {"type": "node", "id": node_id, "lat": ORIGIN_LAT + row * STEP, "lon": ORIGIN_LNG + col * STEP}


@pytest.fixture
def plus_shaped_streets() -> list[dict]:
    """Two streets crossing at node 5: one crossroads, with a T-junction added at node 6."""
    nodes = [
        node(2, 1, 0),
        node(4, 0, -1),
        node(5, 0, 0),
        node(6, 0, 1),
        node(7, 0, 2),
        node(8, -1, 0),
        node(9, 1, 1),
    ]
    return [*nodes, way(100, [4, 5, 6, 7]), way(101, [2, 5, 8]), way(102, [6, 9])]


def test_crossing_streets_make_one_crossroads(plus_shaped_streets: list[dict]) -> None:
    totals = streets.junction_sums(streets.segments(plus_shaped_streets)).sum()
    assert totals["junctions"] == 2
    assert totals["crossroads"] == 1


def test_right_angle_streets_are_fully_aligned(plus_shaped_streets: list[dict]) -> None:
    totals = streets.alignment_sums(streets.segments(plus_shaped_streets)).sum()
    alignment = np.hypot(totals["grid_cos"], totals["grid_sin"]) / totals["street_m"]
    assert alignment == pytest.approx(1.0, abs=1e-3)


def test_diagonal_street_cancels_alignment() -> None:
    elements = [node(1, 0, 0), node(2, 0, 1), node(3, 1, 0), node(4, 1, 1), way(1, [1, 2]), way(2, [3, 4])]
    straight = streets.alignment_sums(streets.segments(elements)).sum()
    elements_mixed = [node(1, 0, 0), node(2, 0, 1), node(4, 1, 1), way(1, [1, 2]), way(2, [1, 4])]
    mixed = streets.alignment_sums(streets.segments(elements_mixed)).sum()
    aligned = lambda t: np.hypot(t["grid_cos"], t["grid_sin"]) / t["street_m"]  # noqa: E731
    assert aligned(mixed) < 0.3 < aligned(straight)


def test_sample_points_lie_on_local_streets_only() -> None:
    elements = [node(1, 0, 0), node(2, 0, 1), node(3, 1, 0), way(1, [1, 2]), way(2, [1, 3], "primary")]
    seg = streets.segments(elements)
    samples = streets.sample_points(seg, seg.is_local)
    assert len(samples.lat) == round(
        STEP * 111_000 * np.cos(np.radians(ORIGIN_LAT)) / streets.SAMPLE_SPACING_M
    )
    assert np.allclose(samples.lat, ORIGIN_LAT)
    assert np.allclose(np.hypot(samples.east, samples.north), 1.0)


def test_main_roads_are_told_apart_from_local_streets() -> None:
    elements = [node(1, 0, 0), node(2, 0, 1), node(3, 1, 0), way(1, [1, 2]), way(2, [1, 3], "trunk_link")]
    seg = streets.segments(elements)
    assert seg.is_main.tolist() == [False, True]
    assert seg.is_local.tolist() == [True, False]


def wiggle(points: list[tuple[int, int]]) -> float:
    """Total wiggle of one street drawn through the given (row, col) grid points."""
    nodes = [node(index, row, col) for index, (row, col) in enumerate(points)]
    return streets.wiggle_sums(streets.segments([*nodes, way(1, list(range(len(points))))]))[
        "wiggle_deg"
    ].sum()


@pytest.mark.parametrize(
    ("shape", "points"),
    [
        ("straight", [(0, 0), (0, 1), (0, 2)]),
        ("clean corner", [(0, 0), (0, 1), (1, 1)]),
        ("steady curve", [(0, 0), (0, 1), (1, 2), (2, 2)]),
    ],
)
def test_planned_shapes_have_no_wiggle(shape: str, points: list[tuple[int, int]]) -> None:
    assert wiggle(points) == pytest.approx(0, abs=1e-6), shape


def test_a_zig_zag_counts_every_degree_it_turns() -> None:
    assert wiggle([(0, 0), (0, 1), (1, 2), (1, 3)]) == pytest.approx(90, abs=3)


def test_a_turn_between_two_ways_is_not_wiggle() -> None:
    corner = [node(1, 0, 0), node(2, 0, 1), node(3, 1, 1), way(1, [1, 2]), way(2, [2, 3])]
    assert streets.wiggle_sums(streets.segments(corner))["wiggle_deg"].sum() == 0


def test_only_north_south_and_east_west_streets_count_as_cardinal() -> None:
    elements = [node(1, 0, 0), node(2, 0, 1), node(3, 1, 0), node(4, 1, 1), way(1, [1, 2]), way(2, [1, 3])]
    square = streets.alignment_sums(streets.segments(elements)).sum()
    assert square["cardinal_m"] == pytest.approx(square["street_m"])
    diagonal = streets.alignment_sums(streets.segments([*elements[:4], way(3, [1, 4])])).sum()
    assert diagonal["cardinal_m"] == 0


def test_kernel_mean_weights_nearer_points_more_and_leaves_gaps() -> None:
    bangalore = city("bangalore")
    centres = pd.DataFrame({"lat": [12.97, 12.97, 13.10], "lng": [77.59, 77.60, 77.59]})
    points = pd.DataFrame({"lat": [12.97, 12.97], "lng": [77.59, 77.60]})
    mean = access.kernel_mean(centres, points, np.array([100.0, 200.0]), bangalore, 1000, 0.5)
    assert 100 < mean[0] < 150 < mean[1] < 200
    assert np.isnan(mean[2])


def test_prices_are_averaged_on_a_log_scale() -> None:
    centres = pd.DataFrame({"lat": [12.97], "lng": [77.59]})
    listings = pd.DataFrame({"lat": [12.97, 12.97], "lng": [77.59, 77.59], "per_sqft": [1000.0, 100000.0]})
    assert market.price_near(centres, listings.loc[[0, 1, 0, 1, 0, 1]], city("bangalore"))[
        0
    ] == pytest.approx(10000)


def test_a_repeated_advert_counts_as_one_place() -> None:
    adverts = pd.DataFrame({"lat": [12.93] * 12, "lng": [77.61] * 12, "per_sqft": [1400.0] * 12})
    others = pd.DataFrame({"lat": [12.94, 12.95], "lng": [77.61, 77.61], "per_sqft": [20000.0, 30000.0]})
    placed = market.one_per_place(pd.concat([adverts, others], ignore_index=True))
    assert sorted(placed["per_sqft"]) == [1400, 20000, 30000]


def test_extreme_listing_prices_are_trimmed() -> None:
    frame = pd.DataFrame({"per_sqft": [*np.linspace(5000, 6000, 200), 1.0, 9e9, np.inf]})
    kept = market.trimmed(frame)["per_sqft"]
    assert kept.min() >= 5000
    assert kept.max() <= 6000


def test_canopy_tile_over_bengaluru() -> None:
    assert canopy_height.tiles(city("bangalore")) == ["123303312"]


@pytest.mark.parametrize(
    ("tags", "kind"),
    [
        ({"leisure": "park"}, "park"),
        ({"natural": "water", "water": "lake"}, "lake"),
        ({"natural": "water"}, "lake"),
        ({"natural": "water", "water": "drain"}, None),
        ({"leisure": "pitch"}, None),
    ],
)
def test_open_space_kinds(tags: dict[str, str], kind: str | None) -> None:
    assert next((name for name, test in open_space.KINDS.items() if test(tags)), None) == kind


def test_every_signal_sits_under_a_known_heading() -> None:
    assert {signal.group for signal in score.SIGNALS} <= set(score.GROUPS)


def test_neighbourhood_sum_adds_the_ring() -> None:
    cells = grid.city_cells(city("bangalore"))[:400]
    ones = pd.DataFrame({"count": 1.0}, index=cells)
    totals = grid.neighbourhood_sum(ones, cells, rings=1)["count"]
    assert totals.max() == 7
    assert totals.min() >= 1


def test_percentiles_point_the_same_way_for_every_signal() -> None:
    frame = pd.DataFrame({signal.key: [1.0, 2.0, 3.0] for signal in score.SIGNALS})
    ranks = score.percentiles(frame)
    for signal in score.SIGNALS:
        richest = ranks[signal.key].idxmax()
        assert richest == (2 if signal.higher_is_richer else 0), signal.key


def test_tree_cover_is_scored_from_height_and_greenness_only_cross_checks() -> None:
    signal = {s.key: s for s in score.SIGNALS}
    assert signal["tree_cover"].weight > 0
    assert signal["tree_cover_alt"].weight == 0
    needed = ["crossroads", "junctions", "grid_cos", "grid_sin", "street_m", "wiggle_deg", "cardinal_m"]
    needed += ["width_m", "width_samples", "log_area", "plot_outlines", "built_m2", "buildings"]
    totals = pd.DataFrame({name: [1000.0] for name in needed}).assign(
        window_cells=7.0, canopy_px=900.0, lived_px=1000.0, tall_px=200.0, height_px=1000.0
    )
    values = score.signals(totals).iloc[0]
    assert values["tree_cover"] == pytest.approx(20)
    assert values["tree_cover_alt"] == pytest.approx(90)
    assert "tree_cover" not in score.signals(totals.drop(columns=["tall_px", "height_px"]))


def test_composite_skips_missing_signals() -> None:
    ranks = pd.DataFrame({"a": [80.0, 40.0], "b": [np.nan, 100.0]})
    result = score.composite(ranks, {"a": 1.0, "b": 3.0})
    assert result.tolist() == [80.0, 85.0]


def test_default_weights_cover_every_signal() -> None:
    assert set(score.default_weights()) == set(score.SIGNAL_KEYS)


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("J.P. Nagar", "jp nagar"),
        ("HSR  Layout,", "hsr layout"),
        ("Kammanahalli/Kalyan Nagar", "kammanahalli kalyan nagar"),
    ],
)
def test_normalise(raw: str, clean: str) -> None:
    assert gazetteer.normalise(raw) == clean


def test_restaurants_are_placed_by_pin_code_then_area() -> None:
    frame = pd.DataFrame(
        {"cost": [300.0, 200.0, 100.0], "postcode": ["560034", None, None], "area": ["btm", "hsr", "nowhere"]}
    )
    placed = gazetteer.locate(
        frame, {"560034": (12.93, 77.62)}, {"hsr": (12.91, 77.64), "hsr layout": (12.91, 77.64)}
    )
    assert placed["cost"].tolist() == [300.0, 200.0]
    assert placed["lat"].tolist() == [12.93, 12.91]


@pytest.mark.parametrize(
    ("tags", "kind"),
    [
        ({"railway": "station", "station": "subway"}, "metro"),
        ({"railway": "station", "network": "Namma Metro"}, "metro"),
        ({"railway": "station"}, "railway"),
        ({"amenity": "hospital"}, "hospital"),
        ({"amenity": "college"}, "institution"),
        ({"office": "company"}, "office"),
        ({"building": "office"}, "office"),
        ({"place": "suburb", "name": "Jayanagar"}, "place"),
        ({"amenity": "cafe"}, None),
    ],
)
def test_kind_of(tags: dict[str, str], kind: str | None) -> None:
    assert places.kind_of(tags) == kind


def test_locality_ranking_orders_by_score_and_drops_small_or_unnamed_groups() -> None:
    few = webmap.MIN_LOCALITY_CELLS - 1
    frame = pd.DataFrame(
        {
            "locality": ["Low"] * 4 + ["High"] * 4 + ["Tiny"] * few + [""] * 4 + ["High"],
            "score": [20.0] * 4 + [80.0] * 4 + [99.0] * few + [50.0] * 4 + [np.nan],
        }
    )
    table = webmap.locality_ranking(frame)
    assert table.index.tolist() == ["High", "Low"]
    assert table["rank"].tolist() == [1, 2]
    assert table["hexagons"].tolist() == [4, 4]


def test_page_data_is_one_compact_list_per_column() -> None:
    signal = score.SIGNALS[0]
    frame = pd.DataFrame(
        {
            "locality": ["B", "A", "B"],
            "score": [50.0, 60.0, np.nan],
            signal.key: [12.34, np.nan, 5.0],
            f"{signal.key}_rank": [80.0, np.nan, 10.0],
        },
        index=["cell1", "cell2", "cell3"],
    )
    data = webmap.payload(frame)
    assert data["cells"] == ["cell1", "cell2"]
    assert [data["localities"][i] for i in data["locality_of"]] == ["B", "A"]
    assert data["values"][signal.key] == [round(12.34, signal.digits), None]
    assert data["ranks"][signal.key] == [80, None]
    assert all(isinstance(rank, int) for rank in data["ranks"][signal.key] if rank is not None)


def test_page_template_folds_in_its_stylesheet_and_script() -> None:
    page = webmap.template()
    assert not [marker for marker in webmap.INLINED if marker in page]
    assert "__PAYLOAD__" in page
    assert "__TITLE__" in page


@pytest.mark.parametrize(
    "script", [Path(webmap.__file__).with_name("webmap.js"), *Path("tools").glob("*.js")]
)
def test_page_scripts_parse(script: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    checked = subprocess.run([node, "--check", str(script)], capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stderr


def test_a_finished_download_is_moved_into_place(tmp_path: Path) -> None:
    target = tmp_path / "data.csv"
    with partial.completed(target) as part:
        part.write_text("rows")
        assert not target.exists()
    assert target.read_text() == "rows"
    assert list(tmp_path.iterdir()) == [target]


def test_an_interrupted_download_leaves_nothing_behind(tmp_path: Path) -> None:
    target = tmp_path / "data.csv"
    with pytest.raises(ConnectionError), partial.completed(target) as part:
        part.write_text("half")
        raise ConnectionError("dropped")
    assert list(tmp_path.iterdir()) == []


def test_unknown_city_names_the_choices() -> None:
    with pytest.raises(ValueError, match="bangalore"):
        city("atlantis")


def test_cli_without_a_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    printed = capsys.readouterr().out
    assert all(name in printed for name in cli.COMMANDS)
    assert "bangalore" in CITIES


def records_at(positions: list[tuple[float, float]], **columns: list) -> pd.DataFrame:
    return pd.DataFrame({"lat": [p[0] for p in positions], "lng": [p[1] for p in positions], **columns})


def test_records_piled_on_one_position_are_dropped() -> None:
    pile = [(ORIGIN_LAT, ORIGIN_LNG)] * (records.MAX_RECORDS_AT_ONE_POINT + 1)
    spread = [(ORIGIN_LAT + STEP * n, ORIGIN_LNG) for n in range(1, 4)]
    kept = records.without_stand_ins(records_at(pile + spread))
    assert len(kept) == len(spread)


def test_records_outside_the_city_box_are_left_out() -> None:
    place = city("bangalore")
    here = [(ORIGIN_LAT, ORIGIN_LNG)] * records.MIN_RECORDS_FOR_A_CITY
    assert len(records.inside(records_at([*here, (28.6, 77.2)]), place)) == len(here)


def test_listings_pinned_to_the_city_centre_are_left_out() -> None:
    for place in CITIES.values():
        lat, lng = place.stand_in_points[0]
        listings = records_at([(lat, lng), (lat + 0.01, lng)])
        assert market.in_city(listings, place).tolist() == [False, True], place.key


def test_a_few_stray_records_do_not_count_as_covering_a_city() -> None:
    strays = records_at([(ORIGIN_LAT, ORIGIN_LNG)] * (records.MIN_RECORDS_FOR_A_CITY - 1))
    assert records.inside(strays, city("bangalore")).empty


def test_a_price_the_signals_cannot_explain_gets_no_gap() -> None:
    frame, ranks = priced_frame()
    noise = np.random.default_rng(1).uniform(1000, 9000, len(frame))
    assert value.gaps(frame.assign(home_price_per_sqft=noise), ranks).empty


@pytest.mark.parametrize("kind", list(crime.KINDS))
def test_each_kind_of_case_is_counted_from_its_own_offences(kind: str) -> None:
    offences = sorted(crime.KINDS[kind])
    rows = records_at([(ORIGIN_LAT, ORIGIN_LNG)] * len(offences), offence=offences)
    counts = crime.cell_counts(rows)
    assert counts[kind].sum() == len(offences)


def test_crime_counts_are_absent_for_a_city_without_records() -> None:
    assert crime.cell_counts(records_at([], offence=[])).empty


def test_a_hexagon_takes_the_station_most_nearby_cases_name() -> None:
    place = city("bangalore")
    near = [(ORIGIN_LAT + STEP * n / 100, ORIGIN_LNG) for n in range(3)]
    far = [(ORIGIN_LAT + 0.2, ORIGIN_LNG)] * 3
    stations = ["Ashoknagar PS", "Ashoknagar PS", "Halasur Traffic PS", *["Peenya PS"] * 3]
    rows = records_at(near + far, station=stations, district=["Bengaluru City"] * 6)
    centres = pd.DataFrame({"lat": [ORIGIN_LAT], "lng": [ORIGIN_LNG]}, index=["here"])
    found = crime.stations(rows[rows["station"] != "Peenya PS"], centres, place)
    assert found.loc["here"].tolist() == ["Ashoknagar", "Bengaluru City"]


@pytest.mark.parametrize(
    ("tags", "kind"),
    [
        ({"amenity": "police"}, "police"),
        ({"highway": "traffic_signals"}, "signal"),
        ({"highway": "speed_camera"}, "camera"),
        ({"man_made": "surveillance", "surveillance": "traffic"}, "camera"),
        ({"man_made": "surveillance", "surveillance": "indoor"}, None),
        ({"barrier": "toll_booth"}, "toll"),
        ({"amenity": "cafe"}, None),
    ],
)
def test_civic_kinds(tags: dict[str, str], kind: str | None) -> None:
    assert places.kind_of(tags, civic.KINDS) == kind


@pytest.mark.parametrize(
    ("tags", "kind"),
    [
        ({"railway": "construction", "construction": "subway"}, "upcoming_rail"),
        ({"railway": "proposed", "proposed": "rail"}, "upcoming_rail"),
        ({"construction:railway": "subway"}, "upcoming_rail"),
        ({"highway": "construction", "construction": "trunk_link"}, "upcoming_road"),
        ({"highway": "proposed", "proposed": "residential"}, None),
        ({"railway": "subway"}, None),
    ],
)
def test_only_unopened_lines_and_big_roads_count_as_upcoming(tags: dict[str, str], kind: str | None) -> None:
    assert places.kind_of(tags, upcoming.KINDS) == kind


def test_ward_residents_are_shared_out_by_roof_area() -> None:
    facts = pd.DataFrame(
        {"ward": ["A", "A", "B", None], "ward_people": [300.0, 300.0, 50.0, np.nan]}, index=list("wxyz")
    )
    people = admin.spread_people(facts, pd.Series([100.0, 200.0, 10.0, 40.0], index=list("wxyz")))
    assert people.loc[["w", "x", "y"]].tolist() == pytest.approx([100.0, 200.0, 50.0])
    assert np.isnan(people.loc["z"])


def test_a_hexagon_reads_the_density_of_the_larger_hexagon_around_it(tmp_path: Path) -> None:
    cell = grid.cells_of([ORIGIN_LAT], [ORIGIN_LNG])[0]
    parent = h3.cell_to_parent(cell, population.KONTUR_RESOLUTION)
    path = tmp_path / "people.parquet"
    pd.DataFrame({"h3": [parent], "population": [1000.0]}).to_parquet(path)
    density = population.density(pd.Index([cell]), path)
    assert density.iloc[0] == pytest.approx(1000 / h3.cell_area(parent, unit="km^2"))


def priced_frame(count: int = 600) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hexagons across the city whose home price follows one signal exactly, except one cheap hexagon."""
    place = city("bangalore")
    random = np.random.default_rng(0)
    lats = random.uniform(place.south, place.north, count)
    lngs = random.uniform(place.west, place.east, count)
    cells = pd.Index(list(dict.fromkeys(grid.cells_of(lats, lngs))))
    key = next(s.key for s in score.SIGNALS if s.group in value.PREDICTOR_GROUPS)
    ranks = pd.DataFrame({key: random.uniform(0, 100, len(cells))}, index=cells)
    price = np.exp(8 + ranks[key] / 100)
    price.iloc[0] *= 0.5
    return pd.DataFrame({"home_price_per_sqft": price}, index=cells), ranks


def test_price_gap_is_zero_where_price_follows_the_signals_and_large_where_it_falls_short() -> None:
    frame, ranks = priced_frame()
    gaps = value.gaps(frame, ranks)
    assert gaps["home_price_gap"].iloc[0] == pytest.approx(50, abs=1)
    assert gaps["home_price_gap"].iloc[1:].abs().max() < 1
    assert "rent_gap" not in gaps


def test_a_hexagon_is_predicted_without_its_own_block() -> None:
    ranks = priced_frame()[1]
    folds = value.block_folds(ranks.index)
    blocks = pd.Series([h3.cell_to_parent(cell, value.BLOCK_RESOLUTION) for cell in ranks.index])
    assert (pd.Series(folds).groupby(blocks.to_numpy()).nunique() == 1).all()
    assert set(folds) == set(range(value.FOLDS))


def test_underpriced_list_keeps_dear_looking_localities_that_list_for_less() -> None:
    rows = []
    for locality, expected, listed in [
        ("Dear and cheap", 10000, 7000),
        ("Dear and dear", 10000, 12000),
        ("Plain A", 4000, 3000),
        ("Plain B", 4500, 4400),
        ("Plain C", 5000, 5100),
    ]:
        rows += [
            {
                "locality": locality,
                "score": 70.0,
                "expected_home_price_per_sqft": expected,
                "home_price_per_sqft": listed,
                "home_price_gap": 100 * (1 - listed / expected),
                "ward": "W",
            }
        ] * webmap.MIN_LOCALITY_CELLS
    table = webmap.underpriced_localities(pd.DataFrame(rows))
    assert list(table.index) == ["Dear and cheap"]
    assert table.loc["Dear and cheap", "prices_cheaper"] == 1
    assert table.loc["Dear and cheap", "ward"] == "W"


def test_a_page_credits_only_the_sources_its_city_has() -> None:
    frame = pd.DataFrame({"score": [50.0], "tree_cover": [12.0], "crimes_per_km2": [np.nan]})
    credited = webmap.sources(frame)
    assert "Meta canopy height map" in credited
    assert "Sentinel-2" not in credited
    assert "Police" not in credited
    assert "Makaan" not in credited
