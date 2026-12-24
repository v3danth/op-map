"""Where asking prices fall short of what the neighbourhood's signals suggest.

Each price is predicted from the street, home and access signals with a plain
linear fit. A hexagon's prediction always comes from a fit that never saw its
own part of the city, so a place cannot explain its own price.

A large gap is a lead, not a verdict: it can mean a bargain, a drawback the
signals do not see (flooding, a landfill, a disputed title), or thin listings.
"""

import h3
import numpy as np
import pandas as pd

from .score import SIGNALS

# The gap column for each listed price.
TARGETS: dict[str, str] = {
    "home_price_gap": "home_price_per_sqft",
    "land_price_gap": "land_price_per_sqft",
    "rent_gap": "rent_per_sqft",
}
PREDICTOR_GROUPS = frozenset({"plan", "homes", "access"})
# Hexagons are held out a block at a time (about 36 sq km), because listing
# prices are smoothed over a kilometre and neighbours would give the answer away.
BLOCK_RESOLUTION = 6
FOLDS = 5
MID_RANK = 50.0
# A gap is reported only when the held-out fit explains at least this share of
# the price spread; with a handful of listings the fit is noise and so is the gap.
MIN_EXPLAINED = 0.15
EXPECTED_PREFIX = "expected_"


def design(ranks: pd.DataFrame) -> np.ndarray:
    """The fit's inputs: each signal's rank, and a flag where a signal is missing."""
    keys = [s.key for s in SIGNALS if s.group in PREDICTOR_GROUPS and s.key in ranks]
    chosen = ranks[keys]
    present = chosen.fillna(MID_RANK).to_numpy() / 100
    return np.column_stack([np.ones(len(chosen)), present, chosen.isna().to_numpy().astype(float)])


def block_folds(cells: pd.Index) -> np.ndarray:
    """A fold number for each hexagon, the same for every hexagon in one block."""
    blocks = [h3.cell_to_parent(cell, BLOCK_RESOLUTION) for cell in cells]
    fold_of = {block: number % FOLDS for number, block in enumerate(sorted(set(blocks)))}
    return np.array([fold_of[block] for block in blocks])


def held_out_fit(inputs: np.ndarray, target: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Predict every row from a least-squares fit to the rows of the other folds that have a target."""
    known = ~np.isnan(target)
    predicted = np.full(len(target), np.nan)
    for fold in np.unique(folds):
        train = known & (folds != fold)
        if train.sum() <= inputs.shape[1]:
            continue
        weights, *_ = np.linalg.lstsq(inputs[train], target[train], rcond=None)
        predicted[folds == fold] = inputs[folds == fold] @ weights
    return predicted


def explained(listed: np.ndarray, predicted: np.ndarray) -> float:
    """The share of the spread in listed values the predictions account for; NaN with nothing to compare."""
    both = ~np.isnan(listed) & ~np.isnan(predicted)
    spread = ((listed[both] - listed[both].mean()) ** 2).sum() if both.any() else 0.0
    return float(1 - ((listed[both] - predicted[both]) ** 2).sum() / spread) if spread > 0 else float("nan")


def gaps(frame: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    """Per scored hexagon: the price its signals suggest, and how far below it the listings are, in %."""
    inputs, folds = design(ranks), block_folds(ranks.index)
    columns = {}
    for gap, price in TARGETS.items():
        if price not in frame:
            continue
        listed = frame.loc[ranks.index, price].to_numpy()
        expected = np.exp(held_out_fit(inputs, np.log(listed), folds))
        if not explained(np.log(listed), np.log(expected)) >= MIN_EXPLAINED:
            continue
        columns[f"{EXPECTED_PREFIX}{price}"] = expected
        columns[gap] = 100 * (1 - listed / expected)
    return pd.DataFrame(columns, index=ranks.index)


def fit_quality(frame: pd.DataFrame) -> dict[str, float]:
    """For each price, the share of its spread (on a log scale) the held-out predictions explain."""
    quality = {}
    for price in TARGETS.values():
        expected = f"{EXPECTED_PREFIX}{price}"
        if expected not in frame:
            continue
        quality[price] = explained(np.log(frame[price].to_numpy()), np.log(frame[expected].to_numpy()))
    return quality
