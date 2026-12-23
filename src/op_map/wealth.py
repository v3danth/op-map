"""Meta's Relative Wealth Index: an independent estimate to compare the score against.

It is modelled from phone and satellite data on a grid of roughly 2.4 km, so it
is far coarser than a hexagon and says nothing about streets a block apart.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .access import centre_metres, metres
from .cities import City

# Grid points are about 2.4 km apart; a hexagon further than this from all of them has no estimate.
MAX_DISTANCE_M = 2000
EDGE_MARGIN_DEG = 0.05


def relative_wealth(centres: pd.DataFrame, path: Path, city: City) -> pd.Series:
    """The index at the grid point nearest each hexagon."""
    grid = pd.read_csv(path)
    near = grid["latitude"].between(city.south - EDGE_MARGIN_DEG, city.north + EDGE_MARGIN_DEG) & grid[
        "longitude"
    ].between(city.west - EDGE_MARGIN_DEG, city.east + EDGE_MARGIN_DEG)
    grid = grid[near]
    tree = cKDTree(metres(grid["latitude"].to_numpy(), grid["longitude"].to_numpy(), city))
    distance, index = tree.query(centre_metres(centres, city))
    value = np.where(distance <= MAX_DISTANCE_M, grid["rwi"].to_numpy()[index], np.nan)
    return pd.Series(value, index=centres.index, name="wealth_index")
