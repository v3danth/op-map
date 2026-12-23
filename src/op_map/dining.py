"""Dining-cost signal: what a meal for two costs at restaurants around each hexagon.

The restaurant listings have addresses but no coordinates, so the gazetteer
module places them before the cost is averaged.
"""

from pathlib import Path

import pandas as pd

from .access import kernel_mean
from .cities import City
from .gazetteer import POSTCODE, normalise

MIN_COST, MAX_COST = 50, 5000
# How far a restaurant's prices say something about a neighbourhood.
KERNEL_RADIUS_M = 1000
MIN_RESTAURANT_WEIGHT = 5
COST_NUMBER = r"(\d[\d,]*)"


def restaurants(path: Path, city: City) -> pd.DataFrame:
    """The city's restaurants: cost for two, PIN code if stated, and the listing's area name."""
    frame = pd.read_csv(path, usecols=["city", "cost", "address"]).dropna()
    in_city = frame["city"].str.split(",").str[-1].str.strip().isin(city.listing_names)
    frame = frame[in_city]
    cost = pd.to_numeric(
        frame["cost"].str.extract(COST_NUMBER, expand=False).str.replace(",", ""), errors="coerce"
    )
    tidy = pd.DataFrame(
        {
            "cost": cost,
            "postcode": frame["address"].str.extract(POSTCODE, expand=False),
            "area": frame["city"].str.rsplit(",", n=1).str[0].map(normalise),
        }
    )
    return tidy[tidy["cost"].between(MIN_COST, MAX_COST)].reset_index(drop=True)


def zomato_restaurants(path: Path, city: City) -> pd.DataFrame:
    """A second, smaller restaurant list in the same shape; it names the city after the area."""
    frame = pd.read_csv(path, usecols=["Area", "Full_Address", "AverageCost"]).dropna()
    frame = frame[frame["Area"].str.split(",").str[-1].str.strip().isin(city.listing_names)]
    tidy = pd.DataFrame(
        {
            "cost": pd.to_numeric(frame["AverageCost"], errors="coerce"),
            "postcode": frame["Full_Address"].str.extract(POSTCODE, expand=False),
            "area": frame["Area"].str.rsplit(",", n=1).str[0].map(normalise),
        }
    )
    return tidy[tidy["cost"].between(MIN_COST, MAX_COST)].reset_index(drop=True)


def dining_cost(centres: pd.DataFrame, located: pd.DataFrame, city: City) -> pd.Series:
    """Average cost for two near each hexagon, weighting nearer restaurants more."""
    cost = kernel_mean(
        centres, located, located["cost"].to_numpy(), city, KERNEL_RADIUS_M, MIN_RESTAURANT_WEIGHT
    )
    return pd.Series(cost, index=centres.index, name="dining_cost")
