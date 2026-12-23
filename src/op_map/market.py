"""Market prices around each hexagon, from public property listings.

These are what the visual signals are meant to predict, so they are shown
beside the score and kept out of it by default.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .access import kernel_mean
from .cities import City
from .gazetteer import normalise

# How far a listing's price says something about a neighbourhood.
KERNEL_RADIUS_M = 1000
MIN_LISTING_WEIGHT = 5
# Listings outside the middle of the city's range are mostly typing mistakes.
TRIM_QUANTILE = 0.01
SALE_COLUMNS = ["City_name", "Latitude", "Longitude", "Price_num", "Size_num", "is_plot", "Property_status"]
UNDER_CONSTRUCTION = "Under Construction"
RENT_COLUMNS = ["latitude", "longitude", "rent", "property_size"]
NAMED_RENT_COLUMNS = ["City", "Area Locality", "Rent", "Size"]


def in_city(frame: pd.DataFrame, city: City) -> pd.Series:
    """Rows whose position falls inside the city's box."""
    return frame["lat"].between(city.south, city.north) & frame["lng"].between(city.west, city.east)


def trimmed(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop listings with a missing or extreme price per square foot."""
    rate = frame["per_sqft"].replace([np.inf, -np.inf], np.nan)
    low, high = rate.quantile([TRIM_QUANTILE, 1 - TRIM_QUANTILE])
    return frame[rate.between(low, high)].reset_index(drop=True)


def sales(path: Path, city: City) -> pd.DataFrame:
    """Homes and plots for sale with a position: asking price per square foot."""
    raw = pd.read_csv(path, usecols=SALE_COLUMNS)
    raw = raw[raw["City_name"].isin(city.listing_names)]
    frame = pd.DataFrame(
        {
            "lat": raw["Latitude"],
            "lng": raw["Longitude"],
            "per_sqft": raw["Price_num"] / raw["Size_num"],
            "is_plot": raw["is_plot"].astype(bool),
            "under_construction": raw["Property_status"] == UNDER_CONSTRUCTION,
        }
    )
    frame = frame[in_city(frame, city)]
    return pd.concat([trimmed(part) for _, part in frame.groupby("is_plot")], ignore_index=True)


def rents(path: Path, city: City) -> pd.DataFrame:
    """Homes to let with a position: monthly rent per square foot."""
    raw = pd.read_csv(path, usecols=RENT_COLUMNS)
    frame = pd.DataFrame(
        {"lat": raw["latitude"], "lng": raw["longitude"], "per_sqft": raw["rent"] / raw["property_size"]}
    )
    return trimmed(frame[in_city(frame, city)])


def named_rents(path: Path, city: City) -> pd.DataFrame:
    """Homes to let known only by locality name: monthly rent per square foot and the name."""
    raw = pd.read_csv(path, usecols=NAMED_RENT_COLUMNS)
    raw = raw[raw["City"].isin(city.listing_names)]
    frame = pd.DataFrame(
        {"per_sqft": raw["Rent"] / raw["Size"], "area": raw["Area Locality"].map(normalise), "postcode": None}
    )
    return trimmed(frame)


def price_near(centres: pd.DataFrame, listings: pd.DataFrame, city: City) -> np.ndarray:
    """Typical price per square foot around each hexagon.

    Averaged on a log scale so that one mansion does not lift a whole neighbourhood.
    """
    logs = np.log(listings["per_sqft"].to_numpy())
    return np.exp(kernel_mean(centres, listings, logs, city, KERNEL_RADIUS_M, MIN_LISTING_WEIGHT))


def share_under_construction(centres: pd.DataFrame, homes: pd.DataFrame, city: City) -> np.ndarray:
    """Percent of the homes for sale around each hexagon that are not built yet: where builders are active."""
    unbuilt = homes["under_construction"].to_numpy().astype(float)
    return 100 * kernel_mean(centres, homes, unbuilt, city, KERNEL_RADIUS_M, MIN_LISTING_WEIGHT)
