"""Reported crime and road accidents around each hexagon, from police case records.

The source is Karnataka State Police's published list of first information
reports (FIRs), 2016 to early 2024. A case count is what was reported and
recorded with a position, not what happened: busy commercial streets and
well-run stations record more.
"""

from pathlib import Path

import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import mode

from . import records
from .access import centre_metres
from .cities import City

URL = "https://www.kaggle.com/api/v1/datasets/download/vanshangaria/fir-details-karnataka-police"
MEMBER = "FIR_Details_Data.csv"
KEPT_COLUMNS = {
    "District_Name": "district",
    "UnitName": "station",
    "CrimeGroup_Name": "offence",
    "CrimeHead_Name": "offence_detail",
    "FIR_YEAR": "year",
    "FIR_MONTH": "month",
    "VICTIM COUNT": "victims",
    "Latitude": "lat",
    "Longitude": "lng",
}
# Offence groups that say something about a street. Left out: cases that follow
# police activity rather than residents' experience (drugs, public-order acts)
# and ones with no real location (cyber crime, cheating, missing persons).
KINDS: dict[str, frozenset[str]] = {
    "property_crimes": frozenset(
        {
            "THEFT",
            "BURGLARY - NIGHT",
            "BURGLARY - DAY",
            "ROBBERY",
            "DACOITY",
            "CRIMINAL TRESPASS",
            "MISCHIEF",
            "ARSON",
        }
    ),
    "violent_crimes": frozenset(
        {
            "CASES OF HURT",
            "ATTEMPT TO MURDER",
            "MURDER",
            "CULPABLE HOMICIDE NOT AMOUNTING TO MURDER",
            "CRIMINAL INTIMIDATION",
            "KIDNAPPING AND ABDUCTION",
            "RIOTS",
            "AFFRAY",
            "ASSAULT",
            "WRONGFUL RESTRAINT/CONFINEMENT",
        }
    ),
    "crimes_against_women": frozenset(
        {
            "MOLESTATION",
            "RAPE",
            "CRIMES RELATED TO WOMEN",
            "CRUELTY BY HUSBAND",
            "DOWRY DEATHS",
            "INSULTING MODESTY OF WOMEN (EVE TEASING)",
        }
    ),
    "road_accidents": frozenset({"MOTOR VEHICLE ACCIDENTS NON-FATAL", "MOTOR VEHICLE ACCIDENTS FATAL"}),
    "fatal_accidents": frozenset({"MOTOR VEHICLE ACCIDENTS FATAL"}),
}
# Together these make the headline crime count.
CRIME_KINDS = ("property_crimes", "violent_crimes", "crimes_against_women")
STATION_SUFFIX = " PS"
SPACES = r"\s+"
# Units that cover a whole zone for one kind of case, not a neighbourhood.
SPECIALIST_UNITS = "traffic|cen crime|women|railway|rly"
# How many of the nearest cases vote on which station handles a hexagon.
STATION_VOTERS = 25


def fetch(path: Path) -> None:
    """Download the records; officers' names and service numbers are not kept."""
    rows = records.fetch_columns(URL, MEMBER, KEPT_COLUMNS)
    rows.assign(offence=rows["offence"].str.strip()).to_parquet(path, index=False)


def cases(path: Path, city: City) -> pd.DataFrame:
    """The city's cases whose position is a real one."""
    return records.without_stand_ins(records.inside(pd.read_parquet(path), city))


def cell_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """Per hexagon: cases of each kind recorded there.

    Empty for a city the records do not cover, so its crime signals are left out
    rather than shown as zero.
    """
    if rows.empty:
        return pd.DataFrame()
    counts = {
        kind: records.count_per_cell(rows[rows["offence"].isin(offences)]) for kind, offences in KINDS.items()
    }
    return pd.DataFrame(counts).fillna(0.0)


def stations(rows: pd.DataFrame, centres: pd.DataFrame, city: City) -> pd.DataFrame:
    """The local police station, and its police district, that handles each hexagon.

    Jurisdiction maps are not published in a usable form, so each hexagon takes
    the station that recorded most of the cases nearest to it.
    """
    local = rows[~rows["station"].str.contains(SPECIALIST_UNITS, case=False)]
    if local.empty:
        return pd.DataFrame(index=centres.index)
    here = pd.DataFrame({"lat": local["lat"], "lng": local["lng"]})
    voters = min(STATION_VOTERS, len(local))
    nearest = cKDTree(centre_metres(here, city)).query(centre_metres(centres, city), k=voters)[1]
    codes, names = pd.factorize(local["station"])
    winner = names[mode(codes[nearest.reshape(len(centres), voters)], axis=1).mode]
    district_of = local.drop_duplicates("station").set_index("station")["district"]
    tidy = pd.Series(winner).str.strip().str.removesuffix(STATION_SUFFIX).str.replace(SPACES, " ", regex=True)
    return pd.DataFrame(
        {"police_station": tidy.to_numpy(), "police_district": district_of.reindex(winner).to_numpy()},
        index=centres.index,
    )
