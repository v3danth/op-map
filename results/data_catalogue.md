# Data catalogue

Everything collected for the five city maps: 89 source files, 2.4 GB, downloaded 23-24 December 2026.
The files are in `data/`, which is not on GitHub. `op-map fetch <city>` downloads them again.

## Folders

| Folder | What is in it |
|---|---|
| `data/shared/raw/` | Files covering several cities, sorted into `prices`, `restaurants`, `people` and `police` |
| `data/<city>/raw/` | Files for one city, sorted into `openstreetmap`, `buildings`, `places`, `trees` and `areas` |
| `data/<city>/derived/` | The computed table behind each map |
| `out/` | The finished maps and ranking tables (not on GitHub) |
| `results/` | Saved findings and this catalogue |

## Shared files

| Topic | File | Source | Covers | Dated | Rows | Watch out for |
|---|---|---|---|---|---|---|
| Prices | `prices/makaan_sales.csv` | Makaan, copy on Hugging Face | Homes and plots for sale, all five cities | Undated | 332,096 | Asking prices; repeated adverts and some wrong positions |
| Prices | `prices/nobroker_rent.csv` | NoBroker, copy on GitHub | Homes to rent, Bangalore only | 2017-18 | 24,997 | Old |
| Prices | `prices/magicbricks_rent.csv` | Magicbricks, copy on Hugging Face | Homes to rent, all five cities | April-July 2022 | 4,746 | Few listings; area names only, no positions |
| Restaurants | `restaurants/swiggy_restaurants.csv` | Swiggy, copy on Hugging Face | Cost for two, all five cities | Undated | 148,541 | Placed on the map by area name or PIN code |
| Restaurants | `restaurants/zomato_bangalore.csv` | Zomato, copy on Hugging Face | Cost for two, Bangalore only | Undated | 8,923 | Second opinion only |
| People | `people/kontur_population_india.parquet` | Kontur | Estimated residents, all India | 2023 | 2,086,471 | Modelled, and patchy inside cities |
| People | `people/relative_wealth_index.csv` | Meta, via the Humanitarian Data Exchange | Estimated wealth, India and Pakistan | Undated | 594,823 | Modelled and coarse; not in the score |
| Police | `police/karnataka_fir_points.parquet` | Karnataka State Police records, copy on Kaggle | Police cases with a position; used for Bangalore only | 2016 to early 2024 | 508,066 | About a third of all cases had a position; no officer names kept |
| Police | `police/bengaluru_traffic_violations.parquet` | Bengaluru Traffic Police reports, copy on Kaggle | Traffic violation reports, Bangalore only | November 2023 to April 2024 | 248,376 | Shows where police report, not all violations; no vehicle numbers kept |

## City files

Each city has all of these, except ward outlines.

| Topic | Files | Source | What it gives |
|---|---|---|---|
| Streets | `openstreetmap/streets.json.gz` | OpenStreetMap | Crossroads, straightness, main roads, highways |
| Places | `openstreetmap/pois.json.gz` | OpenStreetMap | Stations, hospitals, colleges, offices, locality names |
| Open space | `openstreetmap/open_space.json.gz` | OpenStreetMap | Parks and lakes |
| Land use | `openstreetmap/landuse.json.gz` | OpenStreetMap | Industrial, military, railway and airport land |
| Police and traffic | `openstreetmap/civic.json.gz` | OpenStreetMap | Police stations, signals, cameras, toll booths |
| Future projects | `openstreetmap/upcoming.json.gz` | OpenStreetMap | Rail and roads planned or being built |
| Areas | `openstreetmap/boundaries.json.gz`, `postcodes.json.gz` | OpenStreetMap | Districts, taluks and PIN codes |
| Buildings | `buildings/overture_buildings.parquet` | Overture Maps | Traced outlines, used for plot size |
| Buildings | `buildings/google_buildings.parquet` | Google Open Buildings | Near-complete outlines, used for street width and built-up area |
| Places | `places/overture_places.parquet` | Overture Maps | A second list of hospitals, colleges and offices |
| Trees | `trees/canopy_height_*.tif` | Meta canopy height map | Tree cover used in the score |
| Trees | `trees/ndvi_*.tif` | Sentinel-2, February-March 2026 | Greenness, a cross-check only |
| Wards | `areas/wards.geojson` | DataMeet | Bangalore only: 198 wards, with 2001 census population |

| City | Overture buildings | Google buildings | Overture places |
|---|---|---|---|
| Bangalore | 1,433,226 | 2,042,692 | 225,717 |
| Mumbai | 710,022 | 1,134,290 | 261,294 |
| Delhi | 1,859,399 | 3,627,562 | 322,653 |
| Chennai | 1,241,486 | 1,969,394 | 154,415 |
| Hyderabad | 1,522,793 | 2,206,400 | 162,049 |

## Not collected

- Measured traffic speeds, live or over a year: no free source found.
- Crime, parking fines and wards outside Bangalore.
- An open list of RERA-registered projects.
