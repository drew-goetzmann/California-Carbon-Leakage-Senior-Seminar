"""Prices and other sourced constants: fuel costs (EIA-923), the carbon price (CARB),
variable O&M (EIA AEO2023), and forced-outage derates (PJM GADS class averages).

Every constant here cites where it came from, so nothing in data/calibrated/ is invented.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .eia930 import SEASONS, MONTHS

# CARB-Quebec joint auctions, current-vintage settlement prices ($/t), from the summary
# results reports. 2023: Feb #34, May #35, Aug #36, Nov #37. 2022: Feb #30, May #31,
# Aug #32, Nov #33.
CARB_AUCTIONS = {
    2023: {"2023-02": 27.85, "2023-05": 30.33, "2023-08": 35.20, "2023-11": 38.73},
    2022: {"2022-02": 29.15, "2022-05": 30.85, "2022-08": 27.00, "2022-11": 26.80},
}


def carb_price(year: int) -> int:
    """The year's carbon price: the mean of its four auctions, rounded to the dollar."""
    return round(float(np.mean(list(CARB_AUCTIONS[year].values()))))


CARB_AUCTIONS_2023 = CARB_AUCTIONS[2023]
CARB_PRICE_2023 = carb_price(2023)      # $33/t

# Variable O&M, 2022 $/MWh, from EIA AEO2023 "Cost and Performance Characteristics of New
# Generating Technologies", Table 1 (new-unit values, used for the existing fleet).
VOM = {"coal": 5.06,              # ultra-supercritical coal
       "gas CC": 2.10,            # combined cycle, multi-shaft
       "gas CT": 5.06,            # combustion turbine, industrial frame
       "gas steam": 5.06,         # no AEO entry; same as CT and coal
       "oil": 6.40,               # internal combustion engine
       "nuclear": 2.67, "hydro": 1.57, "geothermal": 1.31, "biomass": 5.44,
       "other": 5.44, "wind": 0.0, "solar": 0.0}

# Forced-outage derate = 1 - EFORd, PJM "2019-2023 Generating Unit Class Average Values"
# (GADS-based, effective June 1, 2024): fossil steam 14.784%, combustion turbine 6.167%,
# combined cycle 4.023%, diesel 8.021%. Planned maintenance isn't represented.
AVAILABILITY = {"coal": 1 - 0.14784, "gas steam": 1 - 0.14784, "gas CT": 1 - 0.06167,
                "gas CC": 1 - 0.04023, "oil": 1 - 0.08021}

# Trade friction: "dispatch hurdle" by exporting balancing authority, 2016 $/MWh = OATT
# wheel-out charge + $1 administrative + $1 trading margin. Brattle Group for CAISO, SB 350
# Study Vol. V (Production Cost Analysis, 2016), Figure 14 (Western production-cost models
# use hurdles like these). Converted to 2023 $ with the CPI-U annual averages (BLS):
# 2016 = 240.007, 2023 = 304.702.
DISPATCH_HURDLE_2016 = {
    "AVA": 7.8, "AZPS": 6.2, "BANC": 4.1, "BPAT": 6.3, "CISO": 13.5, "CHPD": 6.3, "DOPD": 6.3,
    "EPE": 5.2, "GCPD": 6.3, "IID": 3.0, "IPCO": 4.7, "LDWP": 7.2, "NEVP": 5.8, "NWMT": 6.4,
    "PACE": 5.3, "PACW": 5.3, "PGE": 2.8, "PNM": 8.1, "PSCO": 6.7, "PSEI": 4.5, "SCL": 3.2,
    "SRP": 4.3, "TEPC": 5.2, "TIDC": 4.6, "TPWR": 5.0, "WACM": 7.5, "WALC": 4.3, "WAUW": 6.0,
}
CPI_U = {2016: 240.007, 2022: 292.655, 2023: 304.702}     # BLS CPI-U annual averages
CPI_2023_OVER_2016 = CPI_U[2023] / CPI_U[2016]

MMBTU_PER_GJ = 0.947817

RECEIPT_COLS = {"MONTH": "month", "Plant Id": "plant", "FUEL_GROUP": "fuel_group",
                "QUANTITY": "qty", "Average Heat\nContent": "heat", "FUEL_COST": "cents_per_mmbtu"}
FUEL_GROUPS = {"Natural Gas": "gas", "Coal": "coal", "Petroleum": "oil",
               "Petroleum Coke": "coal"}   # petcoke is grouped with coal (egrid.FUEL_GROUP)


def read_receipts(zip_path: Path, cache: Path | None = None) -> pd.DataFrame:
    """EIA-923 Schedule 2 fuel receipts: one row per delivery with MMBtu and $/MMBtu.
    Rows whose cost is withheld are dropped."""
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.startswith("EIA923_Schedules_2_3_4_5"))
        raw = pd.read_excel(io.BytesIO(z.read(name)), sheet_name="Page 5 Fuel Receipts and Costs",
                            header=4)
    df = raw[list(RECEIPT_COLS)].rename(columns=RECEIPT_COLS)
    df["fuel"] = df["fuel_group"].map(FUEL_GROUPS)
    for c in ("qty", "heat", "cents_per_mmbtu"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["mmbtu"] = df["qty"] * df["heat"]
    df["price"] = df["cents_per_mmbtu"] / 100.0
    df = df[df["fuel"].notna() & (df["mmbtu"] > 0) & (df["price"] > 0)]
    df = df[["month", "plant", "fuel", "mmbtu", "price"]].reset_index(drop=True)
    if cache is not None:
        pd.to_pickle(df, cache)
    return df


def _wavg(g: pd.DataFrame) -> float:
    return float(np.average(g["price"], weights=g["mmbtu"]))


def plant_prices(receipts: pd.DataFrame) -> pd.DataFrame:
    """Annual delivered cost by plant and fuel ($/MMBtu, weighted by MMBtu received)."""
    return (receipts.groupby(["plant", "fuel"]).apply(_wavg, include_groups=False)
            .rename("price").reset_index())


def region_prices(receipts: pd.DataFrame, region_of_plant: pd.Series, days: str) -> pd.DataFrame:
    """Delivered cost by region, fuel and block ($/MMBtu), plus the annual value
    (block 'year'). Weighted by MMBtu received at the region's plants. Region 'WEST' pools
    every modeled plant: the fallback where a region reports no cost (e.g. NW coal)."""
    r = receipts.assign(region=receipts["plant"].map(region_of_plant)).dropna(subset=["region"])
    r = pd.concat([r, r.assign(region="WEST")], ignore_index=True)
    table = SEASONS if days == "seasonal" else MONTHS
    r = r.assign(block=r["month"].map(table))
    by_block = r.groupby(["region", "fuel", "block"]).apply(_wavg, include_groups=False)
    annual = r.groupby(["region", "fuel"]).apply(_wavg, include_groups=False)
    annual.index = pd.MultiIndex.from_tuples([(a, b, "year") for a, b in annual.index],
                                             names=["region", "fuel", "block"])
    return pd.concat([by_block, annual]).rename("price").reset_index()
