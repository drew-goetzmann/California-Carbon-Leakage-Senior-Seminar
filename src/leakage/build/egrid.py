"""eGRID2023 plants and generators -> modeled generator fleet by region and technology.

Units in the metric eGRID file: heat input in GJ, emissions in metric tonnes, generation
in MWh. We convert heat input to MMBtu (1 GJ = 0.947817 MMBtu).

Choices (data/calibrated/README.md):
- A plant's region is its balancing authority's region (eia930.REGION_OF_BA).
- Every sector stays in, industrial and commercial CHP included: with them, eGRID's 2023
  generation in the California BAs (225.2 TWh) matches EIA-930's (224.6 TWh), so EIA-930
  demand evidently covers their output too.
- Generators that are retired, out of service, or storage (pumped hydro, batteries) are
  left out.
- Heat rate and CO2 rate are plant-level (combustion heat input and CO2, both
  CHP-adjusted by eGRID, over combustion generation) and apply to the plant's fossil
  generators. At plants with more than one fossil technology (e.g. coal steam plus gas
  turbines, or a combined cycle plus peakers), each technology instead gets its own rates
  from EIA-923 (fuel used for electricity / net generation, by plant x prime mover x fuel;
  CO2 = fuel x EPA emission factor), so gas units don't inherit a coal rate.
- Out-of-service generators that still generated in 2023 stay in (their energy is in the
  2023 data); retired and storage units are left out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .eia930 import REGION_OF_BA

GJ_TO_MMBTU = 0.947817

FUEL_GROUP = {
    "NG": "gas",
    **dict.fromkeys(["BIT", "SUB", "LIG", "RC", "WC", "SGC"], "coal"),
    **dict.fromkeys(["DFO", "RFO", "KER", "JF", "WO"], "oil"),
    "PC": "coal",   # petroleum coke: a solid fuel burned in steam units, priced with coal
    "NUC": "nuclear", "WAT": "hydro", "WND": "wind", "SUN": "solar", "GEO": "geothermal",
    **dict.fromkeys(["LFG", "OBG", "BLQ", "WDS", "MSW", "AB", "OBL", "WDL", "SLW", "OBS"], "biomass"),
    **dict.fromkeys(["WH", "OG", "PG", "PRG", "BFG", "PUR", "OTH", "COG", "TDF"], "other"),
}
GAS_TECH = {**dict.fromkeys(["CA", "CT", "CS", "CC"], "gas CC"),
            **dict.fromkeys(["GT", "IC", "FC", "OT"], "gas CT"), "ST": "gas steam"}
STORAGE_PRIME_MOVERS = {"PS", "BA"}
KEEP_STATUS = {"OP", "SB", "OA"}           # plus "OS" units that generated in 2023
CC_PRIME_MOVERS = {"CA", "CT", "CS", "CC"}

# EPA 40 CFR 98 Subpart C, Table C-1, tCO2/MMBtu (kg/MMBtu / 1000), by EIA fuel code.
EPA_CO2 = {"NG": 0.05306, "BIT": 0.09328, "SUB": 0.09717, "LIG": 0.09772, "RC": 0.09328,
           "WC": 0.09772, "PC": 0.10241, "DFO": 0.07396, "RFO": 0.07510, "KER": 0.07520,
           "JF": 0.07222, "WO": 0.07400}
FOSSIL_TECHS = ["coal", "gas CC", "gas CT", "gas steam", "oil"]

PLANT_COLS = ["ORISPL", "PNAME", "PSTATABB", "BACODE", "SECTOR", "PLFUELCT", "PLHTIAN",
              "PLGENACY", "PLCO2AN", "PLNGENAN"]
GEN_COLS = ["ORISPL", "GENID", "GENSTAT", "PRMVR", "FUELG1", "NAMEPCAP", "GENNTAN"]


def read_egrid(path: Path, cache: Path | None = None, year: int = 2023) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plant and generator sheets of eGRID2023 (row 2 holds the column codes)."""
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    yy = f"{year % 100:02d}"
    plants = pd.read_excel(path, sheet_name=f"PLNT{yy}", header=1)
    plants = plants.loc[:, ~plants.columns.duplicated()][PLANT_COLS]   # PLGENACY appears twice (MWh, GJ)
    gens = pd.read_excel(path, sheet_name=f"GEN{yy}", header=1)[GEN_COLS]
    if cache is not None:
        pd.to_pickle((plants, gens), cache)
    return plants, gens


def tech_of(gens: pd.DataFrame) -> pd.Series:
    """Technology of each generator from its primary fuel and prime mover."""
    group = gens["FUELG1"].map(FUEL_GROUP)
    gas = gens["PRMVR"].map(GAS_TECH).fillna("gas CT")
    return group.where(group != "gas", gas)


def fleet(plants: pd.DataFrame, gens: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Modeled generators, one row each, with region, tech, capacity, 2023 generation and
    the plant's heat rate (MMBtu/MWh) and CO2 rate (t/MWh). Also returns a report of what
    was left out and why."""
    p = plants.copy()
    p["region"] = p["BACODE"].map(REGION_OF_BA)
    p = p[p["region"].notna()]
    combustion_mwh = pd.to_numeric(p["PLGENACY"], errors="coerce")
    plant_co2 = pd.to_numeric(p["PLCO2AN"], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = pd.to_numeric(p["PLHTIAN"], errors="coerce") * GJ_TO_MMBTU / combustion_mwh
        co2 = plant_co2 / combustion_mwh
        co2_all = plant_co2 / pd.to_numeric(p["PLNGENAN"], errors="coerce")
    p["heat_rate"] = hr.where((hr > 5.5) & (hr < 20.0))
    p["co2_rate"] = co2.where((co2 > 0.0) & (co2 < 2.0))
    # Over all generation: used for non-combustion techs (geothermal emits some CO2).
    p["co2_rate_all"] = co2_all.where((co2_all >= 0.0) & (co2_all < 2.0))

    g = gens.merge(p[["ORISPL", "PNAME", "PSTATABB", "BACODE", "SECTOR", "region", "heat_rate",
                      "co2_rate", "co2_rate_all"]], on="ORISPL", how="inner")
    g["tech"] = tech_of(g)
    g["cap_mw"] = pd.to_numeric(g["NAMEPCAP"], errors="coerce").fillna(0.0)
    g["gen_mwh"] = pd.to_numeric(g["GENNTAN"], errors="coerce").fillna(0.0)

    drop = {
        "storage": g["PRMVR"].isin(STORAGE_PRIME_MOVERS) | (g["FUELG1"] == "MWH"),
        "status": ~(g["GENSTAT"].isin(KEEP_STATUS) | ((g["GENSTAT"] == "OS") & (g["gen_mwh"] > 0))),
        "unknown fuel": g["tech"].isna(),
    }
    report, keep = {}, pd.Series(True, index=g.index)
    for why, m in drop.items():
        m = m & keep
        report[why] = {"generators": int(m.sum()), "mw": round(float(g.loc[m, "cap_mw"].sum()), 1),
                       "gwh": round(float(g.loc[m, "gen_mwh"].sum()) / 1e3, 1)}
        keep &= ~m
    g = g[keep].reset_index(drop=True)

    # Plants physically outside their BA's state group, for the README and targets.
    g["remote"] = np.where(g["region"] == "CA", g["PSTATABB"] != "CA", g["PSTATABB"] == "CA")
    g["rate_source"] = "eGRID plant"
    return g, report


def tech_rates_923(page1: pd.DataFrame) -> pd.DataFrame:
    """Heat rate and CO2 rate by plant x technology from EIA-923 Page 1: fuel used for
    electricity (MMBtu) over net generation, CO2 = fuel x EPA factor. Combined-cycle steam
    parts (CA) report generation but no fuel, so all CC prime movers are summed together."""
    df = page1.rename(columns=lambda c: c.replace("\n", " "))
    df = df[["Plant Id", "Reported Prime Mover", "Reported Fuel Type Code",
             "Elec Fuel Consumption MMBtu", "Net Generation (Megawatthours)"]].copy()
    df.columns = ["plant", "pm", "fuel", "mmbtu", "mwh"]
    df["mmbtu"] = pd.to_numeric(df["mmbtu"], errors="coerce").fillna(0.0)
    df["mwh"] = pd.to_numeric(df["mwh"], errors="coerce").fillna(0.0)
    group = df["fuel"].map(FUEL_GROUP)
    is_cc = df["pm"].isin(CC_PRIME_MOVERS) & (group.isin(["gas", "other"]) | group.isna())
    df["tech"] = np.where(is_cc, "gas CC",
                          np.where(group == "gas", df["pm"].map(GAS_TECH).fillna("gas CT"), group))
    df = df[df["tech"].isin(["coal", "gas CC", "gas CT", "gas steam", "oil"])]
    df["co2_t"] = df["mmbtu"] * df["fuel"].map(EPA_CO2).fillna(0.0)
    agg = df.groupby(["plant", "tech"])[["mmbtu", "mwh", "co2_t"]].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        hr = agg["mmbtu"] / agg["mwh"]
        co2 = agg["co2_t"] / agg["mwh"]
    ok = (agg["mwh"] > 0) & (hr > 5.5) & (hr < 20.0) & (co2 > 0)
    return pd.DataFrame({"heat_rate": hr[ok], "co2_rate": co2[ok]})


def split_multi_tech(g: pd.DataFrame, rates923: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Give each fossil technology at a multi-technology plant its own EIA-923 rates."""
    fossil = g["tech"].isin(FOSSIL_TECHS)
    n_tech = g[fossil].groupby("ORISPL")["tech"].nunique()
    multi = set(n_tech[n_tech > 1].index)
    key = pd.MultiIndex.from_arrays([g["ORISPL"], g["tech"]])
    found = key.isin(rates923.index) & g["ORISPL"].isin(multi).to_numpy() & fossil.to_numpy()
    r = rates923.reindex(key[found])
    g = g.copy()
    g.loc[found, "heat_rate"] = r["heat_rate"].to_numpy()
    g.loc[found, "co2_rate"] = r["co2_rate"].to_numpy()
    g.loc[found, "rate_source"] = "EIA-923 plant x tech"
    return g, {"multi_tech_plants": len(multi), "generators_re_rated": int(found.sum()),
               "gwh_re_rated": round(float(g.loc[found, "gen_mwh"].sum()) / 1e3, 1)}


def remote_plants(g: pd.DataFrame) -> pd.DataFrame:
    """Plants whose state disagrees with their BA's region: out-of-state plants inside
    California BAs (e.g. IPP in Utah, in LDWP), and California plants in other BAs."""
    r = g[g["remote"]]
    return (r.groupby(["ORISPL", "PNAME", "PSTATABB", "BACODE", "region", "tech"])
             .agg(cap_mw=("cap_mw", "sum"), gen_mwh=("gen_mwh", "sum")).reset_index()
             .sort_values("gen_mwh", ascending=False))


def capacity_bins(units: pd.DataFrame, n_max: int = 5, mw_per_bin: float = 500.0) -> pd.Series:
    """Split plant-level units of one region x tech into at most `n_max` bins of about equal
    capacity, in order of `mc` (marginal cost). A unit goes to the bin holding the midpoint
    of its capacity. Small fleets get fewer bins (about `mw_per_bin` MW each)."""
    total = units["cap_mw"].sum()
    n = int(max(1, min(n_max, len(units), round(total / mw_per_bin))))
    order = units.sort_values("mc", kind="mergesort")
    mid = order["cap_mw"].cumsum() - order["cap_mw"] / 2
    bins = np.minimum((mid / total * n).astype(int), n - 1)
    return bins.reindex(units.index)


def weighted(values: pd.Series, gen: pd.Series, cap: pd.Series) -> float:
    """Generation-weighted mean of the finite values, or capacity-weighted if none generated."""
    ok = values.notna()
    if not ok.any():
        return float("nan")
    w = gen[ok].clip(lower=0)
    if w.sum() <= 0:
        w = cap[ok]
    return float(np.average(values[ok], weights=w))
