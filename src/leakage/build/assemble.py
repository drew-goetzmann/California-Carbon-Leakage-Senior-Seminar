"""Assemble data/calibrated/ from the raw sources, in the schema of data/README.md.

Steps (each choice is listed in data/calibrated/README.md):
1. Regional hourly demand, generation and interchange from EIA-930 -> representative days.
2. Modeled load = demand - net imports from outside the West - battery shape.
3. Fossil plants from eGRID binned by region x tech into capacity quintiles of marginal
   cost; nuclear, hydro, geothermal, biomass, wind and solar as one bin per region.
4. Profiles: EIA-930 shapes scaled so annual energy matches eGRID.
5. Line limits: the largest observed hourly net flow between regions, by direction.
   Line hurdles (trade friction): the exporting BAs' published dispatch hurdles, weighted
   by what each BA exported across that boundary in 2023.
6. California must-run gas: each block's lowest observed hourly CA gas output.
7. Calibration targets (targets.json) and a build report (build_report.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import download, egrid, eia930, prices

BLOCK_ORDER = {"seasonal": ["winter", "spring", "summer", "fall"],
               "monthly": list(eia930.MONTHS.values())}
NONFOSSIL = ["nuclear", "geothermal", "biomass", "other", "wind", "solar", "hydro"]
FUEL_OF_TECH = {"coal": "coal", "gas CC": "gas", "gas CT": "gas", "gas steam": "gas", "oil": "oil"}

# EPA 40 CFR 98 Subpart C, Table C-1 (kg CO2/MMBtu / 1000). Fallback only: every generator
# carries its own observed co2_rate from eGRID.
CO2_FACTORS = {"none": 0.0, "gas": 0.05306, "coal": 0.09552, "oil": 0.07396}

# Reference values for the calibration report (pre-registered targets).
CEC_TSEG = {
    2023: {"in_state_gwh": 215_623, "net_imports_gwh": 65_518, "nw_imports_gwh": 15_925,
           "sw_imports_gwh": 49_593, "total_gwh": 281_140,
           "source": "CEC, 2023 Total System Electric Generation (energy.ca.gov)"},
    2022: {"in_state_gwh": 203_257, "net_imports_gwh": 83_962, "nw_imports_gwh": 34_180,
           "sw_imports_gwh": 49_782, "total_gwh": 287_220,
           "source": "CEC, 2022 Total System Electric Generation (energy.ca.gov)"},
}
CAISO_DA_PRICE = {
    2023: {"usd_per_mwh": 63.0,
           "source": "CAISO DMM, 2023 Annual Report on Market Issues and Performance, "
                     "p. 17: day-ahead prices averaged $63/MWh (load-weighted)"},
    2022: {"usd_per_mwh": 90.0,
           "source": "CAISO DMM, 2022 Annual Report on Market Issues and Performance, "
                     "p. 16: day-ahead prices averaged $90/MWh (load-weighted)"},
}
CEC_TSEG_2023 = CEC_TSEG[2023]


def build(year: int, days: str, raw_root: Path, out_dir: Path, sources_path: Path) -> dict:
    paths = download.fetch_all(year, raw_root, sources_path)
    raw = raw_root / str(year)
    blocks = BLOCK_ORDER[days]
    weights = eia930.block_weights(year, days)

    # --- EIA-930
    bal = eia930.read_balance([paths[f"EIA930_BALANCE_{year}_Jan_Jun.csv"],
                               paths[f"EIA930_BALANCE_{year}_Jul_Dec.csv"]], year)
    ich = eia930.read_interchange([paths[f"EIA930_INTERCHANGE_{year}_Jan_Jun.csv"],
                                   paths[f"EIA930_INTERCHANGE_{year}_Jul_Dec.csv"]], year)
    reg = eia930.regional_hourly(bal)
    pairs = eia930.pair_flows(ich)
    between, external = eia930.region_flows(pairs)
    cols = ["demand", *eia930.SOURCES]
    avg = eia930.average_day(reg, ["region"], cols, days).set_index(["region", "block", "hour"])
    ext = (eia930.average_day(external, ["region"], ["mw"], days)
           .set_index(["region", "block", "hour"])["mw"])

    # --- eGRID fleet and EIA-923 prices
    egrid_file = next(k for k in paths if k.startswith(f"egrid{year}_data_metric"))
    plants, gens = egrid.read_egrid(paths[egrid_file], cache=raw / "_egrid_cache.pkl", year=year)
    fleet, dropped = egrid.fleet(plants, gens)
    page1 = _page1(paths[f"f923_{year}.zip"], raw / "_page1_cache.pkl")
    fleet, rerated = egrid.split_multi_tech(fleet, egrid.tech_rates_923(page1))
    receipts = prices.read_receipts(paths[f"f923_{year}.zip"], cache=raw / "_receipts_cache.pkl")
    region_of_plant = fleet.drop_duplicates("ORISPL").set_index("ORISPL")["region"]
    rprice = prices.region_prices(receipts, region_of_plant, days)
    pprice = prices.plant_prices(receipts)

    report: dict = {"year": year, "days": days, "dropped_generators": dropped,
                    "multi_technology_plants": rerated}
    periods = pd.DataFrame([{"period": i * 24 + h, "hour": h, "day_block": b, "weight_days": weights[b]}
                            for i, b in enumerate(blocks) for h in range(24)])
    idx = pd.MultiIndex.from_product([eia930.REGIONS, blocks, range(24)],
                                     names=["region", "block", "hour"])

    # --- load: demand minus net imports from outside, minus the battery shape
    other = avg["other"].reindex(idx).fillna(0.0)
    battery = other - other.groupby(["region", "block"]).transform("mean")
    load = (avg["demand"].reindex(idx).fillna(0.0) - ext.reindex(idx).fillna(0.0) - battery)
    report["load"] = {"min_mw": float(load.min()), "clipped_hours": int((load < 0).sum()),
                      "external_net_import_twh": _twh_by_region(ext, weights),
                      "battery_shape_peak_mw": {r: float(battery.loc[r].abs().max())
                                                for r in eia930.REGIONS}}
    load = load.clip(lower=0.0)

    gens_rows, profiles, budgets, fuel_prices = [], {}, [], []
    fill_report, clip_report = {}, {}

    # --- fossil bins
    for (region, tech), grp in fleet[fleet["tech"].isin(egrid.FOSSIL_TECHS)].groupby(["region", "tech"]):
        fuel = FUEL_OF_TECH[tech]
        grp = grp.copy()
        # Fill an invalid heat rate with the region x tech median and derive its CO2 rate
        # from the same heat rate (x the EPA factor), so the pair stays physically consistent.
        factor = CO2_FACTORS[fuel]
        med = grp["heat_rate"].median()
        med = med if np.isfinite(med) else fleet.loc[fleet["tech"] == tech, "heat_rate"].median()
        bad_hr = grp["heat_rate"].isna()
        bad_co2 = grp["co2_rate"].isna() & ~bad_hr
        fill_report[f"{region} {tech} heat_rate"] = round(float(grp.loc[bad_hr, "cap_mw"].sum()), 1)
        fill_report[f"{region} {tech} co2_rate"] = round(float(grp.loc[bad_co2, "cap_mw"].sum()), 1)
        grp.loc[bad_hr, "heat_rate"] = med
        grp.loc[bad_hr | bad_co2, "co2_rate"] = grp.loc[bad_hr | bad_co2, "heat_rate"] * factor
        annual = _price(rprice, region, fuel, "year")
        own = pprice[pprice["fuel"] == fuel].set_index("plant")["price"]
        grp["price"] = grp["ORISPL"].map(own).fillna(annual) if fuel == "coal" else annual
        units = (grp.groupby("ORISPL")
                 .agg(cap_mw=("cap_mw", "sum"), gen_mwh=("gen_mwh", "sum"), heat_rate=("heat_rate", "first"),
                      co2_rate=("co2_rate", "first"), price=("price", "first")))
        units["mc"] = units["heat_rate"] * units["price"] + prices.VOM[tech]
        units["bin"] = egrid.capacity_bins(units)
        for k, (_, u) in enumerate(units.groupby("bin")):
            name = f"{region} {tech} {k + 1}"
            gens_rows.append({
                "name": name, "region": region, "tech": tech, "fuel": fuel,
                "cap_mw": round(u["cap_mw"].sum() * prices.AVAILABILITY[tech], 1),
                "heat_rate": round(egrid.weighted(u["heat_rate"], u["gen_mwh"], u["cap_mw"]), 4),
                "fuel_price": round(egrid.weighted(u["price"], u["gen_mwh"], u["cap_mw"]), 4),
                "vom": prices.VOM[tech], "profile": "", "energy_mwh_per_day": "",
                "co2_rate": round(egrid.weighted(u["co2_rate"], u["gen_mwh"], u["cap_mw"]), 4),
                "nameplate_mw": round(u["cap_mw"].sum(), 1), "gen_mwh_2023": round(u["gen_mwh"].sum()),
                "n_plants": len(u)})
            if fuel == "gas":
                for b in blocks:
                    fuel_prices.append({"generator": name, "day_block": b,
                                        "fuel_price": round(_price(rprice, region, "gas", b, annual), 4)})

    # --- non-fossil: one bin per region and tech
    for (region, tech), grp in fleet[fleet["tech"].isin(NONFOSSIL)].groupby(["region", "tech"]):
        cap = float(grp["cap_mw"].sum())
        gen = float(grp["gen_mwh"].sum())
        if cap <= 0:
            continue
        rate = egrid.weighted(grp["co2_rate_all"], grp["gen_mwh"], grp["cap_mw"])
        base = {"region": region, "tech": tech, "fuel": "none", "cap_mw": round(cap, 1), "heat_rate": 0.0,
                "fuel_price": 0.0, "vom": prices.VOM[tech], "energy_mwh_per_day": "",
                "co2_rate": round(rate if np.isfinite(rate) and tech in ("geothermal", "biomass", "other") else 0.0, 4),
                "nameplate_mw": round(cap, 1), "gen_mwh_2023": round(gen), "n_plants": grp["ORISPL"].nunique()}
        prof = f"{region}_{tech}"
        if tech in ("wind", "solar"):
            shape = avg[tech].reindex(pd.MultiIndex.from_product([[region], blocks, range(24)])).fillna(0.0).clip(lower=0)
            a, clipped = _scaled_profile(shape, gen, cap, weights)
            clip_report[prof] = clipped
            profiles[prof] = a
            gens_rows.append({**base, "name": f"{region} {tech}", "profile": prof})
        elif tech == "nuclear":
            s = avg["nuclear"].reindex(pd.MultiIndex.from_product([[region], blocks, range(24)])).fillna(0.0)
            flat = s.groupby(level=1).transform("mean")        # flat within each block
            a, clipped = _scaled_profile(flat, gen, cap, weights)
            clip_report[prof] = clipped
            profiles[prof] = a
            gens_rows.append({**base, "name": f"{region} nuclear", "profile": prof})
        elif tech == "hydro":
            s = avg["hydro"].reindex(pd.MultiIndex.from_product([[region], blocks, range(24)])).fillna(0.0).clip(lower=0)
            y = s * gen / max(_energy(s, weights), 1e-9)                       # MW, scaled to eGRID
            must = y.groupby(level=1).transform("min")
            must_av = (must / cap).clip(upper=1.0)
            flex_av = ((cap - must) / cap).clip(lower=0.0)
            profiles[f"{prof}_mustrun"] = must_av.to_numpy()
            profiles[f"{prof}_flex"] = flex_av.to_numpy()
            must_mwh = round(_energy(must, weights))
            gens_rows.append({**base, "name": f"{region} hydro must-run", "profile": f"{prof}_mustrun",
                              "gen_mwh_2023": must_mwh, "nameplate_mw": 0.0})   # counted on the flexible row
            gens_rows.append({**base, "name": f"{region} hydro", "profile": f"{prof}_flex",
                              "gen_mwh_2023": round(gen) - must_mwh})
            flex_energy = (y - must).groupby(level=1).sum()
            for b in blocks:
                budgets.append({"generator": f"{region} hydro", "day_block": b,
                                "energy_mwh_per_day": round(float(flex_energy[b]), 1)})
        else:                                                   # geothermal, biomass, other
            cf = min(gen / (cap * 8760.0), 1.0) if gen > 0 else 0.0
            profiles[prof] = np.full(len(blocks) * 24, cf)
            gens_rows.append({**base, "name": f"{region} {tech}", "profile": prof})

    generators = pd.DataFrame(gens_rows)
    lines = eia930.directed_limits(between)
    hurdles, hurdle_report = line_hurdles(pairs, year)
    lines["hurdle_usd_mwh"] = [round(hurdles[(a, b)], 3) for a, b in zip(lines["from_region"], lines["to_region"])]
    must_run, must_report = ca_must_run_gas(reg, fleet, days, blocks)

    # --- write
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"region": "CA", "regulated": True, "description": "California balancing authorities"},
                  {"region": "NW", "regulated": False, "description": "Northwest BAs (CEC import region)"},
                  {"region": "SW", "regulated": False, "description": "Southwest BAs (CEC import region)"}]
                 ).to_csv(out_dir / "regions.csv", index=False)
    pd.DataFrame([{"fuel": f, "co2_t_per_mmbtu": v} for f, v in CO2_FACTORS.items()]
                 ).to_csv(out_dir / "fuels.csv", index=False)
    generators.to_csv(out_dir / "generators.csv", index=False)
    lines.to_csv(out_dir / "lines.csv", index=False)
    periods.to_csv(out_dir / "periods.csv", index=False)
    pd.DataFrame({"period": np.tile(periods["period"], len(eia930.REGIONS)),
                  "region": np.repeat(eia930.REGIONS, len(periods)),
                  "demand_mw": load.round(1).to_numpy()}).to_csv(out_dir / "load.csv", index=False)
    pd.DataFrame([{"period": int(p), "profile": name, "availability": round(float(v), 5)}
                  for name, arr in profiles.items() for p, v in zip(periods["period"], arr)]
                 ).to_csv(out_dir / "profiles.csv", index=False)
    pd.DataFrame(budgets).to_csv(out_dir / "budgets.csv", index=False)
    pd.DataFrame(fuel_prices).to_csv(out_dir / "fuel_prices.csv", index=False)
    must_run.to_csv(out_dir / "must_run.csv", index=False)

    report["heat_or_co2_rate_filled_mw"] = {k: v for k, v in fill_report.items() if v > 0}
    report["profile_energy_clipped_share"] = clip_report
    report["remote_plants"] = egrid.remote_plants(fleet).round(1).to_dict("records")
    report["reconciliation_twh"] = _reconcile(reg, fleet)
    report["line_limits_mw"] = lines.to_dict("records")
    report["line_hurdles"] = hurdle_report
    report["must_run"] = must_report
    report["regional_prices"] = rprice.round(3).to_dict("records")
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2, default=float) + "\n",
                                               encoding="utf-8")
    targets = calibration_targets(year, reg, between, external, fleet, plants)
    (out_dir / "targets.json").write_text(json.dumps(targets, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
def _price(rprice: pd.DataFrame, region: str, fuel: str, block: str, default: float | None = None) -> float:
    """Delivered price for region/fuel/block; falls back to `default`, then to the
    MMBtu-weighted West-wide price (region 'WEST')."""
    for reg in (region, None, "WEST"):
        if reg is None:
            if default is not None:
                return default
            continue
        m = rprice[(rprice["region"] == reg) & (rprice["fuel"] == fuel) & (rprice["block"] == block)]
        if len(m):
            return float(m["price"].iloc[0])
    raise ValueError(f"no {fuel} price for {region}/{block}")


def _page1(zip_path: Path, cache: Path) -> pd.DataFrame:
    """EIA-923 Page 1 (generation and fuel use by plant x prime mover x fuel), cached."""
    if cache.exists():
        return pd.read_pickle(cache)
    import io
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.startswith("EIA923_Schedules_2_3_4_5"))
        df = pd.read_excel(io.BytesIO(z.read(name)), sheet_name="Page 1 Generation and Fuel Data", header=5)
    df.to_pickle(cache)
    return df


def line_hurdles(pairs: pd.DataFrame, year: int = 2023) -> tuple[dict, dict]:
    """$/MWh hurdle for each directed region pair, in 2023 $: the exporting BAs' dispatch
    hurdles (prices.DISPATCH_HURDLE_2016 x CPI), weighted by each BA's 2023 exports across
    that boundary. BAs the source doesn't list (small generation-only BAs) get their
    region's mean."""
    reg_a = pairs["a"].map(eia930.REGION_OF_BA)
    reg_b = pairs["b"].map(eia930.REGION_OF_BA)
    listed = {r: np.mean([v for ba, v in prices.DISPATCH_HURDLE_2016.items()
                          if eia930.REGION_OF_BA.get(ba) == r]) for r in eia930.REGIONS}
    out, report = {}, {}
    for src in eia930.REGIONS:
        for dst in eia930.REGIONS:
            if src == dst:
                continue
            fwd = pairs[(reg_a == src) & (reg_b == dst) & (pairs["mw"] > 0)]
            rev = pairs[(reg_a == dst) & (reg_b == src) & (pairs["mw"] < 0)]
            exp = pd.concat([fwd.groupby("a")["mw"].sum(), (-rev["mw"]).groupby(rev["b"]).sum()])
            exp = exp.groupby(level=0).sum()
            h16 = {ba: prices.DISPATCH_HURDLE_2016.get(ba, listed[src]) for ba in exp.index}
            value = (float(np.average(list(h16.values()), weights=exp.to_numpy())) if exp.sum() > 0
                     else float(listed[src])) * prices.CPI_U[year] / prices.CPI_U[2016]
            out[(src, dst)] = value
            share = (exp / exp.sum()).round(3).to_dict() if exp.sum() > 0 else {}
            report[f"{src}->{dst}"] = {"usd_per_mwh": round(value, 2), "exporter_shares": share}
    return out, report


def ca_must_run_gas(reg: pd.DataFrame, fleet: pd.DataFrame, days: str, blocks: list) -> tuple[pd.DataFrame, dict]:
    """California gas floor for each block: the lowest observed hourly CA gas output
    (EIA-930), scaled to eGRID's gas classification (EIA-930 files some CA generation
    under gas that eGRID files elsewhere)."""
    ca = reg[reg["region"] == "CA"]
    hourly = ca.set_index("ts")["gas"]
    egrid_gas = fleet.loc[(fleet["region"] == "CA") & fleet["tech"].str.startswith("gas"), "gen_mwh"].sum()
    ratio = float(egrid_gas / hourly.sum())
    lows = hourly.groupby(eia930.block_of(hourly.index.to_series(), days).to_numpy()).min()
    rows = [{"region": "CA", "fuel": "gas", "day_block": b, "min_mw": round(float(lows[b]) * ratio, 1)}
            for b in blocks]
    return pd.DataFrame(rows), {"eia930_lowest_hour_mw": lows.round(0).to_dict(),
                                "egrid_over_eia930_gas": round(ratio, 4)}


def _energy(shape: pd.Series, weights: dict) -> float:
    """Annual MWh of an hourly representative-day series indexed (region, block, hour)."""
    b = shape.index.get_level_values(1)
    return float((shape.to_numpy() * b.map(weights).to_numpy(float)).sum())


def _scaled_profile(shape: pd.Series, annual_mwh: float, cap: float, weights: dict) -> tuple[np.ndarray, float]:
    """Availability = shape scaled so its annual energy equals `annual_mwh`, as a share of
    `cap`, clipped to [0, 1]. Returns the profile and the share of energy lost to clipping."""
    total = _energy(shape, weights)
    if total <= 0 or cap <= 0:
        return np.zeros(len(shape)), 0.0
    mw = shape * annual_mwh / total
    a = (mw / cap).clip(0.0, 1.0)
    lost = 1.0 - _energy(a * cap, weights) / annual_mwh
    return a.to_numpy(), round(float(lost), 4)


def _twh_by_region(series: pd.Series, weights: dict) -> dict:
    out = {}
    for r in eia930.REGIONS:
        if r in series.index.get_level_values(0):
            out[r] = round(_energy(series.loc[[r]], weights) / 1e6, 2)
    return out


def _reconcile(reg: pd.DataFrame, fleet: pd.DataFrame) -> dict:
    """Annual TWh by region: EIA-930 net generation vs the eGRID fleet, total and by fuel."""
    grp = fleet["tech"].replace({"gas CC": "gas", "gas CT": "gas", "gas steam": "gas"})
    eg = fleet.assign(grp=grp).groupby(["region", "grp"])["gen_mwh"].sum() / 1e6
    ea = reg.groupby("region")[list(eia930.SOURCES)].sum() / 1e6
    out = {}
    for r in eia930.REGIONS:
        out[r] = {"eia930_total": round(float(ea.loc[r].sum()), 2),
                  "egrid_total": round(float(eg.loc[r].sum()), 2),
                  "eia930": ea.loc[r].round(2).to_dict(),
                  "egrid": eg.loc[r].round(2).to_dict()}
    return out


def calibration_targets(year, reg, between, external, fleet, plants) -> dict:
    """What actually happened in `year`, for the pre-registered calibration report."""
    ca = reg[reg["region"] == "CA"]
    gen_cols = list(eia930.SOURCES)
    remote = egrid.remote_plants(fleet)
    out_of_state_in_ca = float(remote.loc[remote["region"] == "CA", "gen_mwh"].sum()) / 1e3
    ca_in_other = float(remote.loc[remote["region"] != "CA", "gen_mwh"].sum()) / 1e3
    cec = CEC_TSEG[year]
    cec_adj = cec["net_imports_gwh"] - out_of_state_in_ca + ca_in_other

    grp = fleet["tech"].replace({"gas CC": "gas", "gas CT": "gas", "gas steam": "gas"})
    gen = (fleet.assign(grp=grp).groupby(["region", "grp"])["gen_mwh"].sum() / 1e3).round(1)
    modeled = set(fleet["ORISPL"])
    p = plants[plants["ORISPL"].isin(modeled)].assign(region=lambda d: d["BACODE"].map(eia930.REGION_OF_BA))
    co2 = (pd.to_numeric(p["PLCO2AN"], errors="coerce").groupby(p["region"]).sum() / 1e3).round(1)
    return {
        "year": year,
        "ca_net_imports_gwh": {
            "target": round(cec_adj, 1),
            "how": "CEC net imports, minus 2023 generation of out-of-state plants inside California "
                   "BAs (the model counts them as CA plants), plus California plants in other BAs",
            "cec_reported": cec,
            "out_of_state_plants_in_ca_bas_gwh": round(out_of_state_in_ca, 1),
            "ca_plants_in_other_bas_gwh": round(ca_in_other, 1),
            # Like-for-like with the model's line-flow imports: the model's CA load is
            # demand minus net imports from outside the West (Mexico), so subtract them too.
            "eia930_physical_gwh": round(float((ca["demand"].sum() - ca[gen_cols].sum().sum()
                                                - external.loc[external["region"] == "CA", "mw"].sum()) / 1e3), 1),
        },
        "ca_demand_gwh_eia930": round(float(ca["demand"].sum()) / 1e3, 1),
        "ca_price_usd_per_mwh": CAISO_DA_PRICE[year],
        "co2_kt_by_region_egrid": co2.to_dict(),
        "generation_gwh_by_region_fuel_egrid": {r: gen.loc[r].to_dict() for r in eia930.REGIONS},
        "carbon_price_usd_per_t": {"value": prices.carb_price(year), "auctions": prices.CARB_AUCTIONS[year]},
    }
