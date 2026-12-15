"""Network data: load a folder of CSVs (schemas in data/README.md), validate it, and
derive the generator data of MATH §1.

    cost c_g      = heat_rate * fuel_price + vom              ($/MWh)
    rate e_g      = heat_rate * co2_t_per_mmbtu[fuel]         (tCO2/MWh)
    avail a_{g,t} = profile availability (1 if no profile)
    budget H_{g,b} = energy_mwh_per_day (per day block; blank = none), or per block
                     from the optional budgets.csv
    fuel price     = generators.csv fuel_price, or per block from the optional
                     fuel_prices.csv (then cost varies by period: c_{g,t})
    hurdle h_l     = lines.csv hurdle_usd_mwh ($/MWh on flows; blank = 0)
    must-run       = optional must_run.csv: sum of a region's units of one fuel >= min_mw
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("regions", "generators", "fuels", "lines", "periods", "load", "profiles")
# Optional files: read when present, otherwise the network behaves exactly as without them.
OPTIONAL_FILES = ("budgets", "fuel_prices", "must_run")

REQUIRED = {
    "regions": ["region", "regulated"],
    "generators": ["name", "region", "cap_mw"],
    "fuels": ["fuel", "co2_t_per_mmbtu"],
    "lines": ["from_region", "to_region", "limit_mw"],
    "periods": ["period", "hour", "day_block", "weight_days"],
    "load": ["period", "region", "demand_mw"],
    "profiles": ["period", "profile", "availability"],
    "budgets": ["generator", "day_block", "energy_mwh_per_day"],
    "fuel_prices": ["generator", "day_block", "fuel_price"],
    "must_run": ["region", "fuel", "day_block", "min_mw"],
}


class DataError(ValueError):
    """Raised when input data break a schema or reference rule (T8)."""


@dataclass(frozen=True)
class Network:
    """Everything the LP needs. Arrays are indexed in the order of `gens`, `lines`,
    `regions`, and `periods`."""

    regions: list[str]
    regulated: str                  # the one regulated region (CA)
    gens: pd.DataFrame              # one row per generator, incl. derived `cost`, `co2_rate`
    lines: pd.DataFrame             # from_region, to_region, limit_mw
    periods: pd.DataFrame           # period, hour, day_block, weight_days
    load: np.ndarray                # D_{r,t}, MW, shape (R, T)
    avail: np.ndarray               # a_{g,t}, shape (G, T)
    fuels: dict                     # fuel -> tCO2/MMBtu
    label: str = ""
    budgets: np.ndarray | None = None       # H_{g,b}, MWh per representative day, (G, B)
    fuel_price_t: np.ndarray | None = None  # $/MMBtu per period, (G, T)
    must_run: tuple | None = None           # (members (K, G), floor MW (K, T), labels)

    @property
    def T(self) -> int:
        return len(self.periods)

    @property
    def weights(self) -> np.ndarray:
        """w_t, days represented by each period."""
        return self.periods["weight_days"].to_numpy(float)

    @property
    def days(self) -> float:
        """Days the periods stand for: the sum of each block's weight (1 = one day, 365 = a year)."""
        return float(self.periods.groupby("day_block")["weight_days"].first().sum())

    @property
    def blocks(self) -> list[str]:
        return list(dict.fromkeys(self.periods["day_block"]))

    @property
    def cost(self) -> np.ndarray:
        """c_g at the generators.csv fuel price."""
        return self.gens["cost"].to_numpy(float)

    @property
    def varying_cost(self) -> bool:
        return self.fuel_price_t is not None

    @property
    def cost_matrix(self) -> np.ndarray:
        """c_{g,t} in $/MWh: per-period cost when fuel prices vary by block, else c_g."""
        if self.fuel_price_t is None:
            return np.repeat(self.cost[:, None], self.T, axis=1)
        hr = self.gens["heat_rate"].to_numpy(float)[:, None]
        return hr * self.fuel_price_t + self.gens["vom"].to_numpy(float)[:, None]

    @property
    def rate(self) -> np.ndarray:
        return self.gens["co2_rate"].to_numpy(float)

    @property
    def hurdle(self) -> np.ndarray:
        """h_l, $/MWh charged on every MWh of flow on line l (trade friction)."""
        return self.lines["hurdle_usd_mwh"].to_numpy(float)

    @property
    def cap(self) -> np.ndarray:
        return self.gens["cap_mw"].to_numpy(float)

    @property
    def energy(self) -> np.ndarray:
        """H_{g,b}, MWh per representative day of each block, shape (G, B) (NaN = no budget)."""
        if self.budgets is not None:
            return self.budgets
        col = self.gens["energy_mwh_per_day"].to_numpy(float)
        return np.repeat(col[:, None], len(self.blocks), axis=1)

    def in_region(self, region: str) -> np.ndarray:
        return (self.gens["region"] == region).to_numpy()

    @property
    def is_regulated(self) -> np.ndarray:
        return self.in_region(self.regulated)

    @property
    def outside(self) -> list[str]:
        return [r for r in self.regions if r != self.regulated]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_network(directory: str | Path, label: str = "") -> Network:
    """Read the CSV folder `directory` (data/README.md) and return a validated Network."""
    directory = Path(directory)
    tables = {}
    for name in FILES:
        path = directory / f"{name}.csv"
        if not path.exists():
            raise DataError(f"missing file {path}")
        tables[name] = pd.read_csv(path)
    for name in OPTIONAL_FILES:
        path = directory / f"{name}.csv"
        if path.exists():
            tables[name] = pd.read_csv(path)
    return build_network(tables, label=label)


def network_from_dict(spec: dict, label: str = "") -> Network:
    """Build a Network from inline lists of records (used by the toy oracle). Generators
    may give `cost` and `co2_rate` directly instead of heat rate, fuel and price."""
    tables = {name: pd.DataFrame(spec.get(name, [])) for name in FILES}
    tables.update({name: pd.DataFrame(spec[name]) for name in OPTIONAL_FILES if name in spec})
    if tables["fuels"].empty:
        tables["fuels"] = pd.DataFrame([{"fuel": "none", "co2_t_per_mmbtu": 0.0}])
    if tables["profiles"].empty:
        tables["profiles"] = pd.DataFrame(columns=REQUIRED["profiles"])
    return build_network(tables, label=label)


def build_network(tables: dict[str, pd.DataFrame], label: str = "") -> Network:
    errors: list[str] = []
    for name, cols in REQUIRED.items():
        if name not in tables:
            continue
        missing = [c for c in cols if c not in tables[name].columns]
        if missing:
            errors.append(f"{name}: missing columns {missing}")
    if errors:
        raise DataError("; ".join(errors))

    regions_df = tables["regions"].copy()
    gens = tables["generators"].copy()
    fuels_df = tables["fuels"].copy()
    lines = tables["lines"].copy().reset_index(drop=True)
    periods = tables["periods"].copy().sort_values("period").reset_index(drop=True)
    load_df = tables["load"].copy()
    prof_df = tables["profiles"].copy()

    # --- regions
    regions = [str(r) for r in regions_df["region"]]
    if len(set(regions)) != len(regions):
        errors.append("regions: duplicate region names")
    regulated_flags = regions_df["regulated"].map(_as_bool)
    if regulated_flags.sum() != 1:
        errors.append(f"regions: exactly one region must be regulated, found {int(regulated_flags.sum())}")
    regulated = regions[int(np.argmax(regulated_flags.to_numpy()))] if regions else ""
    region_set = set(regions)

    # --- fuels
    fuels = dict(zip(fuels_df["fuel"].astype(str), fuels_df["co2_t_per_mmbtu"].astype(float)))
    if fuels.get("none") != 0.0:
        errors.append("fuels: must include fuel 'none' with co2_t_per_mmbtu = 0")
    if any(v < 0 for v in fuels.values()):
        errors.append("fuels: negative CO2 factor")

    # --- periods
    if periods["period"].duplicated().any():
        errors.append("periods: duplicate period ids")
    if (periods["weight_days"].astype(float) <= 0).any():
        errors.append("periods: weight_days must be positive")
    if (periods.groupby("day_block")["weight_days"].nunique() > 1).any():
        errors.append("periods: weight_days must be constant within a day_block")
    period_ids = periods["period"].tolist()
    T = len(period_ids)

    # --- generators
    for col, default in (("tech", ""), ("fuel", "none"), ("heat_rate", 0.0), ("fuel_price", 0.0),
                         ("vom", 0.0), ("profile", np.nan), ("energy_mwh_per_day", np.nan)):
        if col not in gens.columns:
            gens[col] = default
    gens["name"] = gens["name"].astype(str)
    gens["region"] = gens["region"].astype(str)
    gens["fuel"] = gens["fuel"].fillna("none").astype(str)
    gens["profile"] = gens["profile"].astype(object).where(gens["profile"].notna(), None)
    gens["energy_mwh_per_day"] = pd.to_numeric(gens["energy_mwh_per_day"], errors="coerce")
    for col in ("cap_mw", "heat_rate", "fuel_price", "vom"):
        gens[col] = pd.to_numeric(gens[col], errors="coerce").fillna(0.0)
    dup = gens["name"][gens["name"].duplicated()].tolist()
    if dup:
        errors.append(f"generators: duplicate names {dup}")
    bad_region = sorted(set(gens["region"]) - region_set)
    if bad_region:
        errors.append(f"generators: unknown region(s) {bad_region}")
    if (gens["cap_mw"] < 0).any():
        errors.append(f"generators: negative capacity for {gens.loc[gens.cap_mw < 0, 'name'].tolist()}")
    if (gens["heat_rate"] < 0).any() or (gens["fuel_price"] < 0).any():
        errors.append("generators: negative heat_rate or fuel_price")
    if (gens["energy_mwh_per_day"] < 0).any():
        errors.append("generators: negative energy_mwh_per_day")
    bad_fuel = sorted(set(gens["fuel"]) - set(fuels))
    if bad_fuel:
        errors.append(f"generators: unknown fuel(s) {bad_fuel}")
    cost_given = "cost" in gens.columns
    if not cost_given:
        gens["cost"] = gens["heat_rate"] * gens["fuel_price"] + gens["vom"]
    fuel_rate = gens["heat_rate"] * gens["fuel"].map(fuels).fillna(0.0)
    if "co2_rate" not in gens.columns:
        gens["co2_rate"] = fuel_rate
    else:   # observed rates where given; heat rate x fuel factor where blank
        gens["co2_rate"] = pd.to_numeric(gens["co2_rate"], errors="coerce").fillna(fuel_rate)
        if (gens["co2_rate"] < 0).any():
            errors.append("generators: negative co2_rate")
    gens = gens.reset_index(drop=True)

    # --- profiles -> availability matrix
    avail = np.ones((len(gens), T))
    if not prof_df.empty:
        prof = prof_df.pivot_table(index="profile", columns="period", values="availability",
                                   aggfunc="first")
        vals = prof_df["availability"].astype(float)
        if ((vals < 0) | (vals > 1)).any():
            errors.append("profiles: availability must lie in [0, 1]")
    else:
        prof = pd.DataFrame()
    for i, name in enumerate(gens["profile"]):
        if name is None:
            continue
        if name not in prof.index:
            errors.append(f"generators: {gens.at[i, 'name']} uses missing profile '{name}'")
            continue
        row = prof.loc[name].reindex(period_ids)
        if row.isna().any():
            errors.append(f"profiles: '{name}' lacks some periods")
            continue
        avail[i] = row.to_numpy(float)

    # --- lines
    for col in ("from_region", "to_region"):
        lines[col] = lines[col].astype(str)
        bad = sorted(set(lines[col]) - region_set)
        if bad:
            errors.append(f"lines: unknown region(s) {bad}")
    lines["limit_mw"] = pd.to_numeric(lines["limit_mw"], errors="coerce")
    if (lines["limit_mw"] < 0).any() or lines["limit_mw"].isna().any():
        errors.append("lines: limit_mw must be a nonnegative number")
    if (lines["from_region"] == lines["to_region"]).any():
        errors.append("lines: a line must join two different regions")
    if lines.duplicated(["from_region", "to_region"]).any():
        errors.append("lines: duplicate directed line")
    if "hurdle_usd_mwh" not in lines.columns:
        lines["hurdle_usd_mwh"] = 0.0
    lines["hurdle_usd_mwh"] = pd.to_numeric(lines["hurdle_usd_mwh"], errors="coerce").fillna(0.0)
    if (lines["hurdle_usd_mwh"] < 0).any():
        errors.append("lines: hurdle_usd_mwh must be nonnegative")

    # --- load (long format)
    load_df["region"] = load_df["region"].astype(str)
    bad = sorted(set(load_df["region"]) - region_set)
    if bad:
        errors.append(f"load: unknown region(s) {bad}")
    if load_df.duplicated(["period", "region"]).any():
        errors.append("load: duplicate (period, region) rows")
    if (load_df["demand_mw"].astype(float) < 0).any():
        errors.append("load: negative demand")
    load = np.zeros((len(regions), T))
    if not errors:
        wide = load_df.pivot(index="region", columns="period", values="demand_mw")
        wide = wide.reindex(index=regions, columns=period_ids)
        if wide.isna().to_numpy().any():
            errors.append("load: missing demand for some (period, region)")
        else:
            load = wide.to_numpy(float)

    blocks = list(dict.fromkeys(periods["day_block"]))
    budgets = (_budgets(tables["budgets"], gens, blocks, errors)
               if "budgets" in tables else None)
    fuel_price_t = (_fuel_prices(tables["fuel_prices"], gens, periods, blocks, errors)
                    if "fuel_prices" in tables else None)
    if cost_given and fuel_price_t is not None:
        errors.append("generators: a given `cost` column can't be combined with fuel_prices.csv")
    must_run = (_must_run(tables["must_run"], gens, periods, blocks, avail, errors)
                if "must_run" in tables else None)

    if errors:
        raise DataError("; ".join(errors))
    return Network(regions=regions, regulated=regulated, gens=gens, lines=lines,
                   periods=periods, load=load, avail=avail, fuels=fuels, label=label,
                   budgets=budgets, fuel_price_t=fuel_price_t, must_run=must_run)


def _keyed(df: pd.DataFrame, name: str, gens: pd.DataFrame, blocks: list, value: str,
           errors: list[str]) -> pd.DataFrame:
    """Shared checks for the optional (generator, day_block) -> value files."""
    df = df.copy()
    df["generator"] = df["generator"].astype(str)
    df["day_block"] = df["day_block"].astype(str)
    df[value] = pd.to_numeric(df[value], errors="coerce")
    unknown = sorted(set(df["generator"]) - set(gens["name"]))
    if unknown:
        errors.append(f"{name}: unknown generator(s) {unknown}")
    bad_block = sorted(set(df["day_block"]) - set(map(str, blocks)))
    if bad_block:
        errors.append(f"{name}: unknown day_block(s) {bad_block}")
    if df.duplicated(["generator", "day_block"]).any():
        errors.append(f"{name}: duplicate (generator, day_block) rows")
    if df[value].isna().any() or (df[value] < 0).any():
        errors.append(f"{name}: {value} must be a nonnegative number")
    return df


def _budgets(df: pd.DataFrame, gens: pd.DataFrame, blocks: list, errors: list[str]) -> np.ndarray:
    """budgets.csv -> H (G, B). A budgeted generator needs a value in every block and no
    energy_mwh_per_day in generators.csv. Other generators keep their generators.csv budget."""
    df = _keyed(df, "budgets", gens, blocks, "energy_mwh_per_day", errors)
    names = [str(b) for b in blocks]
    col = gens["energy_mwh_per_day"].to_numpy(float)
    H = np.repeat(col[:, None], len(blocks), axis=1)
    index = {n: i for i, n in enumerate(gens["name"])}
    for g, rows in df.groupby("generator"):
        if g not in index:
            continue
        i = index[g]
        if set(rows["day_block"]) != set(names):
            errors.append(f"budgets: {g} needs a budget in every day_block")
        if np.isfinite(col[i]):
            errors.append(f"budgets: {g} also has energy_mwh_per_day in generators.csv")
        H[i] = np.nan
        for b, v in zip(rows["day_block"], rows["energy_mwh_per_day"]):
            if b in names:
                H[i, names.index(b)] = v
    return H


def _must_run(df: pd.DataFrame, gens: pd.DataFrame, periods: pd.DataFrame, blocks: list,
              avail: np.ndarray, errors: list[str]):
    """must_run.csv -> (members (K, G), floor (K, T), labels): in every period of the block,
    the summed output of the region's units burning `fuel` must reach min_mw."""
    df = df.copy()
    df["min_mw"] = pd.to_numeric(df["min_mw"], errors="coerce")
    df["day_block"] = df["day_block"].astype(str)
    if df["min_mw"].isna().any() or (df["min_mw"] < 0).any():
        errors.append("must_run: min_mw must be a nonnegative number")
    bad = sorted(set(df["day_block"]) - set(map(str, blocks)))
    if bad:
        errors.append(f"must_run: unknown day_block(s) {bad}")
    if df.duplicated(["region", "fuel", "day_block"]).any():
        errors.append("must_run: duplicate (region, fuel, day_block) rows")
    period_block = periods["day_block"].astype(str).to_numpy()
    groups = list(dict.fromkeys(zip(df["region"].astype(str), df["fuel"].astype(str))))
    members = np.zeros((len(groups), len(gens)))
    floor = np.zeros((len(groups), len(periods)))
    ub = avail * gens["cap_mw"].to_numpy(float)[:, None]
    for k, (region, fuel) in enumerate(groups):
        m = ((gens["region"] == region) & (gens["fuel"] == fuel)).to_numpy()
        if not m.any():
            errors.append(f"must_run: no {fuel} units in region {region}")
        members[k] = m
        for b, v in zip(*df[(df["region"] == region) & (df["fuel"] == fuel)][["day_block", "min_mw"]].T.to_numpy()):
            floor[k, period_block == b] = v
        if (floor[k] > ub[m].sum(axis=0) + 1e-6).any():
            errors.append(f"must_run: {region} {fuel} floor exceeds its available capacity")
    return members, floor, [f"{r} {f}" for r, f in groups]


def _fuel_prices(df: pd.DataFrame, gens: pd.DataFrame, periods: pd.DataFrame, blocks: list,
                 errors: list[str]) -> np.ndarray:
    """fuel_prices.csv -> fuel price per period (G, T); unlisted (generator, block) pairs keep
    the generators.csv fuel_price."""
    df = _keyed(df, "fuel_prices", gens, blocks, "fuel_price", errors)
    FP =np.repeat(gens["fuel_price"].to_numpy(float)[:, None], len(periods), axis=1)
    period_block = periods["day_block"].astype(str).to_numpy()
    index = {n: i for i, n in enumerate(gens["name"])}
    for g, b, v in zip(df["generator"], df["day_block"], df["fuel_price"]):
        if g in index:
            FP[index[g], period_block == b] = v
    return FP


def _as_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


# ---------------------------------------------------------------------------
# Scenario scaling (E5 robustness and the app sliders)
# ---------------------------------------------------------------------------
def scale_fuel_price(net: Network, fuel: str, factor: float) -> Network:
    """Multiply fuel_price for every generator burning `fuel`, then recompute cost."""
    gens = net.gens.copy()
    m = gens["fuel"] == fuel
    gens.loc[m, "fuel_price"] *= factor
    gens.loc[m, "cost"] = gens.loc[m, "heat_rate"] * gens.loc[m, "fuel_price"] + gens.loc[m, "vom"]
    fp = None
    if net.fuel_price_t is not None:
        fp = net.fuel_price_t.copy()
        fp[m.to_numpy()] *= factor
    return replace(net, gens=gens, fuel_price_t=fp)


def scale_energy(net: Network, factor: float) -> Network:
    """Multiply every energy budget H_{g,b} (hydro)."""
    gens = net.gens.copy()
    gens["energy_mwh_per_day"] = gens["energy_mwh_per_day"] * factor
    budgets = None if net.budgets is None else net.budgets * factor
    return replace(net, gens=gens, budgets=budgets)


def scale_lines(net: Network, factor: float) -> Network:
    """Multiply every line limit F_l."""
    lines = net.lines.copy()
    lines["limit_mw"] = lines["limit_mw"] * factor
    return replace(net, lines=lines)


def scale_ca_interties(net: Network, factor: float) -> Network:
    """Multiply the limits of lines into or out of the regulated region only."""
    lines = net.lines.copy()
    m = (lines["from_region"] == net.regulated) | (lines["to_region"] == net.regulated)
    lines.loc[m, "limit_mw"] = lines.loc[m, "limit_mw"] * factor
    return replace(net, lines=lines)


def restrict_blocks(net: Network, blocks: list[str]) -> Network:
    """The network over the periods of `blocks` only. With a carbon price (no cap) nothing
    links different blocks: budgets stay inside a block, and every other constraint is per
    period. So a change in one block can be solved on that block alone. Returns `net`
    itself if nothing is cut."""
    keep = net.periods["day_block"].isin(blocks).to_numpy()
    if keep.all():
        return net
    bidx = [i for i, b in enumerate(net.blocks) if b in blocks]     # file order, like the periods
    must_run = None
    if net.must_run is not None:
        members, floor, labels = net.must_run
        must_run = (members, floor[:, keep], labels)
    return replace(net, periods=net.periods[keep].reset_index(drop=True), load=net.load[:, keep],
                   avail=net.avail[:, keep],
                   budgets=None if net.budgets is None else net.budgets[:, bidx],
                   fuel_price_t=None if net.fuel_price_t is None else net.fuel_price_t[:, keep],
                   must_run=must_run)


def scale_hurdles(net: Network, factor: float) -> Network:
    """Multiply every line's hurdle h_l (the trade-friction dial: 0 = frictionless)."""
    lines = net.lines.copy()
    lines["hurdle_usd_mwh"] = lines["hurdle_usd_mwh"] * factor
    return replace(net, lines=lines)


# Named one-at-a-time factors used by config `robustness.factors` and the app.
# Adding a factor means adding one entry here.
SCALERS = {
    "gas_price": lambda net, k: scale_fuel_price(net, "gas", k),
    "coal_price": lambda net, k: scale_fuel_price(net, "coal", k),
    "hydro_energy": scale_energy,
    "line_capacity": scale_lines,
    "ca_interties": scale_ca_interties,
    "hurdle": scale_hurdles,
}
