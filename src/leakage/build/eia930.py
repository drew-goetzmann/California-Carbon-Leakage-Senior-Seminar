"""EIA-930 hourly balancing-authority data -> regional hourly series.

Regions are groups of balancing authorities (BAs), so demand, generation and interchange
share one boundary. The NW/SW split follows the CEC's import
regions by each BA's main state: CEC Total System Electric Generation puts WA, OR, ID,
MT and WY in the Northwest and AZ, NV, NM, UT and CO in the Southwest.

Time: EIA-930 stamps the END of each hour in UTC. We shift to the hour's START and to
Pacific Standard Time (UTC-8, no daylight saving), so every region shares one clock.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REGION_OF_BA = {
    **dict.fromkeys(["CISO", "BANC", "LDWP", "TIDC", "IID"], "CA"),
    **dict.fromkeys(["BPAT", "PACW", "PGE", "PSEI", "SCL", "TPWR", "AVA", "AVRN", "CHPD",
                     "DOPD", "GCPD", "GRID", "IPCO", "NWMT", "WAUW", "WWA", "GWA"], "NW"),
    **dict.fromkeys(["AZPS", "SRP", "TEPC", "PNM", "EPE", "WALC", "NEVP", "PACE", "PSCO",
                     "WACM", "DEAA", "GRIF", "HGMA"], "SW"),
}
REGIONS = ["CA", "NW", "SW"]

# EIA-930 net generation columns (Adjusted) -> our source names.
SOURCES = {
    "coal": "Coal", "gas": "Natural Gas", "nuclear": "Nuclear", "oil": "All Petroleum Products",
    "hydro": "Hydropower and Pumped Storage", "solar": "Solar", "wind": "Wind",
    "other": "Other Fuel Sources", "unknown": "Unknown Fuel Sources",
}
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}
MONTHS = {m: name for m, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
TS_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def to_pst_start(utc_end: pd.Series) -> pd.Series:
    """'UTC Time at End of Hour' strings -> hour-beginning timestamps in PST (UTC-8)."""
    return pd.to_datetime(utc_end, format=TS_FORMAT) - pd.Timedelta(hours=9)


def block_of(ts: pd.Series, days: str) -> pd.Series:
    """Representative-day block of each timestamp: a season, or a month."""
    table = SEASONS if days == "seasonal" else MONTHS
    return ts.dt.month.map(table)


def block_weights(year: int, days: str) -> dict[str, int]:
    """Days in each block of `year` (they sum to 365 or 366)."""
    dates = pd.Series(pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"))
    return block_of(dates, days).value_counts().to_dict()


def read_balance(paths: list[Path], year: int) -> pd.DataFrame:
    """Hourly demand and net generation by source for the mapped BAs (MW, Adjusted)."""
    cols = {"Balancing Authority": "ba", "UTC Time at End of Hour": "utc_end",
            "Demand (MW) (Adjusted)": "demand"}
    cols.update({f"Net Generation (MW) from {v} (Adjusted)": k for k, v in SOURCES.items()})
    frames = [pd.read_csv(p, usecols=list(cols), thousands=",") for p in paths]
    df = pd.concat(frames, ignore_index=True).rename(columns=cols)
    df = df[df["ba"].isin(REGION_OF_BA)].copy()
    df["ts"] = to_pst_start(df.pop("utc_end"))
    df = df[df["ts"].dt.year == year]
    df["region"] = df["ba"].map(REGION_OF_BA)
    return df.reset_index(drop=True)


def read_interchange(paths: list[Path], year: int) -> pd.DataFrame:
    """Hourly BA-to-BA interchange (MW, positive = `ba` exports to `diba`)."""
    cols = {"Balancing Authority": "ba", "Directly Interconnected Balancing Authority": "diba",
            "Interchange (MW)": "mw", "UTC Time at End of Hour": "utc_end"}
    frames = [pd.read_csv(p, usecols=list(cols), thousands=",") for p in paths]
    df = pd.concat(frames, ignore_index=True).rename(columns=cols)
    df = df[df["ba"].isin(REGION_OF_BA) | df["diba"].isin(REGION_OF_BA)].copy()
    df["ts"] = to_pst_start(df.pop("utc_end"))
    return df[df["ts"].dt.year == year].reset_index(drop=True)


def regional_hourly(bal: pd.DataFrame) -> pd.DataFrame:
    """Sum demand and generation by source over each region's BAs: one row per (region, ts).

    Each BA's series is first put on the year's full hourly index and its gaps (missing
    values, or hours the file doesn't have, such as 12/31 23:00 PST for non-Pacific BAs)
    are filled by linear interpolation in time. Otherwise a gap would count as zero: one
    missing CISO gas hour made California's November gas look like 1.4 GW instead of
    5.6 GW. A series a BA never reports stays zero."""
    value_cols = ["demand", *SOURCES]
    year = int(bal["ts"].dt.year.mode().iloc[0])
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", name="ts")
    parts = []
    for col in value_cols:
        wide = bal.pivot_table(index="ts", columns="ba", values=col, aggfunc="first").reindex(idx)
        wide = wide.loc[:, wide.notna().any()].interpolate(method="linear", limit_direction="both")
        by_region = wide.T.groupby(wide.columns.map(REGION_OF_BA)).sum().T
        parts.append(by_region.reindex(columns=REGIONS, fill_value=0.0).stack().rename(col))
    out = pd.concat(parts, axis=1).fillna(0.0)
    out.index.names = ["ts", "region"]
    return out.reset_index()[["region", "ts", *value_cols]].sort_values(["region", "ts"]).reset_index(drop=True)


def pair_flows(ich: pd.DataFrame) -> pd.DataFrame:
    """One signed flow per BA pair and hour, from one reporting side.

    For each unordered pair (A, B) with A < B, use A's report of A->B. Where A didn't
    report that hour, use minus B's report of B->A. Returns columns a, b, ts, mw
    (positive = a exports to b)."""
    df = ich.dropna(subset=["mw"])
    fwd = df[df["ba"] < df["diba"]].rename(columns={"ba": "a", "diba": "b"})
    rev = df[df["ba"] > df["diba"]].rename(columns={"ba": "b", "diba": "a"})
    rev = rev.assign(mw=-rev["mw"])
    merged = fwd.set_index(["a", "b", "ts"])["mw"].combine_first(
        rev.set_index(["a", "b", "ts"])["mw"])
    return merged.rename("mw").reset_index()


def region_flows(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hourly net flow between modeled regions, and each region's net import from outside.

    Returns (between, external):
      between: columns src, dst, ts, mw for src < dst (positive = src exports to dst)
      external: columns region, ts, mw = net import into `region` from non-modeled BAs
        (Canada, Mexico and the Eastern DC ties)."""
    ra = pairs["a"].map(REGION_OF_BA)
    rb = pairs["b"].map(REGION_OF_BA)
    both = ra.notna() & rb.notna() & (ra != rb)
    p = pairs[both].assign(ra=ra[both], rb=rb[both])
    flip = p["ra"] > p["rb"]
    src = np.where(flip, p["rb"], p["ra"])
    dst = np.where(flip, p["ra"], p["rb"])
    mw = np.where(flip, -p["mw"], p["mw"])
    between = (pd.DataFrame({"src": src, "dst": dst, "ts": p["ts"].to_numpy(), "mw": mw})
               .groupby(["src", "dst", "ts"])["mw"].sum().reset_index())

    ext_a = ra.notna() & rb.isna()      # modeled a exports mw to outside b
    ext_b = ra.isna() & rb.notna()      # outside a exports mw to modeled b
    external = pd.concat([
        pd.DataFrame({"region": ra[ext_a], "ts": pairs.loc[ext_a, "ts"], "mw": -pairs.loc[ext_a, "mw"]}),
        pd.DataFrame({"region": rb[ext_b], "ts": pairs.loc[ext_b, "ts"], "mw": pairs.loc[ext_b, "mw"]}),
    ]).groupby(["region", "ts"])["mw"].sum().reset_index()
    return between, external


def directed_limits(between: pd.DataFrame) -> pd.DataFrame:
    """Line limit for each direction = the largest observed hourly net flow that way.
    Returns from_region, to_region, limit_mw (one row per direction)."""
    rows = []
    for (src, dst), g in between.groupby(["src", "dst"]):
        rows.append({"from_region": src, "to_region": dst, "limit_mw": max(g["mw"].max(), 0.0)})
        rows.append({"from_region": dst, "to_region": src, "limit_mw": max(-g["mw"].min(), 0.0)})
    return pd.DataFrame(rows)


def average_day(df: pd.DataFrame, keys: list[str], value_cols: list[str], days: str) -> pd.DataFrame:
    """Mean of each hour of the day within each block: the representative day.
    Averaging keeps each block's energy: mean MW x 24 h x days = block MWh."""
    d = df.assign(block=block_of(df["ts"], days), hour=df["ts"].dt.hour)
    return d.groupby(keys + ["block", "hour"])[value_cols].mean().reset_index()
