"""v2 data pipeline (src/leakage/build): unit tests on synthetic inputs, plus checks on
the committed data/calibrated/ folder. No network access."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leakage.build import assemble, egrid, eia930
from leakage.config import ROOT
from leakage.data import load_network

CALIBRATED = ROOT / "data" / "calibrated"


def test_utc_end_to_pst_hour_beginning():
    ts = eia930.to_pst_start(pd.Series(["01/01/2023 9:00:00 AM", "07/01/2023 12:00:00 AM"]))
    assert ts.iloc[0] == pd.Timestamp("2023-01-01 00:00")
    assert ts.iloc[1] == pd.Timestamp("2023-06-30 15:00")     # no daylight saving


def test_block_weights_sum_to_the_year():
    seasons = eia930.block_weights(2023, "seasonal")
    assert seasons == {"winter": 90, "spring": 92, "summer": 92, "fall": 91}
    assert sum(eia930.block_weights(2023, "monthly").values()) == 365


@pytest.mark.parametrize("days", ["seasonal", "monthly"])
def test_average_day_preserves_energy(days):
    ts = pd.Series(pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h"))
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"region": "CA", "ts": ts, "mw": rng.uniform(0, 100, len(ts))})
    avg = eia930.average_day(df, ["region"], ["mw"], days)
    w = eia930.block_weights(2023, days)
    energy = (avg["mw"] * avg["block"].map(w)).sum()
    assert energy == pytest.approx(df["mw"].sum(), rel=1e-12)


def test_regional_hourly_fills_ba_gaps_instead_of_zeros():
    ts = pd.Series(pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h"))
    rows = []
    for ba, mw in (("CISO", 1000.0), ("BANC", 100.0)):
        df = pd.DataFrame({"ba": ba, "ts": ts, "demand": mw, **{k: 0.0 for k in eia930.SOURCES}})
        df.loc[:, "gas"] = mw
        rows.append(df)
    bal = pd.concat(rows, ignore_index=True)
    bal = bal.drop(bal[(bal["ba"] == "BANC") & (bal["ts"] == ts.iloc[-1])].index)   # hour missing
    bal.loc[(bal["ba"] == "CISO") & (bal["ts"] == ts.iloc[100]), "gas"] = np.nan     # value missing
    bal["region"] = bal["ba"].map(eia930.REGION_OF_BA)
    ca = eia930.regional_hourly(bal).query("region == 'CA'").set_index("ts")
    assert len(ca) == 8760
    assert ca["gas"].min() == pytest.approx(1100.0) and ca["demand"].min() == pytest.approx(1100.0)


def test_pair_flows_use_one_side_and_fill_gaps():
    t0, t1 = pd.Timestamp("2023-01-01 00:00"), pd.Timestamp("2023-01-01 01:00")
    ich = pd.DataFrame({"ba": ["BPAT", "CISO", "CISO"], "diba": ["CISO", "BPAT", "BPAT"],
                        "mw": [500.0, -480.0, -300.0], "ts": [t0, t0, t1]})
    pairs = eia930.pair_flows(ich).set_index("ts")
    # BPAT < CISO, so BPAT's report wins at t0; at t1 only CISO reported.
    assert (pairs.loc[t0, "a"], pairs.loc[t0, "b"], pairs.loc[t0, "mw"]) == ("BPAT", "CISO", 500.0)
    assert pairs.loc[t1, "mw"] == 300.0


def test_region_flows_and_limits():
    t0, t1 = pd.Timestamp("2023-01-01 00:00"), pd.Timestamp("2023-01-01 01:00")
    pairs = pd.DataFrame({"a": ["BPAT", "AZPS", "BPAT", "BCHA"], "b": ["CISO", "CISO", "CISO", "BPAT"],
                          "mw": [700.0, -200.0, 900.0, 100.0], "ts": [t0, t0, t1, t0]})
    between, external = eia930.region_flows(pairs)
    b = between.set_index(["src", "dst", "ts"])["mw"]
    assert b[("CA", "NW", t0)] == -700.0          # NW exports 700 to CA
    assert b[("CA", "SW", t0)] == 200.0           # CA exports 200 to SW
    ext = external.set_index(["region", "ts"])["mw"]
    assert ext[("NW", t0)] == 100.0               # BC Hydro (outside) exports 100 into NW
    lim = eia930.directed_limits(between).set_index(["from_region", "to_region"])["limit_mw"]
    assert lim[("NW", "CA")] == 900.0 and lim[("CA", "NW")] == 0.0
    assert lim[("CA", "SW")] == 200.0 and lim[("SW", "CA")] == 0.0


def test_tech_classification():
    gens = pd.DataFrame({"FUELG1": ["NG", "NG", "NG", "SUB", "WAT", "DFO", "LFG"],
                         "PRMVR": ["CT", "GT", "ST", "ST", "HY", "IC", "IC"]})
    assert egrid.tech_of(gens).tolist() == ["gas CC", "gas CT", "gas steam", "coal", "hydro",
                                            "oil", "biomass"]


def test_capacity_bins_follow_marginal_cost():
    units = pd.DataFrame({"cap_mw": [400.0] * 10, "mc": np.arange(10, 0, -1, dtype=float)})
    bins = egrid.capacity_bins(units, n_max=5, mw_per_bin=500.0)
    assert sorted(bins.unique()) == [0, 1, 2, 3, 4]
    assert (units.groupby(bins)["cap_mw"].sum() == 800.0).all()
    # cheapest units land in the first bin
    assert set(units.index[bins == 0]) == {8, 9}


def test_scaled_profile_hits_annual_energy():
    weights = {"winter": 90, "summer": 92}
    idx = pd.MultiIndex.from_product([["CA"], ["winter", "summer"], range(24)])
    shape = pd.Series(np.tile(np.sin(np.linspace(0, np.pi, 24)) * 100, 2), index=idx)
    a, lost = assemble._scaled_profile(shape, annual_mwh=1.0e6, cap=1000.0, weights=weights)
    assert lost == 0.0
    assert assemble._energy(pd.Series(a * 1000.0, index=idx), weights) == pytest.approx(1.0e6)


# --- the committed calibrated data -------------------------------------------------
needs_data = pytest.mark.skipif(not (CALIBRATED / "generators.csv").exists(),
                                reason="data/calibrated not built")


@needs_data
def test_calibrated_data_loads_and_passes_T8():
    net = load_network(CALIBRATED)
    assert net.regions == ["CA", "NW", "SW"] and net.regulated == "CA"
    assert net.T == 96 and net.weights.reshape(4, 24)[:, 0].sum() == 365
    assert np.isfinite(net.energy).all(axis=1).sum() == 3          # one flexible hydro per region
    assert net.varying_cost


@needs_data
def test_calibrated_co2_rates_are_plausible():
    g = pd.read_csv(CALIBRATED / "generators.csv")
    for tech, lo, hi in [("coal", 0.90, 1.15), ("gas CC", 0.33, 0.45)]:
        for region, grp in g[g["tech"] == tech].groupby("region"):
            rate = np.average(grp["co2_rate"], weights=grp["gen_mwh_2023"].clip(lower=1))
            assert lo <= rate <= hi, (region, tech, rate)


@needs_data
def test_egrid_and_eia930_generation_reconcile():
    import json
    rec = json.loads((CALIBRATED / "build_report.json").read_text())["reconciliation_twh"]
    for region, v in rec.items():
        assert v["egrid_total"] == pytest.approx(v["eia930_total"], rel=0.10), region
