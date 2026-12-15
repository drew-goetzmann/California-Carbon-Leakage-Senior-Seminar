"""v2 trade friction (line hurdles) and must-run floors, on a two-region toy."""
import numpy as np
import pytest

from leakage.checks import complementary_slackness
from leakage.data import DataError, network_from_dict, scale_hurdles
from leakage.model import ModelOptions, solve
from leakage.policies import Policy


def toy(hurdle=0.0, must_run=None):
    spec = {
        "regions": [{"region": "CA", "regulated": True}, {"region": "WEST", "regulated": False}],
        "fuels": [{"fuel": "none", "co2_t_per_mmbtu": 0.0}, {"fuel": "gas", "co2_t_per_mmbtu": 0.053}],
        "generators": [
            {"name": "CA gas", "region": "CA", "fuel": "gas", "cap_mw": 500, "heat_rate": 7.0,
             "fuel_price": 6.0, "vom": 2.0},                                   # $44/MWh
            {"name": "WEST gas", "region": "WEST", "fuel": "gas", "cap_mw": 500, "heat_rate": 7.0,
             "fuel_price": 4.0, "vom": 2.0},                                   # $30/MWh
        ],
        "lines": [{"from_region": "WEST", "to_region": "CA", "limit_mw": 300, "hurdle_usd_mwh": hurdle},
                  {"from_region": "CA", "to_region": "WEST", "limit_mw": 300, "hurdle_usd_mwh": hurdle}],
        "periods": [{"period": 0, "hour": 0, "day_block": "d", "weight_days": 1.0}],
        "load": [{"period": 0, "region": "CA", "demand_mw": 400}, {"period": 0, "region": "WEST", "demand_mw": 0}],
    }
    if must_run is not None:
        spec["must_run"] = [{"region": "CA", "fuel": "gas", "day_block": "d", "min_mw": must_run}]
    return network_from_dict(spec)


def test_hurdle_below_price_gap_keeps_trade():
    res = solve(toy(hurdle=10.0), Policy("none"), ModelOptions())
    assert res.imports_mwh == pytest.approx(300)                 # 30 + 10 < 44
    assert res.hurdle_cost == pytest.approx(3000)
    assert res.gen_cost == pytest.approx(300 * 30 + 100 * 44)   # hurdle is a transfer, not in gen_cost


def test_hurdle_above_price_gap_stops_trade():
    res = solve(toy(hurdle=20.0), Policy("none"), ModelOptions())
    assert res.imports_mwh == pytest.approx(0)                   # 30 + 20 > 44
    lam = res.prices.to_numpy()[:, 0]
    assert lam[0] == pytest.approx(44.0)
    assert lam[0] - lam[1] <= 20.01 + 1e-6                       # within the no-trade band
    # (WEST's price isn't unique here: WEST has no load, so any value in the band is optimal)


def test_hurdle_dial_scales_and_zero_matches_no_hurdle():
    a = solve(scale_hurdles(toy(hurdle=10.0), 0.0), Policy("none"), ModelOptions())
    b = solve(toy(hurdle=0.0), Policy("none"), ModelOptions())
    assert a.objective == pytest.approx(b.objective)


def test_price_wedge_includes_hurdle_T3():
    net = toy(hurdle=5.0)
    net = network_from_dict({**_spec_with_limit(net, 1000)})
    res = solve(net, Policy("none"), ModelOptions())
    out = complementary_slackness(net, res, ModelOptions())
    assert out["unexplained"] == []


def _spec_with_limit(net, limit):
    """Rebuild the toy with a slack line so the wedge has to be explained by the hurdle."""
    return {
        "regions": [{"region": "CA", "regulated": True}, {"region": "WEST", "regulated": False}],
        "fuels": [{"fuel": "none", "co2_t_per_mmbtu": 0.0}, {"fuel": "gas", "co2_t_per_mmbtu": 0.053}],
        "generators": net.gens[["name", "region", "fuel", "cap_mw", "heat_rate", "fuel_price", "vom"]].to_dict("records"),
        "lines": [{"from_region": a, "to_region": b, "limit_mw": limit, "hurdle_usd_mwh": h}
                  for a, b, h in zip(net.lines["from_region"], net.lines["to_region"], net.hurdle)],
        "periods": net.periods.to_dict("records"),
        "load": [{"period": 0, "region": "CA", "demand_mw": 400}, {"period": 0, "region": "WEST", "demand_mw": 0}],
    }


def test_must_run_floor_binds_and_is_explained():
    net = toy(hurdle=0.0, must_run=250)
    res = solve(net, Policy("none"), ModelOptions())
    assert res.dispatch.loc["CA gas"].iloc[0] == pytest.approx(250)
    assert res.must_run_duals.iloc[0, 0] > 0
    assert complementary_slackness(net, res, ModelOptions())["unexplained"] == []


def test_must_run_validation():
    with pytest.raises(DataError, match="exceeds its available capacity"):
        toy(must_run=900)


def test_no_hurdle_column_means_zero():
    net = toy()
    assert np.all(net.hurdle == 0)
