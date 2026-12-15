"""T3-T7 on the toy and on data/stylized."""
import pytest

from leakage import checks
from leakage.model import ModelOptions, UnservedLoad, solve
from leakage.policies import Policy
from leakage.data import network_from_dict

OPTS = ModelOptions()
POLICIES = [Policy("none"), Policy("ca_only", 50), Policy("first_deliverer", 50, 0.428, 0.0),
            Policy("first_deliverer", 50, 0.428, 0.5), Policy("first_deliverer", 50, 0.428, 1.0),
            Policy("west_wide", 50), Policy("first_deliverer", 25, 0.8, 0.25)]


@pytest.mark.parametrize("pol", POLICIES, ids=lambda p: f"{p.row_id}@{p.tau:g}")
def test_t3_complementary_slackness_stylized(stylized, pol):
    r = solve(stylized, pol, OPTS)
    cs = checks.complementary_slackness(stylized, r, OPTS)
    assert cs["explained"] == cs["n"], cs["unexplained"]


def test_t3_toy_ca_only(toy, toy_opts):
    r = solve(toy, Policy("ca_only", 50), toy_opts)
    cs = checks.complementary_slackness(toy, r, toy_opts)
    assert cs["explained"] == cs["n"]


@pytest.mark.parametrize("pol", [Policy("west_wide", 40), Policy("ca_only", 50),
                                 Policy("first_deliverer", 50, 0.428, 0.0)],
                         ids=lambda p: p.row_id)
def test_t4_cap_price_duality(stylized, pol):
    out = checks.cap_price_duality(stylized, pol, OPTS)
    assert out["ok"], out
    assert out["same_dispatch"], out


def test_t5_reshuffling_neutrality(stylized):
    out = checks.reshuffling_neutrality(stylized, OPTS, tau=50)
    assert out["condition_holds"], out["min_cover_mw"]
    assert out["ok"], out["cases"]
    for row in out["cases"]:
        assert row["total_gap_rel"] < 0.01 and row["imports_gap_rel"] < 0.01


def test_t5_toy(toy, toy_opts):
    out = checks.reshuffling_neutrality(toy, toy_opts, tau=50)
    assert out["condition_holds"] and out["ok"]


def test_t6_nesting(stylized):
    out = checks.nesting(stylized, OPTS, tau=50)
    assert out["ok"], out["cases"]


@pytest.mark.parametrize("tau", [0, 50, 150])
def test_t7_no_unserved_load(stylized, tau):
    for regime in ("none", "ca_only", "first_deliverer", "west_wide"):
        for phi in (0.0, 1.0):
            r = solve(stylized, Policy(regime, tau, 0.428, phi), OPTS)
            assert r.shed_mwh < 1e-6


def test_t7_shedding_is_detected():
    tiny = network_from_dict({
        "regions": [{"region": "CA", "regulated": True}, {"region": "WEST", "regulated": False}],
        "periods": [{"period": 0, "hour": 0, "day_block": "d", "weight_days": 1.0}],
        "generators": [{"name": "g", "region": "CA", "cap_mw": 10, "cost": 1.0, "co2_rate": 0.0}],
        "lines": [{"from_region": "WEST", "to_region": "CA", "limit_mw": 0}],
        "load": [{"period": 0, "region": "CA", "demand_mw": 20},
                 {"period": 0, "region": "WEST", "demand_mw": 0}]})
    with pytest.raises(UnservedLoad):
        solve(tiny, Policy("none"), OPTS)
