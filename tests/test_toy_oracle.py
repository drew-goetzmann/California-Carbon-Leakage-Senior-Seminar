"""T1: the hand-checked toy (tests/oracle/toy_case.yaml, MATH §5)."""
import pytest

from conftest import ORACLE, read_yaml
from leakage.model import solve
from leakage.policies import Policy

TOY = read_yaml(ORACLE / "toy_case.yaml")
TOL = TOY["tolerance"]


def toy_policy(spec):
    return Policy(spec["regime"], tau=TOY["carbon_price"],
                  default_rate=spec.get("default_rate", 0.428),
                  reshuffle_share=spec.get("reshuffle_share", 0.0))


@pytest.mark.parametrize("case", TOY["cases"], ids=lambda c: c["id"])
def test_toy_case(toy, toy_opts, case):
    r = solve(toy, toy_policy(case["policy"]), toy_opts)
    e = case["expect"]
    scc = TOY["social_cost_of_carbon"]
    assert r.imports[0] == pytest.approx(e["imports_mw"], abs=TOL["mw"])
    assert r.ca_t == pytest.approx(e["ca_t"], abs=TOL["tons"])
    assert r.out_t == pytest.approx(e["west_t"], abs=TOL["tons"])
    assert r.total_t == pytest.approx(e["total_t"], abs=TOL["tons"])
    assert r.books_t == pytest.approx(e["books_t"], abs=TOL["tons"])
    assert r.gen_cost == pytest.approx(e["generation_cost_usd"], abs=TOL["usd"])
    assert r.social_cost(scc) == pytest.approx(e["social_cost_usd"], abs=TOL["usd"])
    for name, mw in e["dispatch_mw"].items():
        assert r.dispatch.loc[name].iloc[0] == pytest.approx(mw, abs=TOL["mw"]), name
    if "price_ca" in e:
        assert r.prices.loc["CA"].iloc[0] == pytest.approx(e["price_ca"], abs=TOL["price"])
        assert r.prices.loc["WEST"].iloc[0] == pytest.approx(e["price_west"], abs=TOL["price"])
        assert r.line_duals.loc["WEST->CA"].iloc[0] == pytest.approx(
            e["line_dual_west_to_ca"], abs=TOL["price"])


@pytest.mark.parametrize("chk", TOY["threshold_checks"], ids=lambda c: f"d={c['default_rate']}")
def test_toy_thresholds(toy, toy_opts, chk):
    pol = Policy("first_deliverer", tau=TOY["carbon_price"], default_rate=chk["default_rate"])
    r = solve(toy, pol, toy_opts)
    assert r.imports[0] == pytest.approx(chk["expect"]["imports_mw"], abs=TOL["mw"])
    assert r.total_t == pytest.approx(chk["expect"]["total_t"], abs=TOL["tons"])
