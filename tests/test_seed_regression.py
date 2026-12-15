"""T2: on data/stylized the LP reproduces the seed (tests/oracle/seed_regression.yaml)."""
import pytest

from conftest import read_yaml, ORACLE
from leakage.model import ModelOptions, solve
from leakage.policies import Policy

ORACLE_DATA = read_yaml(ORACLE / "seed_regression.yaml")
PHYSICAL = {"total_t": "total_t", "ca_instate_t": "ca_t", "out_of_state_t": "out_t",
            "accounted_t": "books_t", "gross_imports_mwh": "imports_mwh",
            "generation_cost_usd": "gen_cost"}


@pytest.mark.parametrize("case", ORACLE_DATA["cases"], ids=lambda c: c["legacy_name"])
def test_seed_regression(stylized, case):
    o = ORACLE_DATA
    tau = 0.0 if case["regime"] == "none" else o["carbon_price"]
    pol = Policy(case["regime"], tau=tau, default_rate=o["default_rate"],
                 reshuffle_share=case.get("reshuffle_share", 0.0))
    r = solve(stylized, pol, ModelOptions(voll=10_000, wheel=0.01))
    assert r.shed_mwh < 1e-6
    assert r.objective == pytest.approx(case["objective_usd"], rel=o["tolerance_objective_relative"])
    for key, attr in PHYSICAL.items():
        assert getattr(r, attr) == pytest.approx(case[key], rel=o["tolerance_physical_relative"],
                                                 abs=1e-6), key
