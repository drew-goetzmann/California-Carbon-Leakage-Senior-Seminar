"""Optional data files (v2): budgets.csv (hydro budget per day block) and fuel_prices.csv
(fuel price per day block). Without them the network is exactly as before."""
import numpy as np
import pytest

from leakage.data import DataError, network_from_dict, scale_energy, scale_fuel_price
from leakage.model import ModelOptions, solve
from leakage.policies import Policy


def two_block_spec(**extra):
    periods = [{"period": i, "hour": i % 2, "day_block": "winter" if i < 2 else "summer",
                "weight_days": 90.0 if i < 2 else 92.0} for i in range(4)]
    spec = {
        "regions": [{"region": "CA", "regulated": True}, {"region": "WEST", "regulated": False}],
        "fuels": [{"fuel": "none", "co2_t_per_mmbtu": 0.0}, {"fuel": "gas", "co2_t_per_mmbtu": 0.053}],
        "generators": [
            {"name": "gas", "region": "CA", "fuel": "gas", "cap_mw": 500, "heat_rate": 7.0,
             "fuel_price": 4.0, "vom": 2.0},
            {"name": "hydro", "region": "CA", "cap_mw": 300, "vom": 1.0},
        ],
        "lines": [{"from_region": "WEST", "to_region": "CA", "limit_mw": 0}],
        "periods": periods,
        "load": [{"period": i, "region": r, "demand_mw": 400 if r == "CA" else 0}
                 for i in range(4) for r in ("CA", "WEST")],
    }
    spec.update(extra)
    return spec


def test_without_optional_files_nothing_changes():
    net = network_from_dict(two_block_spec())
    assert net.budgets is None and not net.varying_cost
    assert net.energy.shape == (2, 2) and np.isnan(net.energy).all()
    np.testing.assert_array_equal(net.cost_matrix, np.repeat(net.cost[:, None], 4, axis=1))


def test_budget_per_block_binds_per_block():
    budgets = [{"generator": "hydro", "day_block": "winter", "energy_mwh_per_day": 200},
               {"generator": "hydro", "day_block": "summer", "energy_mwh_per_day": 500}]
    net = network_from_dict(two_block_spec(budgets=budgets))
    np.testing.assert_array_equal(net.energy[1], [200, 500])
    res = solve(net, Policy("none", 0.0), ModelOptions())
    hydro = res.dispatch.loc["hydro"].to_numpy()
    assert hydro[:2].sum() == pytest.approx(200) and hydro[2:].sum() == pytest.approx(500)
    np.testing.assert_array_equal(scale_energy(net, 0.5).energy[1], [100, 250])


def test_fuel_price_per_block_sets_cost_per_period():
    fp = [{"generator": "gas", "day_block": "winter", "fuel_price": 10.0}]
    net = network_from_dict(two_block_spec(fuel_prices=fp))
    assert net.varying_cost
    np.testing.assert_allclose(net.cost_matrix[0], [72.0, 72.0, 30.0, 30.0])   # 7*10+2, 7*4+2
    res = solve(net, Policy("none", 0.0), ModelOptions())
    w = net.weights
    expected = (net.cost_matrix * res.dispatch.to_numpy()) @ w
    assert res.gen_cost == pytest.approx(expected.sum())
    np.testing.assert_allclose(scale_fuel_price(net, "gas", 2.0).cost_matrix[0], [142, 142, 58, 58])


@pytest.mark.parametrize("extra, message", [
    ({"budgets": [{"generator": "hydro", "day_block": "winter", "energy_mwh_per_day": 1}]},
     "every day_block"),
    ({"budgets": [{"generator": "nope", "day_block": "winter", "energy_mwh_per_day": 1}]},
     "unknown generator"),
    ({"fuel_prices": [{"generator": "gas", "day_block": "spring", "fuel_price": 1}]},
     "unknown day_block"),
    ({"fuel_prices": [{"generator": "gas", "day_block": "winter", "fuel_price": -1}]},
     "nonnegative"),
])
def test_optional_files_are_validated(extra, message):
    with pytest.raises(DataError, match=message):
        network_from_dict(two_block_spec(**extra))


def test_negative_observed_co2_rate_is_rejected():
    spec = two_block_spec()
    spec["generators"][0]["co2_rate"] = -0.1
    with pytest.raises(DataError, match="negative co2_rate"):
        network_from_dict(spec)
