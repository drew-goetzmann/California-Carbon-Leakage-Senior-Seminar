"""v2 metrics: block separability, the tau_s envelope, the gap-based d* band, flow-weighted
attribution, the hydro-fixed MER and the CA-intertie scaler."""
import numpy as np
import pandas as pd
import pytest

from leakage import metrics
from leakage.data import network_from_dict, restrict_blocks, scale_ca_interties
from leakage.model import ModelOptions, solve
from leakage.policies import Policy

OPTS = ModelOptions()


def three_region(two_blocks=True):
    """CA plus two exporters (NW clean-ish, SW coal), two day blocks of two hours."""
    blocks = ["winter", "summer"] if two_blocks else ["day"]
    periods = [{"period": i, "hour": i % 2, "day_block": blocks[i // 2 if two_blocks else 0],
                "weight_days": 90.0 if (two_blocks and i < 2) else 92.0 if two_blocks else 1.0}
               for i in range(4 if two_blocks else 2)]
    T = len(periods)
    return network_from_dict({
        "regions": [{"region": "CA", "regulated": True}, {"region": "NW", "regulated": False},
                    {"region": "SW", "regulated": False}],
        "fuels": [{"fuel": "none", "co2_t_per_mmbtu": 0.0}, {"fuel": "gas", "co2_t_per_mmbtu": 0.053},
                  {"fuel": "coal", "co2_t_per_mmbtu": 0.095}],
        "generators": [
            {"name": "CA gas", "region": "CA", "fuel": "gas", "cap_mw": 800, "heat_rate": 7.5, "fuel_price": 6, "vom": 2},
            {"name": "NW hydro", "region": "NW", "cap_mw": 400, "vom": 1, "energy_mwh_per_day": 500},
            {"name": "NW gas", "region": "NW", "fuel": "gas", "cap_mw": 400, "heat_rate": 7.5, "fuel_price": 4, "vom": 2},
            {"name": "SW coal", "region": "SW", "fuel": "coal", "cap_mw": 600, "heat_rate": 10.5, "fuel_price": 2, "vom": 5},
        ],
        "lines": [{"from_region": a, "to_region": b, "limit_mw": 300}
                  for a, b in [("NW", "CA"), ("SW", "CA"), ("CA", "NW"), ("CA", "SW"), ("NW", "SW"), ("SW", "NW")]],
        "periods": periods,
        "load": [{"period": t, "region": r, "demand_mw": {"CA": 700 + 50 * (t % 2), "NW": 150, "SW": 200}[r]}
                 for t in range(T) for r in ("CA", "NW", "SW")],
    })


def test_restricting_to_one_block_solves_that_block_exactly():
    net = three_region()
    pol = Policy("first_deliverer", 30.0, 0.428, 0.0)
    full = solve(net, pol, OPTS)
    parts = [solve(restrict_blocks(net, [b]), pol, OPTS) for b in net.blocks]
    assert sum(p.objective for p in parts) == pytest.approx(full.objective, rel=1e-9)
    assert sum(p.total_t for p in parts) == pytest.approx(full.total_t, rel=1e-6)
    assert restrict_blocks(net, net.blocks) is net


def test_mer_per_block_matches_whole_network_solve():
    net = three_region()
    pol = Policy("first_deliverer", 30.0, 0.428, 0.0)
    df = metrics.mer_profile(net, pol, OPTS, delta=10.0)
    assert list(df["period"]) == [0, 1, 2, 3] and set(df["day_block"]) == {"winter", "summer"}
    # brute force for period 2 on the whole network
    base = solve(net, pol, OPTS)
    n_imp = base.imports - base.exports
    r = solve(net, pol, OPTS, fix_net_import={2: float(n_imp[2] - 10.0)})
    brute = -(r.out_t - base.out_t) / (net.weights[2] * 10.0)
    assert df.loc[df["period"] == 2, "mer_down"].iloc[0] == pytest.approx(brute, abs=1e-6)


def test_hydro_fixed_keeps_the_base_and_only_moves_that_hour():
    net = three_region()
    pol = Policy("first_deliverer", 30.0, 0.428, 0.0)
    base = solve(net, pol, OPTS)
    fixed = metrics.hydro_fixed(net, base)
    assert np.isnan(fixed.energy).all()
    assert solve(fixed, pol, OPTS).objective == pytest.approx(base.objective, rel=1e-9)
    df = metrics.mer_profile(net, pol, OPTS, delta=10.0, variant="hydro_fixed")
    assert (df["variant"] == "hydro_fixed").all()


def test_flow_weighted_attribution_weights_each_exporter():
    net = three_region()
    res = solve(net, Policy("none"), OPTS)
    rate = metrics.exporter_flow_weighted_rate(net, res)
    F = res.flows
    for t in range(net.T):
        f_nw, f_sw = F.loc["NW->CA"].iat[t], F.loc["SW->CA"].iat[t]
        if f_nw + f_sw < 1e-6:
            continue
        P = res.dispatch.iloc[:, t]
        r_nw = (net.rate[1:3] @ P.iloc[1:3]) / P.iloc[1:3].sum() if P.iloc[1:3].sum() > 0 else 0
        r_sw = net.rate[3]
        assert rate[t] == pytest.approx((f_nw * r_nw + f_sw * r_sw) / (f_nw + f_sw))


def test_flow_weighted_equals_pooled_with_one_exporter(stylized):
    net = stylized
    res = solve(net, Policy("first_deliverer", 50.0, 0.428, 0.0), OPTS)
    np.testing.assert_allclose(metrics.exporter_flow_weighted_rate(net, res),
                               metrics.exporter_average_rate(net, res))


def test_scc_envelope_matches_brute_force():
    rng = np.random.default_rng(1)
    d = np.round(np.arange(0, 1.21, 0.1), 2)
    G = np.sort(rng.uniform(1e6, 2e6, len(d)))          # cleaner dispatch costs more
    E = np.sort(rng.uniform(1e4, 2e4, len(d)))[::-1]
    sweep = pd.DataFrame({"d": d, "gen_cost_usd": G, "total_t": E})
    env = metrics.scc_envelope(sweep, scc_max=500.0)
    for s in np.linspace(0, 499, 60):
        best = d[np.argmin(G + s * E)]
        row = env[(env["scc_lo"] <= s) & (s < env["scc_hi"])].iloc[0]
        assert row["d_lo"] <= best <= row["d_hi"]


def test_break_even_scc():
    sweep = pd.DataFrame({"d": [0.4, 0.5], "gen_cost_usd": [100.0, 160.0], "total_t": [10.0, 8.0]})
    assert metrics.break_even_scc(sweep, 0.4, 0.5) == pytest.approx(30.0)   # 60 / 2


def test_gap_basis_band():
    sweep = pd.DataFrame({"d": [0.0, 0.2, 0.4, 0.6], "social_cost_usd": [110.0, 101.0, 100.0, 104.0],
                          "total_t": [1, 1, 1, 1], "gen_cost_usd": [0, 0, 0, 0]})
    s = metrics.d_star_summary(sweep, 120.0, 20.0, 0.02, 0.4, basis="gap")   # gap 100 -> 2 $
    assert (s["d_star_lo"], s["d_star_hi"]) == (0.2, 0.4)
    s = metrics.d_star_summary(sweep, 120.0, 20.0, 0.05, 0.4, basis="gap")   # 5 $
    assert (s["d_star_lo"], s["d_star_hi"]) == (0.2, 0.6)


def test_ca_intertie_scaler_leaves_other_lines():
    net = scale_ca_interties(three_region(), 0.5)
    lim = dict(zip(zip(net.lines["from_region"], net.lines["to_region"]), net.lines["limit_mw"]))
    assert lim[("NW", "CA")] == 150 and lim[("CA", "SW")] == 150 and lim[("NW", "SW")] == 300
