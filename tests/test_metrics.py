"""Metrics on the toy, where every value can be checked by hand (MATH §5).
These are not oracles; the arithmetic is in each docstring."""
import numpy as np
import pytest

from leakage import metrics
from leakage.model import solve
from leakage.policies import Policy

TAU = 50.0


@pytest.fixture(scope="module")
def base(toy, toy_opts):
    return solve(toy, Policy("none"), toy_opts)


def test_mer_asymmetric_at_coal_kink(toy, toy_opts):
    """No policy: imports 40 with coal at its 40 MW cap. One more MW of imports comes from
    old gas (0.6 t/MWh); one less backs down coal (1.0 t/MWh)."""
    df = metrics.mer_profile(toy, Policy("none"), toy_opts, delta=10)
    assert df.at[0, "mer_up"] == pytest.approx(0.6, abs=1e-6)
    assert df.at[0, "mer_down"] == pytest.approx(1.0, abs=1e-6)
    assert df.at[0, "mer"] == pytest.approx(0.8, abs=1e-6)
    # total MER: CA gas (0.4) is displaced one-for-one
    assert df.at[0, "mer_total_up"] == pytest.approx(0.2, abs=1e-6)
    assert df.at[0, "mer_total_down"] == pytest.approx(0.6, abs=1e-6)


def test_mer_up_infeasible_when_line_binds(toy, toy_opts):
    """ca_only at $50: imports sit at the 60 MW line limit, so MER+ is undefined (NaN)
    and MER- is old gas backing down (0.6)."""
    df = metrics.mer_profile(toy, Policy("ca_only", TAU), toy_opts, delta=10)
    assert np.isnan(df.at[0, "mer_up"]) and df.at[0, "up_status"] == "infeasible"
    assert df.at[0, "mer_down"] == pytest.approx(0.6, abs=1e-6)
    assert metrics.mer_summary(df, toy.weights)["mer_import_weighted"] == pytest.approx(0.6)


def test_d_star_and_gap_closed(toy, toy_opts):
    """phi = 0, tau = 50: coal is blocked once 20 + 50d + 0.01 > 50, i.e. d > 0.5998, and
    then dispatch equals west_wide (SC 5000). So d* = [0.60, 1.2] and the gap closed is 100%.
    0.428 sits in the baseline band (SC 5800): gap closed (6120-5800)/(6120-5000) = 28.6%."""
    rates = np.round(np.arange(0, 1.2001, 0.02), 10)
    sw = metrics.sweep_default_rate(toy, toy_opts, TAU, 0.0, np.union1d(rates, [0.428]), TAU)
    sc_ca, sc_ww = metrics.benchmarks(toy, toy_opts, TAU, TAU)
    assert (sc_ca, sc_ww) == (pytest.approx(6120, abs=0.5), pytest.approx(5000, abs=0.5))
    s = metrics.d_star_summary(sw, sc_ca, sc_ww, 0.001, 0.428)
    assert (s["d_star_exact_lo"], s["d_star_exact_hi"]) == (0.6, 1.2)
    assert (s["d_star_E_lo"], s["d_star_E_hi"]) == (0.6, 1.2)
    assert s["gap_closed"] == pytest.approx(1.0)
    assert s["gap_closed_reference"] == pytest.approx(320 / 1120)


def test_d_irrelevant_with_full_reshuffling(toy, toy_opts):
    """phi = 1: hydro (60 MW, clean) covers imports, so every d gives the ca_only outcome
    (P3) and the gap closed is 0."""
    rates = np.array([0.0, 0.3, 0.6, 1.0])
    sw = metrics.sweep_default_rate(toy, toy_opts, TAU, 1.0, rates, TAU)
    assert np.allclose(sw["social_cost_usd"], 6120, atol=0.5)


def test_compare_ca_only(toy, toy_opts, base):
    """CA cut 24 -> 16 = 8 t, WEST rise 40 -> 52 = 12 t: simple leakage 150% (MATH §5).
    Books = CA plants, so E1 = 8, E2 = 64 - 68 = -4, CLH leakage = 100(1 + 4/8) = 150%.
    ca_only accounts no imports, so CLH reshuffling is undefined."""
    m = metrics.compare(toy, base, solve(toy, Policy("ca_only", TAU), toy_opts), TAU)
    assert m["claimed_reduction_t"] == pytest.approx(8)
    assert m["real_reduction_t"] == pytest.approx(-4)
    assert m["leakage_simple"] == pytest.approx(1.5)
    assert m["leakage_clh_pct"] == pytest.approx(150)
    assert np.isnan(m["reshuffling_clh_pct"])


def test_compare_reshuffling(toy, toy_opts, base):
    """first_deliverer(d=1, phi=1): claims hydro, books 16. Baseline books with imports at
    the WEST average (100 MWh at 40 t -> 0.4 t/MWh x 40 MWh = 16) = 24 + 16 = 40.
    E1 = 24, E2 = -4 -> leakage 116.7%. E3 = 16 - 0 = 16, E4 = 40 - 52 = -12 ->
    reshuffling = 100(1 + 12/16) = 175%. Seed convention (imports at d when phi = 0)
    does not apply at phi = 1."""
    r = solve(toy, Policy("first_deliverer", TAU, 1.0, 1.0), toy_opts)
    m = metrics.compare(toy, base, r, TAU)
    assert m["books_baseline_t"] == pytest.approx(40)
    assert m["claimed_reduction_t"] == pytest.approx(24)
    assert m["leakage_clh_pct"] == pytest.approx(100 * (1 + 4 / 24))
    assert m["reshuffling_clh_pct"] == pytest.approx(175)
    assert m["claimed_reduction_seed_t"] == pytest.approx(24)


def test_compare_default_rate_conventions(toy, toy_opts, base):
    """first_deliverer(d=1, phi=0): books 40 (CA gas 100 MW x 0.4). Exporter-average
    baseline books are also 40, so the claim is 0 and CLH leakage is undefined; the seed
    convention charges baseline imports at d: 24 + 40 = 64, claim 24, leakage 0%."""
    r = solve(toy, Policy("first_deliverer", TAU, 1.0, 0.0), toy_opts)
    m = metrics.compare(toy, base, r, TAU)
    assert m["claimed_reduction_t"] == pytest.approx(0, abs=1e-6)
    assert np.isnan(m["leakage_clh_pct"])
    assert m["claimed_reduction_seed_t"] == pytest.approx(24)
    m2 = metrics.compare(toy, base, r, TAU, convention="seed_legacy")
    assert m2["leakage_clh_pct"] == pytest.approx(0, abs=1e-6)


def test_exporter_average_rate(toy, base):
    """No policy: WEST generates hydro 60 (0 t) + coal 40 (40 t) -> 0.4 t/MWh."""
    assert metrics.exporter_average_rate(toy, base)[0] == pytest.approx(0.4)
