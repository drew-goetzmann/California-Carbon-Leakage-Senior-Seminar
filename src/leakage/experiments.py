"""Experiment registry. Each experiment takes (network, cfg, state) and returns
an `Output` of tidy tables plus flat numbers for paper_numbers.json. `state` carries
results that later experiments reuse (E3's m-bar in E4, E4's base sweep in E5).
Adding an experiment means adding one decorated function here."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import checks, metrics
from .config import options_from_config, resolve, scc
from .data import SCALERS, Network, load_network, scale_hurdles
from .model import solve
from .policies import Policy, num_key


@dataclass
class Output:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    numbers: dict[str, Any] = field(default_factory=dict)
    files: dict[str, Any] = field(default_factory=dict)      # extra JSON files


EXPERIMENTS: dict[str, tuple[str, Callable]] = {}


def experiment(name: str, eid: str):
    def deco(fn):
        EXPERIMENTS[name] = (eid, fn)
        return fn
    return deco


def run_experiments(net: Network, cfg: dict, only: list[str] | None = None,
                    progress: Callable[[str], None] = lambda s: None) -> dict[str, Output]:
    """Run E0 plus every enabled experiment in registry order."""
    state: dict = {}
    outs = {}
    exp_cfg = cfg.get("experiments", {})
    try:
        for name, (eid, fn) in EXPERIMENTS.items():
            enabled = exp_cfg.get(name, {}).get("enabled", name == "validate")
            if (only and name not in only) or not enabled:
                continue
            progress(f"{eid} {name}")
            outs[name] = fn(net, cfg, state)
    finally:
        if "pool" in state:
            state["pool"].shutdown()
    return outs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def headline(cfg: dict) -> tuple[float, float, float]:
    p = cfg["policy"]
    return float(p["headline_price"]), float(p["default_rate"]), float(p["reshuffle_share"])


def compare_policies(cfg: dict, tau: float) -> list[Policy]:
    """The regime_compare rows: each regime at tau, with first_deliverer expanded into
    its configured variants."""
    rc = cfg["experiments"]["regime_compare"]
    pols = []
    for regime in rc["regimes"]:
        if regime == "first_deliverer":
            for v in rc.get("first_deliverer_variants", [{}]):
                pols.append(Policy("first_deliverer", tau, float(v.get("default_rate", 0.428)),
                                   float(v.get("reshuffle_share", 0.0))))
        else:
            pols.append(Policy(regime, 0.0 if regime == "none" else tau))
    return pols


def grid(spec: dict) -> np.ndarray:
    return np.round(np.arange(spec["start"], spec["stop"] + spec["step"] / 2, spec["step"]), 10)


def rate_grid(cfg: dict) -> np.ndarray:
    """The d grid from config plus the reference rate and CARB band ends, so those
    points are solved exactly rather than read off the nearest grid point."""
    extra = [cfg["policy"]["default_rate"], *cfg["policy"].get("carb_band", [])]
    return np.union1d(grid(cfg["experiments"]["default_rate_sweep"]["rates"]), extra)


def labelled(df: pd.DataFrame, net: Network) -> pd.DataFrame:
    """Every table carries the data label, so stylized results are never mistaken for real ones."""
    df = df.copy()
    df["data_label"] = net.label
    return df


def kt(x: float) -> float:
    return float(x) / 1e3


def friction(cfg: dict) -> tuple[str, float]:
    """(treatment, share): how much of the hurdle payments social cost counts
    (config `policy.trade_friction_in_social_cost`, default 'none'; metrics.friction_share)."""
    t = cfg["policy"].get("trade_friction_in_social_cost", "none")
    return t, metrics.friction_share(t, float(cfg.get("data", {}).get("hurdle_scale", 1.0)))


def d_star_tolerance(cfg: dict, state: dict) -> tuple[float, str]:
    """(value, basis) of the near-best band. Config `d_star_tolerance` is a number (share of
    total social cost, v1) or {basis: gap|total, value: number | model_error}; 'model_error'
    uses E4a's measured approximation error, or `fallback` if E4a didn't run."""
    spec = cfg["experiments"]["default_rate_sweep"]["d_star_tolerance"]
    if not isinstance(spec, dict):
        return float(spec), "total"
    value = spec["value"]
    if value == "model_error":
        measured = state.get("model_error", {}).get("tolerance")
        ok = measured is not None and np.isfinite(measured)
        state["tolerance_source"] = "model_error (E4a)" if ok else "fallback (E4a didn't run)"
        value = measured if ok else spec.get("fallback", 0.01)
    return float(value), spec.get("basis", "total")


# ---------------------------------------------------------------------------
# E0 validate
# ---------------------------------------------------------------------------
@experiment("validate", "E0")
def e0_validate(net: Network, cfg: dict, state: dict) -> Output:
    """Runtime checks T3-T7 at the headline price -> validation.json."""
    opts = options_from_config(cfg)
    tau, d, _ = headline(cfg)
    t3 = {}
    for pol in compare_policies(cfg, tau):
        cs = checks.complementary_slackness(net, solve(net, pol, opts), opts)
        t3[pol.row_id] = {"explained": cs["explained"], "n": cs["n"],
                          "by_reason": cs["by_reason"], "unexplained": cs["unexplained"]}
    t4 = [checks.cap_price_duality(net, Policy("west_wide", tau), opts),
          checks.cap_price_duality(net, Policy("first_deliverer", tau, d, 0.0), opts)]
    t5 = checks.reshuffling_neutrality(net, opts, tau)
    t6 = checks.nesting(net, opts, tau)
    # T5 tests P3, which assumes clean out-of-state output covers imports in every
    # period. Where that fails (real data), the check doesn't apply and is reported so.
    val = {
        "T3_complementary_slackness": {"ok": all(v["explained"] == v["n"] for v in t3.values()),
                                       "by_policy": t3},
        "T4_cap_price_duality": {"ok": all(c["ok"] for c in t4), "cases": t4},
        "T5_reshuffling_neutrality": {**t5, "applicable": bool(t5["condition_holds"]),
                                      "ok": t5["ok"] if t5["condition_holds"] else True},
        "T6_nesting": t6,
        "T7_no_unserved_load": {"ok": True, "note": "solve() raises UnservedLoad on any shed; "
                                "MER perturbations that would shed are reported as NaN"},
    }
    val["all_ok"] = all(v["ok"] for v in val.values() if isinstance(v, dict))
    state["validation"] = val
    return Output(files={"validation.json": val},
                  numbers={"e0.all_ok": val["all_ok"],
                           **{f"e0.{k.split('_')[0].lower()}_ok": v["ok"] for k, v in val.items()
                              if isinstance(v, dict)}})


# ---------------------------------------------------------------------------
# E1 regime_compare
# ---------------------------------------------------------------------------
@experiment("regime_compare", "E1")
def e1_regime_compare(net: Network, cfg: dict, state: dict) -> Output:
    """Every §4 metric for each regime at the headline tau, plus Table A (CLH Table 4)."""
    opts = options_from_config(cfg)
    tau = headline(cfg)[0]
    s = scc(cfg, tau)
    conv = cfg["policy"].get("baseline_import_attribution", "exporter_average")
    base = solve(net, Policy("none"), opts)
    share = friction(cfg)[1]
    rows = [metrics.compare(net, base, solve(net, pol, opts), s, conv, share)
            for pol in compare_policies(cfg, tau)]
    df = pd.DataFrame(rows)
    sc_ca, sc_ww = metrics.benchmarks(net, opts, tau, s, share)
    df["gap_closed"] = (sc_ca - df["social_cost_usd"]) / (sc_ca - sc_ww)
    state["e1"] = df

    table_a = clh_table(df)
    spec = cfg.get("outputs", {}).get("dispatch_policy",
                                      {"regime": "first_deliverer", "default_rate": 0.428})
    disp = dispatch_table(net, solve(net, mer_policy(spec, tau), opts))
    nums = {"e1.headline_price": tau, "e1.baseline_import_attribution": conv}
    for r in df.itertuples():
        k = f"e1.{r.id}"
        nums.update({f"{k}.leakage_clh_pct": r.leakage_clh_pct,
                     f"{k}.reshuffling_clh_pct": r.reshuffling_clh_pct,
                     f"{k}.leakage_clh_attributed_pct": r.leakage_clh_attributed_pct,
                     f"{k}.reshuffling_clh_attributed_pct": r.reshuffling_clh_attributed_pct,
                     f"{k}.leakage_simple": r.leakage_simple,
                     f"{k}.claimed_kt": kt(r.claimed_reduction_t),
                     f"{k}.claimed_seed_convention_kt": kt(r.claimed_reduction_seed_t),
                     f"{k}.real_kt": kt(r.real_reduction_t),
                     f"{k}.total_kt": kt(r.total_t), f"{k}.ca_kt": kt(r.ca_t),
                     f"{k}.out_of_state_kt": kt(r.out_t), f"{k}.books_kt": kt(r.books_t),
                     f"{k}.imports_gwh": r.imports_mwh / 1e3,
                     f"{k}.exports_gwh": r.exports_mwh / 1e3,
                     f"{k}.export_emissions_kt": kt(r.export_emissions_t),
                     f"{k}.transit_upper_gwh": r.transit_upper_mwh / 1e3,
                     f"{k}.hurdle_cost_musd": r.hurdle_cost_usd / 1e6,
                     f"{k}.social_cost_musd": r.social_cost_usd / 1e6,
                     f"{k}.gap_closed": r.gap_closed})
    return Output(tables={"regime_compare": labelled(df, net), "table_a_clh": labelled(table_a, net),
                          "dispatch": labelled(disp, net)},
                  numbers=nums)


def dispatch_table(net: Network, res) -> pd.DataFrame:
    """Long table of dispatch by generator and period (with its hour and day block), each
    region's net imports and demand (for F6 and the app)."""
    flows = res.flows.to_numpy()
    rows = []
    for ri, region in enumerate(net.regions):
        into = (net.lines["to_region"] == region).to_numpy()
        out = (net.lines["from_region"] == region).to_numpy()
        net_imp = flows[into].sum(axis=0) - flows[out].sum(axis=0)
        for g in np.where(net.in_region(region))[0]:
            for t in range(net.T):
                rows.append({"region": region, "generator": net.gens.at[g, "name"],
                             "tech": net.gens.at[g, "tech"], "period": int(net.periods.at[t, "period"]),
                             "day_block": str(net.periods.at[t, "day_block"]),
                             "hour": int(net.periods.at[t, "hour"]),
                             "mw": float(res.dispatch.iat[g, t]),
                             "net_import_mw": float(net_imp[t]),
                             "demand_mw": float(net.load[ri, t])})
    df = pd.DataFrame(rows)
    df["policy"] = res.policy.row_id
    df["policy_label"] = f"{res.policy.label} at ${res.policy.tau:g}/t"
    return df


def clh_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table A, laid out like CLH Table 4. Changes are policy minus baseline, tCO2/day;
    the baseline books are the regime's rule applied to the no-policy dispatch."""
    rows = [
        ("Books A at no-policy dispatch [t]", df["books_baseline_t"]),
        ("Books A (CA plants + imports as accounted) [t]", df["books_t"]),
        ("  change (-E1) [t]", -df["E1_t"]),
        ("Total emissions [t]", df["total_t"]),
        ("  change vs no policy (-E2) [t]", -df["E2_t"]),
        ("Leakage, CLH [%] = 100(1 - E2/E1)", df["leakage_clh_pct"]),
        ("Import part of A [t]", df["books_imports_t"]),
        ("  change (-E3) [t]", -df["E3_t"]),
        ("Out-of-state emissions [t]", df["out_t"]),
        ("  change vs no policy (-E4) [t]", -df["E4_t"]),
        ("Reshuffling, CLH [%] = 100(1 - E4/E3)", df["reshuffling_clh_pct"]),
        ("Simple leakage ratio (out-of-state rise / CA cut)", df["leakage_simple"]),
    ]
    out = pd.DataFrame({name: vals.to_numpy() for name, vals in rows}, index=df["label"]).T
    out.index.name = "metric"
    return out.reset_index()


# ---------------------------------------------------------------------------
# E2 price_sweep
# ---------------------------------------------------------------------------
@experiment("price_sweep", "E2")
def e2_price_sweep(net: Network, cfg: dict, state: dict) -> Output:
    """Real totals and books vs tau for each regime."""
    opts = options_from_config(cfg)
    conv = cfg["policy"].get("baseline_import_attribution", "exporter_average")
    prices = grid(cfg["experiments"]["price_sweep"]["prices"])
    base = solve(net, Policy("none"), opts)
    rows = []
    for tau in prices:
        for pol in compare_policies(cfg, float(tau)):
            if pol.regime == "none":
                continue
            rows.append(metrics.compare(net, base, solve(net, pol, opts), scc(cfg, tau), conv))
    df = pd.DataFrame(rows)
    df["none_total_t"] = base.total_t
    nums = {"e2.none.total_kt": kt(base.total_t)}
    top = float(prices.max())
    for rid, g in df.groupby("id"):
        g = g.set_index("tau")
        nums[f"e2.{rid}.total_kt_tau{num_key(top)}"] = kt(g.at[top, "total_t"])
        nums[f"e2.{rid}.books_kt_tau{num_key(top)}"] = kt(g.at[top, "books_t"])
    return Output(tables={"price_sweep": labelled(df, net)}, numbers=nums)


# ---------------------------------------------------------------------------
# E3 mer_profile
# ---------------------------------------------------------------------------
def mer_policy(spec: dict, tau: float) -> Policy:
    regime = spec["regime"]
    return Policy(regime, 0.0 if regime == "none" else tau, float(spec.get("default_rate", 0.428)),
                  float(spec.get("reshuffle_share", 0.0)))


def mer_job(job: tuple) -> pd.DataFrame:
    """One (policy, MER variant) of E3. Module-level so a process pool can run it."""
    net, cfg, spec, tau, variant = job
    pol = mer_policy(spec, tau)
    ec = cfg["experiments"]["mer_profile"]
    df = metrics.mer_profile(net, pol, options_from_config(cfg), float(ec["delta_mw"]), variant=variant)
    df["policy_label"] = pol.label + ("" if pol.regime == "none" else f" at ${pol.tau:g}/t")
    return df


@experiment("mer_profile", "E3")
def e3_mer_profile(net: Network, cfg: dict, state: dict) -> Output:
    """Hourly MER of imports (up and down) under each configured policy at headline tau.
    Variants (config `variants`, default [full]): 'full' re-optimizes everything and is the
    primary measure (it feeds m-bar); 'hydro_fixed' holds hydro at its base schedule."""
    ec = cfg["experiments"]["mer_profile"]
    tau = headline(cfg)[0]
    variants = ec.get("variants", ["full"])
    jobs = [(net, cfg, spec, tau, v) for spec in ec["policies"] for v in variants]
    frames, nums = pmap(mer_job, jobs, cfg, state), {}
    primary = None
    for (_, _, spec, _, variant), df in zip(jobs, frames):
        pol = mer_policy(spec, tau)
        summ = metrics.mer_summary(df, net.weights)
        if variant != "full":
            nums.update({f"e3.{pol.row_id}.{variant}.{k}": v for k, v in summ.items()})
            continue
        nums.update({f"e3.{pol.row_id}.{k}": v for k, v in summ.items()})
        if primary is None or pol.regime == "first_deliverer":
            primary = (pol, summ)
    pol, summ = primary
    nums.update({f"e3.{k}": v for k, v in summ.items()})
    nums["e3.primary_policy"] = pol.row_id
    state.setdefault("mbar", {})[(pol.tau, pol.default_rate, pol.reshuffle_share)] = summ
    return Output(tables={"mer_profile": labelled(pd.concat(frames, ignore_index=True), net)},
                  numbers=nums)


# ---------------------------------------------------------------------------
# E4 default_rate_sweep
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# E4a approximation_error: how much the representative days distort SC(d)
# ---------------------------------------------------------------------------
@experiment("approximation_error", "E4a")
def e4a_approximation_error(net: Network, cfg: dict, state: dict) -> Output:
    """The d sweep on the configured network and on a finer one (e.g. 12 monthly days
    instead of 4 seasonal). The model's approximation error is the regret of acting on the
    coarse model: how much social cost the fine model says is lost at the coarse d*, as a
    share of the fine model's CA-only -> West-wide gap. Differences smaller than that can't
    be trusted, so it sets the d* near-best band. Unlike the largest
    disagreement over all d, it doesn't depend on where the d grid stops. It measures only
    the averaging error, so it's a lower bound."""
    ec = cfg["experiments"]["approximation_error"]
    tau, phi = float(ec["price"]), float(ec["reshuffle_share"])
    fine = load_network(resolve(ec["data_dir"]), label=net.label)
    k = float(cfg["data"].get("hurdle_scale", 1.0))
    if k != 1.0:
        fine = scale_hurdles(fine, k)
    jobs = [(net, cfg, tau, phi, False), (fine, cfg, tau, phi, False)]
    (sw_c, ca_c, ww_c, _, _), (sw_f, ca_f, ww_f, _, _) = pmap(sweep_job, jobs, cfg, state)
    gap = ca_c - ww_c
    gap_f = ca_f - ww_f
    inc_c = sw_c.set_index("d")["social_cost_usd"]
    inc_f = sw_f.set_index("d")["social_cost_usd"]
    diff = (inc_c - inc_c.min()) - (inc_f - inc_f.min())
    plateau_c = inc_c.index[inc_c <= inc_c.min() + metrics.EXACT_TOL * abs(inc_c.min())]
    plateau_f = inc_f.index[inc_f <= inc_f.min() + metrics.EXACT_TOL * abs(inc_f.min())]
    regret = float(inc_f.reindex(plateau_c).max() - inc_f.min())
    tol = regret / gap_f if gap_f > 0 else float("nan")
    state["model_error"] = {"tolerance": tol}
    table = pd.DataFrame({"d": inc_c.index, "sc_increment_coarse_usd": (inc_c - inc_c.min()).to_numpy(),
                          "sc_increment_fine_usd": (inc_f - inc_f.min()).reindex(inc_c.index).to_numpy(),
                          "difference_share_of_gap": (diff / gap).to_numpy()})
    return Output(tables={"approximation_error": labelled(table, net)},
                  numbers={"e4a.price": tau, "e4a.reshuffle_share": phi,
                           "e4a.fine_data": ec["data_dir"], "e4a.tolerance_share_of_gap": tol,
                           "e4a.regret_musd": regret / 1e6,
                           "e4a.coarse_d_star_exact": [float(plateau_c.min()), float(plateau_c.max())],
                           "e4a.fine_d_star_exact": [float(plateau_f.min()), float(plateau_f.max())],
                           "e4a.max_increment_difference_share_of_gap":
                               float(diff.abs().max() / gap) if gap > 0 else float("nan"),
                           "e4a.gap_musd": gap / 1e6, "e4a.fine_gap_musd": gap_f / 1e6})


def sweep_job(job: tuple) -> tuple:
    """One (network, tau, phi) unit of work for E4/E5: the d sweep, the gap-closed
    benchmarks (as social costs under the configured friction treatment, and as parts so
    other treatments can be scored without new solves) and, if asked, m-bar.
    Module-level so a process pool can run it."""
    net, cfg, tau, phi, want_mbar = job
    opts = options_from_config(cfg)
    s = scc(cfg, tau)
    share = friction(cfg)[1]
    bench = metrics.benchmark_parts(net, opts, tau, s)
    sc_ca, sc_ww = metrics.sc_of(bench["ca"], s, share), metrics.sc_of(bench["ww"], s, share)
    sw = metrics.sweep_default_rate(net, opts, tau, phi, rate_grid(cfg), s, share)
    mb = None
    if want_mbar:
        d0 = float(cfg["policy"]["default_rate"])
        delta = float(cfg["experiments"].get("mer_profile", {}).get("delta_mw", 100))
        df = metrics.mer_profile(net, Policy("first_deliverer", tau, d0, phi), opts, delta)
        mb = metrics.mer_summary(df, net.weights)
    return sw, sc_ca, sc_ww, mb, bench


def n_workers(cfg: dict) -> int:
    """outputs.workers: 'auto' (default) = up to 8 processes, leaving one core free; 1 = serial."""
    w = cfg.get("outputs", {}).get("workers", "auto")
    if w == "auto":
        return max(1, min(8, (os.cpu_count() or 2) - 1))
    return max(1, int(w))


def pmap(fn: Callable, jobs: list, cfg: dict, state: dict) -> list:
    """Map `fn` over `jobs`, in a process pool shared by all experiments of a run. If a
    worker dies (e.g. the machine runs out of memory), finish the jobs serially instead."""
    if n_workers(cfg) <= 1 or len(jobs) <= 1 or state.get("pool_broken"):
        return [fn(j) for j in jobs]
    if "pool" not in state:
        state["pool"] = ProcessPoolExecutor(max_workers=n_workers(cfg))
    try:
        return list(state["pool"].map(fn, jobs))
    except BrokenProcessPool:
        print("  warning: a worker process died; finishing the remaining sweeps serially",
              flush=True)
        state.pop("pool").shutdown(wait=False, cancel_futures=True)
        state["pool_broken"] = True
        return [fn(j) for j in jobs]


@experiment("default_rate_sweep", "E4")
def e4_default_rate_sweep(net: Network, cfg: dict, state: dict) -> Output:
    """Grid over d x phi x tau: social cost, real emissions, books; d*, d*_E, m-bar, gap closed."""
    ec = cfg["experiments"]["default_rate_sweep"]
    d0 = float(cfg["policy"]["default_rate"])
    band = cfg["policy"].get("carb_band", [])
    tol, basis = d_star_tolerance(cfg, state)
    mbar = state.setdefault("mbar", {})
    keys = [(float(tau), float(phi)) for tau in ec["prices"] for phi in ec["reshuffle_shares"]]
    jobs = [(net, cfg, tau, phi, phi == 0.0 and (tau, d0, 0.0) not in mbar) for tau, phi in keys]
    sweeps, summaries, nums = [], [], {}
    treatment = friction(cfg)[0]
    k_now = float(cfg.get("data", {}).get("hurdle_scale", 1.0))
    alt_rows = []
    for (tau, phi), (sw, sc_ca, sc_ww, mb, bench) in zip(keys, pmap(sweep_job, jobs, cfg, state)):
        if mb is not None:
            mbar[(tau, d0, phi)] = mb
        summ = metrics.d_star_summary(sw, sc_ca, sc_ww, tol, d0, band, basis=basis)
        if phi == 0.0:
            mb = mbar[(tau, d0, phi)]
            summ.update({"m_bar": mb["mer_import_weighted"], "m_bar_up": mb["mer_up_weighted"],
                         "m_bar_down": mb["mer_down_weighted"]})
        sweeps.append(sw)
        summaries.append({"tau": tau, "phi": phi, "scc": scc(cfg, tau), **summ})
        state.setdefault("e4_sweeps", {})[(tau, phi)] = (sw, sc_ca, sc_ww, bench)
        k = f"e4.tau{num_key(tau)}.phi{num_key(phi)}"
        # The same sweep under the other friction treatments (no new solves).
        s_tau = scc(cfg, tau)
        for t in metrics.FRICTION_TREATMENTS:
            sh = metrics.friction_share(t, k_now)
            alt = metrics.d_star_summary(metrics.resocial(sw, s_tau, sh), metrics.sc_of(bench["ca"], s_tau, sh),
                                         metrics.sc_of(bench["ww"], s_tau, sh), tol, d0, band, basis=basis)
            alt_rows.append({"tau": tau, "phi": phi, "treatment": t, "share": sh, "configured": t == treatment,
                             **{c: alt[c] for c in ("d_star_exact_lo", "d_star_exact_hi", "d_star_lo",
                                                    "d_star_hi", "gap_closed", "gap_closed_reference")}})
            if t != treatment:
                for c in ("d_star_exact_lo", "d_star_exact_hi", "gap_closed", "gap_closed_reference"):
                    nums[f"{k}.friction_{t}.{c}"] = alt[c]
        for key in ("d_star_lo", "d_star_hi", "d_star_exact_lo", "d_star_exact_hi",
                    "d_star_E_lo", "d_star_E_hi", "gap_closed", "gap_closed_reference",
                    "gap_closed_band0", "gap_closed_band1", "m_bar", "m_bar_up", "m_bar_down",
                    "abatement_cost_band0_usd_per_t", "abatement_cost_band1_usd_per_t"):
            if key in summ:
                nums[f"{k}.{key}"] = summ[key]
        nums[f"{k}.total_kt_at_reference"] = kt(summ["total_at_reference_t"])
        nums[f"{k}.total_kt_min"] = kt(summ["total_min_t"])
        nums[f"{k}.sc_spread_kusd"] = summ["sc_spread_usd"] / 1e3
        nums[f"{k}.first_best_gap_kusd"] = (sc_ca - sc_ww) / 1e3
        nums[f"{k}.d_star_mid_vs_reference_pct"] = 100 * (
            (summ["d_star_exact_lo"] + summ["d_star_exact_hi"]) / 2 / d0 - 1)
    nums["e4.reference_d"] = d0
    nums["e4.d_star_tolerance"] = tol
    nums["e4.d_star_tolerance_basis"] = basis
    nums["e4.d_star_tolerance_source"] = state.get("tolerance_source", "config")
    nums["e4.trade_friction_in_social_cost"] = treatment
    sens = ec.get("tolerance_sensitivity", [])
    if sens and basis == "gap":
        rows = []
        for (tau, phi), (sw, sc_ca, sc_ww, _) in state["e4_sweeps"].items():
            for v in sens:
                s = metrics.d_star_summary(sw, sc_ca, sc_ww, float(v), d0, band, basis="gap")
                rows.append({"tau": tau, "phi": phi, "tolerance_share_of_gap": float(v),
                             "d_star_lo": s["d_star_lo"], "d_star_hi": s["d_star_hi"]})
        state["tolerance_sensitivity"] = pd.DataFrame(rows)
    tables = {"default_rate_sweep": labelled(pd.concat(sweeps, ignore_index=True), net),
              "d_star": labelled(pd.DataFrame(summaries), net),
              "d_star_by_friction_treatment": labelled(pd.DataFrame(alt_rows), net)}
    if "tolerance_sensitivity" in state:
        tables["d_star_tolerance_sensitivity"] = labelled(state["tolerance_sensitivity"], net)
    return Output(tables=tables, numbers=nums)


# ---------------------------------------------------------------------------
# E4b scc_sweep: the best d as a function of the social cost of carbon
# ---------------------------------------------------------------------------
@experiment("scc_sweep", "E4b")
def e4b_scc_sweep(net: Network, cfg: dict, state: dict) -> Output:
    """Exact d*(tau_s) from E4's sweeps (parametric LP: social cost is linear in tau_s, so
    no new dispatch solves), break-even tau_s for the CARB band vs 0.428, and gap closed
    at d* on a tau_s grid (one West-wide solve per grid point)."""
    if "e4_sweeps" not in state:
        raise ValueError("scc_sweep needs default_rate_sweep (E4) in the same run")
    ec = cfg["experiments"]["scc_sweep"]
    opts = options_from_config(cfg)
    d0 = float(cfg["policy"]["default_rate"])
    band = cfg["policy"].get("carb_band", [])
    share = friction(cfg)[1]
    grid_s = grid(ec["scc"])
    env_rows, gap_rows, nums = [], [], {}
    for (tau, phi), (sw, sc_ca, sc_ww, _) in state["e4_sweeps"].items():
        env = metrics.scc_envelope(sw, scc_max=float(grid_s.max()))
        env_rows.append(env.assign(tau=tau, phi=phi))
        k = f"e4b.tau{num_key(tau)}.phi{num_key(phi)}"
        for i, x in enumerate(band):
            value, kind = metrics.break_even(sw, d0, x)
            nums[f"{k}.break_even_scc_band{i}_vs_reference"] = value
            nums[f"{k}.break_even_scc_band{i}_vs_reference_kind"] = kind
        nums[f"{k}.d_star_at_scc0"] = [float(env.iloc[0]["d_lo"]), float(env.iloc[0]["d_hi"])]
        if phi != 0.0:
            continue
        ca = solve(net, Policy("ca_only", tau), opts)
        ref = sw.iloc[int(np.argmin(np.abs(sw["d"] - d0)))]
        for s in grid_s:
            row = env[(env["scc_lo"] <= s) & (s < env["scc_hi"])]
            row = row.iloc[0] if len(row) else env.iloc[-1]
            ww = solve(net, Policy("west_wide", float(s)), opts)
            sc_star = row["gen_cost_usd"] + s * row["total_t"]       # envelope "gen" = cost_usd
            gap = ca.social_cost(s, share) - ww.social_cost(s, share)
            gap_rows.append({"tau": tau, "scc": float(s), "d_lo": row["d_lo"], "d_hi": row["d_hi"],
                             "gap_closed": (ca.social_cost(s, share) - sc_star) / gap if gap > 0 else np.nan,
                             "gap_closed_reference": (ca.social_cost(s, share) - ref["cost_usd"] - s * ref["total_t"]) / gap
                             if gap > 0 else np.nan})
    gaps = pd.DataFrame(gap_rows)
    for tau, g in gaps.groupby("tau"):
        nums[f"e4b.tau{num_key(tau)}.d_star_range_over_scc"] = [float(g["d_lo"].min()), float(g["d_hi"].max())]
    nums["e4b.scc_grid"] = [float(grid_s.min()), float(grid_s.max())]
    return Output(tables={"scc_envelope": labelled(pd.concat(env_rows, ignore_index=True), net),
                          "scc_sweep": labelled(gaps, net)}, numbers=nums)


# ---------------------------------------------------------------------------
# E5 robustness
# ---------------------------------------------------------------------------
@experiment("robustness", "E5")
def e5_robustness(net: Network, cfg: dict, state: dict) -> Output:
    """One-at-a-time scaling of gas price, coal price, hydro energy, line capacity.
    Reports d*, m-bar and gap closed for each scenario (Table B)."""
    ec = cfg["experiments"]["robustness"]
    tau, phi = float(ec["price"]), float(ec["reshuffle_share"])
    tol, basis = d_star_tolerance(cfg, state)
    d0 = float(cfg["policy"]["default_rate"])
    band = cfg["policy"].get("carb_band", [])
    k_now = float(cfg["data"].get("hurdle_scale", 1.0))
    if "trade_friction" in ec["factors"] and k_now <= 0:
        raise ValueError("the trade_friction factor needs data.hurdle_scale > 0")
    scenarios = [("base", "base", 1.0)]
    for name, levels in ec["factors"].items():
        if name == "trade_friction":     # absolute levels k of the friction dial
            scenarios += [(f"trade_friction_k{num_key(float(k))}", name, float(k)) for k in levels
                          if float(k) != k_now]
            continue
        if name not in SCALERS:
            raise ValueError(f"unknown robustness factor '{name}'; known: {sorted(SCALERS)} + trade_friction")
        scenarios += [(f"{name}_x{num_key(float(k))}", name, float(k)) for k in levels if k != 1.0]
    # The base scenario reuses E4's sweep and E3's m-bar when they match tau and phi.
    done = {}
    cached = state.get("e4_sweeps", {}).get((tau, phi))
    if cached and (tau, d0, phi) in state.get("mbar", {}):
        sw_c, ca_c, ww_c, bench_c = cached
        done["base"] = (sw_c, ca_c, ww_c, state["mbar"][(tau, d0, phi)], bench_c)
    todo = [sc for sc in scenarios if sc[0] not in done]
    def scenario_net(f, lv):
        if f == "base":
            return net
        if f == "trade_friction":
            return scale_hurdles(net, lv / k_now)
        return SCALERS[f](net, lv)
    jobs = [(scenario_net(f, lv), cfg, tau, phi, True) for _, f, lv in todo]
    done.update({sid: out for (sid, _, _), out in zip(todo, pmap(sweep_job, jobs, cfg, state))})
    rows, sweeps = [], []
    for sid, factor, level in scenarios:
        sw, sc_ca, sc_ww, mb = done[sid][:4]
        summ = metrics.d_star_summary(sw, sc_ca, sc_ww, tol, d0, band, basis=basis)
        rows.append({"scenario": sid, "factor": factor, "level": level, **summ,
                     "m_bar": mb["mer_import_weighted"], "m_bar_up": mb["mer_up_weighted"],
                     "m_bar_down": mb["mer_down_weighted"]})
        sweeps.append(sw.assign(scenario=sid))
    df = pd.DataFrame(rows)
    nums = {"e5.price": tau, "e5.reshuffle_share": phi,
            "e5.d_star_range": [float(df.d_star_lo.min()), float(df.d_star_hi.max())],
            "e5.d_star_exact_range": [float(df.d_star_exact_lo.min()), float(df.d_star_exact_hi.max())],
            "e5.m_bar_range": [float(df.m_bar.min()), float(df.m_bar.max())],
            "e5.gap_closed_range": [float(df.gap_closed.min()), float(df.gap_closed.max())]}
    for r in df.itertuples():
        for key in ("d_star_lo", "d_star_hi", "d_star_exact_lo", "d_star_exact_hi", "m_bar",
                    "gap_closed", "gap_closed_reference"):
            nums[f"e5.{r.scenario}.{key}"] = getattr(r, key)
    return Output(tables={"robustness": labelled(df, net),
                          "robustness_sweeps": labelled(pd.concat(sweeps, ignore_index=True), net)},
                  numbers=nums)
