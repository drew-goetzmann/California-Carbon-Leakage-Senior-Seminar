"""Metrics: real and accounted emissions, claimed vs. real reductions, CLH leakage
and reshuffling, the simple leakage ratio, social cost, MER of imports, and d*.

Conventions (recorded in every run's outputs):
- Imports are gross flows into the regulated region (MATH (6)).
- "CA-attributed" emissions R = CA plants + emissions attributed to imports. A regime that
  accounts imports uses its own attribution (claimed at plant rates, unspecified at d);
  otherwise, and always in the no-policy baseline, imports are attributed at the
  out-of-state generation-weighted average rate in each period (`exporter_average`). CLH
  §4.2.3 apply one such definition to every design "for consistency"; we do the same.
  With several exporting regions, `exporter_flow_weighted` averages each region's rate by
  its flow into the regulated region in that period (first hop; pooled when nothing flows).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .data import Network, restrict_blocks
from .model import Infeasible, ModelOptions, Result, UnservedLoad, solve
from .policies import Policy

CONVENTIONS = ("exporter_average", "exporter_flow_weighted", "seed_legacy")

# How much of the trade friction (line hurdle payments) social cost counts as a real cost.
#   all:    every hurdle payment. Social cost then equals the LP objective at tau = tau_s, so
#           the West-wide benchmark is the true social-cost minimum.
#   excess: only the calibrated excess over published tariffs, a share 1 - 1/k of payments
#           (tariffs themselves treated as transfers to transmission owners).
#   none:   no hurdle payments (all treated as transfers).
FRICTION_TREATMENTS = ("all", "excess", "none")


def friction_share(treatment: str, k: float) -> float:
    if treatment == "all":
        return 1.0
    if treatment == "excess":
        return max(0.0, 1.0 - 1.0 / k) if k > 0 else 0.0
    if treatment == "none":
        return 0.0
    raise ValueError(f"unknown trade-friction treatment '{treatment}'; known: {FRICTION_TREATMENTS}")


# ---------------------------------------------------------------------------
# Attribution and reductions
# ---------------------------------------------------------------------------
def exporter_average_rate(net: Network, res: Result) -> np.ndarray:
    """Out-of-state generation-weighted average emission rate in each period, tCO2/MWh."""
    out = ~net.is_regulated
    P = res.dispatch.to_numpy()[out]
    gen = P.sum(axis=0)
    return np.divide(net.rate[out] @ P, gen, out=np.zeros_like(gen), where=gen > 1e-9)


def exporter_flow_weighted_rate(net: Network, res: Result) -> np.ndarray:
    """Each exporting region's generation-weighted rate, averaged by that region's flow
    into the regulated region in each period. Falls back to the pooled rate where nothing
    flows in or a region has no generation. Equals the pooled rate with one exporter."""
    pooled = exporter_average_rate(net, res)
    P = res.dispatch.to_numpy()
    F = res.flows.to_numpy()
    num = np.zeros(net.T)
    den = np.zeros(net.T)
    for r in net.outside:
        into = ((net.lines["from_region"] == r) & (net.lines["to_region"] == net.regulated)).to_numpy()
        f = F[into].sum(axis=0)
        m = net.in_region(r)
        gen = P[m].sum(axis=0)
        rate = np.divide(net.rate[m] @ P[m], gen, out=pooled.copy(), where=gen > 1e-9)
        num += f * rate
        den += f
    return np.divide(num, den, out=pooled.copy(), where=den > 1e-9)


def exporter_average_import_t(net: Network, res: Result, convention: str = "exporter_average") -> float:
    rate = (exporter_flow_weighted_rate(net, res) if convention == "exporter_flow_weighted"
            else exporter_average_rate(net, res))
    return float((rate * res.imports) @ res.weights)


def accounts_imports(res: Result) -> bool:
    return any(k.startswith("imports") for k in res.books_parts)


def import_attribution_t(net: Network, res: Result, convention: str = "exporter_average") -> float:
    """Emissions attributed to imports: the regime's own import accounting if it has one,
    else the exporter-average convention."""
    return res.books_imports_t if accounts_imports(res) else exporter_average_import_t(net, res, convention)


def baseline_import_t(net: Network, base: Result, pol: Policy, convention: str) -> float:
    """Baseline (tau = 0) import attribution. `exporter_average`: out-of-state average rate
    in each period. `seed_legacy`: the seed's rule, d x imports when phi = 0
    (importer_default) and the exporter average otherwise."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown baseline_import_attribution '{convention}'")
    phi0 = pol.regime == "importer_default" or (
        pol.regime == "first_deliverer" and pol.reshuffle_share == 0.0)
    if convention == "seed_legacy" and phi0:
        return pol.default_rate * base.imports_mwh
    return exporter_average_import_t(net, base, convention)


def baseline_books_t(net: Network, base: Result, res: Result, convention: str) -> float:
    """A(baseline): the policy's accounting rule (its parts, from `res`) applied to the
    no-policy dispatch, with nobody tagging (the 'claimed reduction')."""
    parts = res.books_parts
    total = 0.0
    if "in_state" in parts:
        total += base.ca_t
    if "out_of_state" in parts:
        total += base.out_t
    if accounts_imports(res):
        total += baseline_import_t(net, base, res.policy, convention)
    return total


MIN_SHARE = 0.01   # a ratio is reported only if its denominator exceeds 1% of its baseline


def ratio_pct(num: float, den: float, baseline: float) -> float:
    """100 (1 - num/den), or NaN when den is too small for the ratio to mean anything."""
    return 100 * (1 - num / den) if den > MIN_SHARE * abs(baseline) and den > 0 else np.nan


def compare(net: Network, base: Result, res: Result, scc: float,
            convention: str = "exporter_average", share: float = 0.0) -> dict:
    """Every §4 metric for one policy result against the no-policy baseline.

    CLH §4.2.3: E1 = drop in regulated emissions as accounted (= the claimed
    reduction, A(baseline) - A(policy)), E2 = drop in total emissions, E3 = drop in the
    part of A attributed to imports, E4 = drop in out-of-state emissions. Leakage and
    reshuffling are NaN when E1 or E3 is under 1% of its baseline (the ratio is then
    ill-conditioned) or when the regime does not account imports (E3).
    The *_attributed variants apply CLH's 'for consistency' reading to every regime:
    imports a regime does not account are attributed at the exporter average."""
    pol = res.policy
    a_base = baseline_books_t(net, base, res, convention)
    a_base_seed = baseline_books_t(net, base, res, "seed_legacy")
    claimed = 0.0 if res.carbon_price == 0 else a_base - res.books_t
    claimed_seed = 0.0 if res.carbon_price == 0 else a_base_seed - res.books_t

    imp_base = baseline_import_t(net, base, pol, convention)
    e1 = claimed
    e2 = base.total_t - res.total_t
    e3 = imp_base - res.books_imports_t if accounts_imports(res) else np.nan
    e4 = base.out_t - res.out_t
    # CLH-attributed variant: CA plants + imports attributed (exporter average if unaccounted)
    attr_base = imp_base if accounts_imports(res) else exporter_average_import_t(net, base, convention)
    attr_pol = import_attribution_t(net, res, convention)
    e1_attr = (base.ca_t + attr_base) - (res.ca_t + attr_pol)
    e3_attr = attr_base - attr_pol
    ca_cut = base.ca_t - res.ca_t
    out_rise = res.out_t - base.out_t
    return {
        "id": pol.row_id, "label": pol.label, "regime": pol.regime, "tau": res.carbon_price,
        "default_rate": pol.default_rate, "reshuffle_share": pol.reshuffle_share,
        "total_t": res.total_t, "ca_t": res.ca_t, "out_t": res.out_t,
        "books_t": res.books_t, "books_imports_t": res.books_imports_t,
        "imports_mwh": res.imports_mwh, "exports_mwh": res.exports_mwh,
        "gen_cost_usd": res.gen_cost, "social_cost_usd": res.social_cost(scc, share),
        "ca_attributed_t": res.ca_t + attr_pol, "imports_attributed_t": attr_pol,
        "real_reduction_t": e2, "claimed_reduction_t": claimed,
        "claimed_reduction_seed_t": claimed_seed,
        "ca_cut_t": ca_cut, "out_rise_t": out_rise,
        "leakage_simple": out_rise / ca_cut if ca_cut > MIN_SHARE * base.ca_t else np.nan,
        "books_baseline_t": a_base, "imports_books_baseline_t": imp_base,
        "E1_t": e1, "E2_t": e2, "E3_t": e3, "E4_t": e4,
        "leakage_clh_pct": ratio_pct(e2, e1, a_base),
        "reshuffling_clh_pct": ratio_pct(e4, e3, imp_base) if np.isfinite(e3) else np.nan,
        "E1_attributed_t": e1_attr, "E3_attributed_t": e3_attr,
        "leakage_clh_attributed_pct": ratio_pct(e2, e1_attr, base.ca_t + attr_base),
        "reshuffling_clh_attributed_pct": ratio_pct(e4, e3_attr, attr_base),
        "price_ca_avg": float(np.average(res.prices.loc[net.regulated], weights=res.weights)),
        "export_emissions_t": export_emissions_t(net, res),
        "transit_upper_mwh": float(np.minimum(res.imports, res.exports) @ res.weights),
        "hurdle_cost_usd": res.hurdle_cost,
        "convention": convention,
    }


def export_emissions_t(net: Network, res: Result) -> float:
    """Emissions behind the regulated region's exports, at its own generation-weighted
    average rate in each period (already inside its plants' emissions)."""
    m = net.is_regulated
    P = res.dispatch.to_numpy()[m]
    gen = P.sum(axis=0)
    rate = np.divide(net.rate[m] @ P, gen, out=np.zeros_like(gen), where=gen > 1e-9)
    return float((rate * res.exports) @ res.weights)


# ---------------------------------------------------------------------------
# Marginal emission rate of imports (MATH P4)
# ---------------------------------------------------------------------------
MER_VARIANTS = ("full", "hydro_fixed")


def hydro_fixed(net: Network, base: Result) -> Network:
    """Budgeted generators (hydro) held at most at their base schedule, budgets dropped.
    One more MWh of imports can then move only other plants, in that hour. The base schedule stays feasible and optimal, so the base doesn't move."""
    budgeted = np.isfinite(net.energy).any(axis=1)
    if not budgeted.any():
        return net
    cap = net.cap[budgeted][:, None]
    P = base.dispatch.to_numpy()[budgeted]
    avail = net.avail.copy()
    avail[budgeted] = np.clip(np.divide(P, cap, out=np.zeros_like(P), where=cap > 0), 0.0, 1.0)
    gens = net.gens.copy()
    gens.loc[budgeted, "energy_mwh_per_day"] = np.nan
    budgets = None if net.budgets is None else np.where(budgeted[:, None], np.nan, net.budgets)
    return replace(net, gens=gens, avail=avail, budgets=budgets)


def mer_profile(net: Network, pol: Policy, opts: ModelOptions, delta: float,
                base: Result | None = None, variant: str = "full") -> pd.DataFrame:
    """Re-solve with net imports in period t forced to N*_t +/- delta, policy fixed.
    MER_t^+/- = +/-(E_out(+/-) - E_out*) / (w_t delta). NaN where the forced point is
    infeasible (e.g. the import line already binds) or would shed load.

    Each period is solved on its own day block: with a carbon price the LP separates by
    block, so this is exact and much faster. `variant` 'full' lets every plant re-optimize
    (hydro shifts water across hours); 'hydro_fixed' caps budgeted plants at their base
    schedule (MER of that hour alone)."""
    if variant not in MER_VARIANTS:
        raise ValueError(f"unknown MER variant '{variant}'")
    if pol.cap is not None:
        raise ValueError("mer_profile needs a carbon price, not a cap")
    rows = []
    for b in net.blocks:
        sub = restrict_blocks(net, [b])
        sub_base = base if (sub is net and base is not None) else solve(sub, pol, opts)
        if variant == "hydro_fixed":
            fixed = hydro_fixed(sub, sub_base)
            fixed_base = solve(fixed, pol, opts)
            if abs(fixed_base.objective - sub_base.objective) > 1e-6 * max(1.0, abs(sub_base.objective)):
                raise RuntimeError(f"hydro-fixed base differs from the full base in block {b}")
            sub, sub_base = fixed, fixed_base
        net_imp = sub_base.imports - sub_base.exports
        w = sub.weights
        for t in range(sub.T):
            row = {"policy": pol.row_id, "variant": variant, "period": int(sub.periods.at[t, "period"]),
                   "day_block": str(sub.periods.at[t, "day_block"]),
                   "hour": int(sub.periods.at[t, "hour"]), "imports_mw": float(sub_base.imports[t]),
                   "net_imports_mw": float(net_imp[t])}
            for sign, tag in ((1, "up"), (-1, "down")):
                row[f"{tag}_status"] = "ok"
                try:
                    r = solve(sub, pol, opts, fix_net_import={t: float(net_imp[t] + sign * delta)})
                    row[f"mer_{tag}"] = sign * (r.out_t - sub_base.out_t) / (w[t] * delta)
                    row[f"mer_total_{tag}"] = sign * (r.total_t - sub_base.total_t) / (w[t] * delta)
                except (Infeasible, UnservedLoad) as exc:
                    row[f"mer_{tag}"] = row[f"mer_total_{tag}"] = np.nan
                    row[f"{tag}_status"] = "infeasible" if isinstance(exc, Infeasible) else "shed"
            rows.append(row)
    df = pd.DataFrame(rows).sort_values("period", kind="mergesort").reset_index(drop=True)
    df["mer"] = df[["mer_up", "mer_down"]].mean(axis=1, skipna=True)
    df["mer_total"] = df[["mer_total_up", "mer_total_down"]].mean(axis=1, skipna=True)
    return df


def import_weighted(df: pd.DataFrame, col: str, w: np.ndarray) -> float:
    """m-bar = sum_t w_t I*_t MER_t / sum_t w_t I*_t over periods where MER_t exists."""
    v = df[col].to_numpy(float)
    wt = w * df["imports_mw"].to_numpy(float)
    ok = np.isfinite(v) & (wt > 0)
    return float(np.sum(wt[ok] * v[ok]) / np.sum(wt[ok])) if ok.any() else np.nan


def mer_summary(df: pd.DataFrame, w: np.ndarray) -> dict:
    return {"mer_import_weighted": import_weighted(df, "mer", w),
            "mer_up_weighted": import_weighted(df, "mer_up", w),
            "mer_down_weighted": import_weighted(df, "mer_down", w),
            "mer_total_import_weighted": import_weighted(df, "mer_total", w),
            "mer_min": float(df["mer"].min()), "mer_max": float(df["mer"].max()),
            "hours_up_infeasible": int(df["mer_up"].isna().sum()),
            "hours_down_infeasible": int(df["mer_down"].isna().sum())}


# ---------------------------------------------------------------------------
# Default-rate sweep and d*
# ---------------------------------------------------------------------------
def sweep_default_rate(net: Network, opts: ModelOptions, tau: float, phi: float,
                       rates, scc: float, share: float = 0.0) -> pd.DataFrame:
    """Solve first_deliverer at each d. `cost_usd` = generation cost + share x hurdle
    payments (the cost part of social cost); social cost adds tau_s x emissions."""
    rows = []
    for d in rates:
        r = solve(net, Policy("first_deliverer", tau, float(d), phi), opts)
        rows.append({"tau": tau, "phi": phi, "d": float(d), "social_cost_usd": r.social_cost(scc, share),
                     "gen_cost_usd": r.gen_cost, "hurdle_cost_usd": r.hurdle_cost,
                     "cost_usd": r.gen_cost + share * r.hurdle_cost, "total_t": r.total_t,
                     "ca_t": r.ca_t, "out_t": r.out_t, "books_t": r.books_t,
                     "imports_mwh": r.imports_mwh})
    return pd.DataFrame(rows)


def resocial(sweep: pd.DataFrame, scc: float, share: float) -> pd.DataFrame:
    """The same sweep scored with another friction share (no new solves)."""
    cost = sweep["gen_cost_usd"] + share * sweep["hurdle_cost_usd"]
    return sweep.assign(cost_usd=cost, social_cost_usd=cost + scc * sweep["total_t"])


def argmin_interval(d: np.ndarray, y: np.ndarray, rel_tol: float,
                    abs_tol: float | None = None) -> tuple[float, float, bool]:
    """Grid points with y <= min + rel_tol*|min| (or min + abs_tol when given):
    (lo, hi, contiguous)."""
    m = np.nanmin(y)
    ok = y <= m + (abs_tol if abs_tol is not None else rel_tol * abs(m))
    idx = np.where(ok)[0]
    return float(d[idx[0]]), float(d[idx[-1]]), bool(idx[-1] - idx[0] + 1 == len(idx))


EXACT_TOL = 1e-6   # relative; numerical ties on the step function SC(d)


def d_star_summary(sweep: pd.DataFrame, sc_ca_only: float, sc_west_wide: float,
                   tolerance: float, reference_d: float, band=(), basis: str = "total") -> dict:
    """d* interval (near-best band and exact ties), d*_E, and gap closed; plus social cost
    and gap closed at the reference rate (0.428) and the CARB band ends, which the
    sweep grid includes exactly. The band holds every d whose social cost is within
    `tolerance` of the minimum: a share of total social cost (basis 'total', v1) or of the
    CA-only -> West-wide gap (basis 'gap', v2)."""
    s = sweep.sort_values("d")
    d, sc, em = s["d"].to_numpy(), s["social_cost_usd"].to_numpy(), s["total_t"].to_numpy()
    gap = sc_ca_only - sc_west_wide
    if basis == "gap":      # no positive gap or no tolerance: the band is the exact plateau
        ok = gap > 0 and np.isfinite(tolerance)
        lo, hi, contig = argmin_interval(d, sc, EXACT_TOL if not ok else 0.0,
                                         abs_tol=tolerance * gap if ok else None)
    else:
        lo, hi, contig = argmin_interval(d, sc, tolerance)
    xlo, xhi, xcontig = argmin_interval(d, sc, EXACT_TOL)
    elo, ehi, _ = argmin_interval(d, em, EXACT_TOL)
    sc_min = float(sc.min())

    def closed(v):
        return (sc_ca_only - v) / gap if gap > 0 else np.nan

    def at(x):
        return int(np.argmin(np.abs(d - x)))

    out = {"d_star_lo": lo, "d_star_hi": hi, "d_star_contiguous": contig,
           "d_star_exact_lo": xlo, "d_star_exact_hi": xhi, "d_star_exact_contiguous": xcontig,
           "d_star_E_lo": elo, "d_star_E_hi": ehi,
           "sc_min_usd": sc_min, "sc_ca_only_usd": sc_ca_only, "sc_west_wide_usd": sc_west_wide,
           "gap_closed": closed(sc_min), "sc_spread_usd": float(sc.max() - sc_min),
           "total_min_t": float(em.min()),
           "reference_d": float(d[at(reference_d)]),
           "sc_at_reference_usd": float(sc[at(reference_d)]),
           "total_at_reference_t": float(em[at(reference_d)]),
           "gap_closed_reference": closed(sc[at(reference_d)])}
    gc = s["cost_usd" if "cost_usd" in s else "gen_cost_usd"].to_numpy()
    i_star = int(np.argmin(sc))
    for i, x in enumerate(band):
        out[f"gap_closed_band{i}"] = closed(sc[at(x)])
        out[f"total_at_band{i}_t"] = float(em[at(x)])
        # $/t of real abatement bought by moving d from d* to this band point: the tau_s
        # above which the band point would beat d*
        cut = em[i_star] - em[at(x)]
        out[f"abatement_cost_band{i}_usd_per_t"] = (
            float((gc[at(x)] - gc[i_star]) / cut) if cut > 1.0 else np.nan)
    return out


def scc_envelope(sweep: pd.DataFrame, scc_max: float = 1000.0) -> pd.DataFrame:
    """Exact best default rate as a function of the social cost of carbon tau_s.

    The dispatch doesn't depend on tau_s (only on tau, d, phi), so for each swept d the
    social cost is a line in tau_s: G(d) + tau_s * E(d). The best d over tau_s follows the
    lower envelope of these lines: parametric LP, solved exactly with no new solves.
    Returns one row per tau_s interval: [scc_lo, scc_hi), the d interval that is optimal
    there, and its generation cost and emissions."""
    s = sweep.sort_values("d")
    cost = s["cost_usd" if "cost_usd" in s else "gen_cost_usd"]
    pts = (s.assign(G=cost.round(3), E=s["total_t"].round(6))
           .groupby(["G", "E"])["d"].agg(["min", "max"]).reset_index())
    G, E = pts["G"].to_numpy(), pts["E"].to_numpy()
    i = int(np.lexsort((E, G))[0])                       # cheapest at tau_s = 0, then cleanest
    lo, rows = 0.0, []
    while True:
        cand = [(float((G[j] - G[i]) / (E[i] - E[j])), E[j], j) for j in range(len(G)) if E[j] < E[i] - 1e-9]
        cand = [c for c in cand if c[0] >= lo - 1e-9]
        nxt = min(cand) if cand else None
        hi = min(nxt[0], scc_max) if nxt else scc_max
        rows.append({"scc_lo": lo, "scc_hi": hi, "d_lo": float(pts.at[i, "min"]),
                     "d_hi": float(pts.at[i, "max"]), "gen_cost_usd": float(G[i]),   # incl. counted friction
                     "total_t": float(E[i])})
        if nxt is None or nxt[0] >= scc_max:
            break
        lo, i = nxt[0], nxt[2]
    return pd.DataFrame(rows)


def break_even(sweep: pd.DataFrame, d_from: float, d_to: float) -> tuple[float, str]:
    """When does d_to beat d_from as tau_s varies? Returns (threshold tau_s, kind):
    'above'  d_to cuts emissions at extra cost: it wins for tau_s above the threshold;
    'below'  d_to emits more but costs less: it wins for tau_s below the threshold;
    'never'  d_to costs at least as much and cuts nothing (dominated): no threshold;
    'always' d_to costs no more and emits no more: no threshold."""
    s = sweep.set_index("d")
    col = "cost_usd" if "cost_usd" in s else "gen_cost_usd"
    i = s.index[np.argmin(np.abs(s.index - d_from))]
    j = s.index[np.argmin(np.abs(s.index - d_to))]
    cut = s.at[i, "total_t"] - s.at[j, "total_t"]
    extra = s.at[j, col] - s.at[i, col]
    if cut > 1.0:
        return (float(extra / cut), "above") if extra > 0 else (np.nan, "always")
    if cut < -1.0:
        return (float(extra / cut), "below") if extra < 0 else (np.nan, "never")
    return (np.nan, "always") if extra <= 0 else (np.nan, "never")


def break_even_scc(sweep: pd.DataFrame, d_from: float, d_to: float) -> float:
    """tau_s above which d_to beats d_from (NaN unless d_to cuts emissions at extra cost)."""
    value, kind = break_even(sweep, d_from, d_to)
    return value if kind == "above" else np.nan


def benchmark_parts(net: Network, opts: ModelOptions, tau: float, scc: float) -> dict:
    """(generation cost, hurdle payments, emissions) of the gap-closed endpoints:
    ca_only at tau and west_wide at tau_s."""
    ca = solve(net, Policy("ca_only", tau), opts)
    ww = solve(net, Policy("west_wide", scc), opts)
    return {"ca": (ca.gen_cost, ca.hurdle_cost, ca.total_t), "ww": (ww.gen_cost, ww.hurdle_cost, ww.total_t)}


def sc_of(parts: tuple, scc: float, share: float) -> float:
    g, h, e = parts
    return g + share * h + scc * e


def benchmarks(net: Network, opts: ModelOptions, tau: float, scc: float,
               share: float = 0.0) -> tuple[float, float]:
    """SC(ca_only at tau) and SC(west_wide at tau_s), the gap-closed endpoints."""
    b = benchmark_parts(net, opts, tau, scc)
    return sc_of(b["ca"], scc, share), sc_of(b["ww"], scc, share)
