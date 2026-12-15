"""Runtime checks T3-T7. pytest and experiment E0 both call these."""
from __future__ import annotations

import numpy as np

from .data import Network
from .model import ModelOptions, Result, solve
from .policies import REGIMES, Policy

PRICE_TOL = 0.05    # $/MWh
MW_TOL = 1e-3       # MW; "strictly between bounds" means more than this inside


def import_charge(res: Result) -> np.ndarray:
    """$/MWh accounting charge on one more MWh of gross imports in each period: the dual
    nu_t of MATH (8) when tags exist, tau*d when every import pays d (legacy rule), else 0."""
    T = len(res.weights)
    if res.import_charge is not None:
        return res.import_charge
    if "imports_unspecified" in res.books_parts:
        return np.full(T, res.carbon_price * res.policy.default_rate)
    return np.zeros(T)


def complementary_slackness(net: Network, res: Result, opts: ModelOptions,
                            tol: float = PRICE_TOL) -> dict:
    """T3 / MATH P1. A region-period price is explained by
      (a) a local unit strictly between its bounds whose full marginal cost equals it:
          c_g + tau*kappa_g + omega_g - phi*rho_g  (rho = tag rent, dual of (9)),
      (b) a curtailed zero-marginal-cost unit with price 0,
      (c) unserved load at VOLL, or
      (d) an uncongested line (0 < f < F) to a region whose price is explained, with the
          spread equal to eps plus the line's hurdle h_l plus the import charge nu_t on
          lines into the regulated region.
    A binding must-run floor (3b) lowers its members' marginal cost by its dual.
    Returns counts and the list of unexplained (region, period, price)."""
    pol = res.policy
    tau = res.carbon_price
    charged = REGIMES[pol.regime].charged
    kappa = {"none": np.zeros(len(net.gens)), "all": net.rate,
             "regulated": net.rate * net.is_regulated}[charged]
    ub = net.avail * net.cap[:, None]
    P = res.dispatch.to_numpy()
    T = net.T
    block_of = net.periods["day_block"].to_list()
    omega = np.zeros((len(net.gens), T))
    names = net.gens["name"].to_list()
    for g in res.water_values.index:
        i = names.index(g)
        omega[i] = [res.water_values.at[g, b] for b in block_of]
    rent = np.zeros((len(net.gens), T))
    if res.tag_rents is not None:
        phi = 1.0 if pol.regime == "importer_specified" else pol.reshuffle_share
        out_idx = np.where(~net.is_regulated)[0]
        rent[out_idx] = phi * res.tag_rents.to_numpy()
    marg = net.cost_matrix + tau * kappa[:, None] + omega - rent
    if res.must_run_duals is not None:      # a binding must-run floor lowers members' cost
        marg = marg - net.must_run[0].T @ res.must_run_duals.to_numpy()

    lam = res.prices.to_numpy()
    how =np.full(lam.shape, "", dtype=object)
    for ri, r in enumerate(net.regions):
        idx = np.where(net.in_region(r))[0]
        for t in range(T):
            partial = [i for i in idx if MW_TOL < P[i, t] < ub[i, t] - MW_TOL]
            if any(abs(marg[i, t] - lam[ri, t]) < tol for i in partial):
                how[ri, t] = "marginal unit"
            elif abs(lam[ri, t]) < tol and any(abs(marg[i, t]) < tol and P[i, t] < ub[i, t] - MW_TOL
                                               for i in idx):
                how[ri, t] = "curtailed renewable"
            elif abs(lam[ri, t] - opts.voll) < tol:
                how[ri, t] = "unserved load"

    charge = import_charge(res)
    F = net.lines["limit_mw"].to_numpy(float)
    flows = res.flows.to_numpy()
    changed = True
    while changed:                       # propagate explanations across uncongested lines
        changed = False
        for li, (a, b) in enumerate(zip(net.lines["from_region"], net.lines["to_region"])):
            ia, ib = net.regions.index(a), net.regions.index(b)
            for t in range(T):
                if not (MW_TOL < flows[li, t] < F[li] - MW_TOL):
                    continue
                wedge = opts.wheel + net.hurdle[li] + (charge[t] if b == net.regulated else 0.0)
                if abs(lam[ib, t] - lam[ia, t] - wedge) >= tol:
                    continue
                for src, dst in ((ia, ib), (ib, ia)):
                    if how[src, t] and not how[dst, t]:
                        how[dst, t] = "uncongested line"
                        changed = True

    unexplained = [(net.regions[ri], int(t), float(lam[ri, t]))
                   for ri in range(len(net.regions)) for t in range(T) if not how[ri, t]]
    cats, counts = np.unique(how[how != ""], return_counts=True)
    return {"n": int(lam.size), "explained": int(lam.size - len(unexplained)),
            "by_reason": dict(zip(cats.tolist(), counts.tolist())), "unexplained": unexplained}


def cap_price_duality(net: Network, pol: Policy, opts: ModelOptions, iters: int = 14,
                      same_tol_t: float = 1.0, same_tol_rel: float = 1e-7) -> dict:
    """T4 / MATH P2. Solve at price tau, cap A at A(tau), and check the cap's dual lies in
    the interval of prices giving the same accounted emissions (found by bisection).
    'Same' means within max(same_tol_t, same_tol_rel x A): 1 t for the one-day stylized
    data, proportionally more for a year of calibrated data."""
    base = solve(net, pol, opts)
    same_tol_t = max(same_tol_t, same_tol_rel * abs(base.books_t))
    capped = solve(net, Policy(pol.regime, 0.0, pol.default_rate, pol.reshuffle_share,
                               cap=base.books_t), opts)

    def same(q):
        r = solve(net, Policy(pol.regime, q, pol.default_rate, pol.reshuffle_share), opts)
        return abs(r.books_t - base.books_t) < same_tol_t

    def edge(inside, outside):
        for _ in range(iters):
            mid = (inside + outside) / 2
            inside, outside = (mid, outside) if same(mid) else (inside, mid)
        return inside

    # Bracket each edge before bisecting: the interval can be wide when the dispatch is
    # pinned by line limits (e.g. ca_only, where CA emissions barely respond to tau).
    lo = 0.0 if same(0.0) else edge(pol.tau, 0.0)
    top = pol.tau * 2
    while same(top) and top < pol.tau * 64:
        top *= 2
    hi = top if same(top) else edge(pol.tau, top)
    return {"tau": pol.tau, "books_t": base.books_t, "cap_dual": capped.cap_dual,
            "interval": (lo, hi), "ok": lo - 0.02 <= capped.cap_dual <= hi + 0.02,
            "same_dispatch": abs(capped.total_t - base.total_t) < same_tol_t}


def reshuffling_neutrality(net: Network, opts: ModelOptions, tau: float,
                           default_rates=(0.0, 0.428, 1.0, 2.0), rel: float = 1e-6) -> dict:
    """T5 / MATH P3. If clean out-of-state output covers imports in every period under
    ca_only, first_deliverer(d, phi=1) attains the ca_only optimum for any d."""
    ca = solve(net, Policy("ca_only", tau), opts)
    clean_out = (~net.is_regulated) & (net.rate == 0)
    cover = ca.dispatch.to_numpy()[clean_out].sum(axis=0) - ca.imports
    rows = []
    for d in default_rates:
        fd = solve(net, Policy("first_deliverer", tau, d, 1.0), opts)
        rows.append({"d": d, "objective_gap_rel": abs(fd.objective - ca.objective) / ca.objective,
                     "total_gap_rel": abs(fd.total_t - ca.total_t) / ca.total_t,
                     "imports_gap_rel": abs(fd.imports_mwh - ca.imports_mwh) / max(ca.imports_mwh, 1),
                     "books_gap_t": abs(fd.books_t - ca.books_t)})
    ok = all(r["objective_gap_rel"] < rel for r in rows)
    return {"condition_holds": bool((cover >= -MW_TOL).all()), "min_cover_mw": float(cover.min()),
            "cases": rows, "ok": ok}


def nesting(net: Network, opts: ModelOptions, tau: float, default_rates=(0.2, 0.428, 0.8),
            rel: float = 1e-7) -> dict:
    """T6. first_deliverer(phi=0) == importer_default and first_deliverer(phi=1) ==
    importer_specified (two separately coded formulations)."""
    rows = []
    for d in default_rates:
        for phi, legacy in ((0.0, "importer_default"), (1.0, "importer_specified")):
            a = solve(net, Policy("first_deliverer", tau, d, phi), opts)
            b = solve(net, Policy(legacy, tau, d), opts)
            rows.append({"d": d, "phi": phi, "legacy": legacy,
                         "objective_gap_rel": abs(a.objective - b.objective) / b.objective,
                         "books_gap_t": abs(a.books_t - b.books_t),
                         "total_gap_t": abs(a.total_t - b.total_t)})
    return {"cases": rows, "ok": all(r["objective_gap_rel"] < rel for r in rows)}


def max_unserved(results) -> float:
    """T7: largest unserved energy (MWh) over a collection of results."""
    return max((r.shed_mwh for r in results), default=0.0)
