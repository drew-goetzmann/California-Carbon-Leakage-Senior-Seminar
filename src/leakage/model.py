"""The dispatch LP of MATH §2, written so each constraint maps to a numbered equation.

    min  sum_t w_t [ sum_g c_g p_gt + V sum_r s_rt + eps sum_l f_lt ] + tau * A      (1)
    s.t. balance by region and period                                    [lambda]    (2)
         p_gt <= a_gt K_g                                                [mu]        (3)
         sum_{t in T_b} p_gt <= H_gb                                     [omega]     (4)
         f_lt <= F_l                                                     [eta]       (5)
         I_t = sum_{l: to = CA} f_lt  (gross imports)                                (6)
         A from the regime registry in policies.py                                   (7)-(9)
    Cap mode drops tau*A and adds A <= C with dual tau.                              (10)

Under perfect competition this LP's solution is the market equilibrium (MATH §3), and
its duals are prices. `Result` reports duals in $/MWh with the textbook sign
(price = +d cost / d demand), divided by w_t so they are per-MWh, not per-period.
"""
from __future__ import annotations

import weakref
from collections import OrderedDict
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

from .data import Network
from .policies import REGIMES, Accounting, Policy

OK_STATUS = ("optimal", "optimal_inaccurate")


class Infeasible(RuntimeError):
    """The LP has no feasible point (for example, a forced import above a line limit)."""


class UnservedLoad(RuntimeError):
    """Load shedding occurred. VOLL must never bind (T7)."""


SHED_TOL_MWH = 1e-6


@dataclass(frozen=True)
class ModelOptions:
    voll: float = 10_000.0      # V, $/MWh value of lost load (must never bind)
    wheel: float = 0.01         # eps, $/MWh on every line flow; breaks ties between flows
    solver: str = "HIGHS"

    @classmethod
    def from_config(cls, cfg: dict) -> "ModelOptions":
        m = cfg.get("model", {})
        return cls(voll=float(m.get("voll", 10_000)), wheel=float(m.get("wheel", 0.01)),
                   solver=str(m.get("solver", "HIGHS")))


@dataclass
class LPContext:
    """What regime functions see when they build A."""

    net: Network
    p: cp.Variable              # p_{g,t}, MW
    f: cp.Variable              # f_{l,t}, MW
    imports: cp.Expression      # I_t, MW, MATH (6)
    w: np.ndarray               # w_t

    def tons(self, mask: np.ndarray) -> cp.Expression:
        """sum_t w_t sum_{g in mask} e_g p_{g,t}, in tCO2."""
        return (self.net.rate * mask) @ self.p @ self.w


@dataclass
class Result:
    policy: Policy
    status: str
    objective: float            # $, value of (1)
    gen_cost: float             # $, sum_t w_t sum_g c_g p_gt (excludes carbon payments)
    shed_mwh: float
    dispatch: pd.DataFrame      # MW, generator x period
    flows: pd.DataFrame         # MW, line x period
    imports: np.ndarray         # MW, gross into the regulated region, MATH (6)
    exports: np.ndarray         # MW, gross out of the regulated region
    prices: pd.DataFrame        # lambda, $/MWh, region x period
    line_duals: pd.DataFrame    # eta, $/MWh, line x period
    cap_rents: pd.DataFrame     # mu, $/MWh, generator x period
    water_values: pd.DataFrame  # omega, $/MWh, budgeted generator x day block
    emissions: dict             # real tCO2 by region
    regulated: str
    weights: np.ndarray
    books_parts: dict           # A by part, tCO2
    cap_dual: float | None = None           # $/t, permit price in cap mode (10)
    tags: pd.DataFrame | None = None        # x, MW, out-of-state generator x period
    unspecified: np.ndarray | None = None   # u, MW
    import_charge: np.ndarray | None = None # nu_t, $/MWh, dual of (8)
    tag_rents: pd.DataFrame | None = None   # rho, $/MWh, dual of (9)
    must_run_duals: pd.DataFrame | None = None  # $/MWh, dual of the must-run floor (3b)
    hurdle_cost: float = 0.0                # $, sum_t w_t sum_l h_l f_lt (a transfer, not in gen_cost)
    extras: dict = field(default_factory=dict)

    @property
    def total_t(self) -> float:
        return float(sum(self.emissions.values()))

    @property
    def ca_t(self) -> float:
        return float(self.emissions[self.regulated])

    @property
    def out_t(self) -> float:
        return self.total_t - self.ca_t

    @property
    def books_t(self) -> float:
        """Accounted emissions A, tCO2."""
        return float(sum(self.books_parts.values()))

    @property
    def books_imports_t(self) -> float:
        """Part of A attributed to imports."""
        return float(sum(v for k, v in self.books_parts.items() if k.startswith("imports")))

    @property
    def imports_mwh(self) -> float:
        return float(self.imports @ self.weights)

    @property
    def exports_mwh(self) -> float:
        return float(self.exports @ self.weights)

    @property
    def carbon_price(self) -> float:
        """tau actually in force: the policy price, or the cap's dual in cap mode."""
        return self.cap_dual if self.cap_dual is not None else self.policy.tau

    def social_cost(self, scc: float, friction_share: float = 0.0) -> float:
        """Generation cost + friction_share x hurdle payments + tau_s x real total emissions
        friction_share is the part of trade friction counted as a real cost
        (metrics.friction_share); 0 for v1, which has no hurdles."""
        return self.gen_cost + friction_share * self.hurdle_cost + scc * self.total_t


def incidence(net: Network):
    """Region-by-generator and region-by-line incidence matrices."""
    G = np.array([[g == r for g in net.gens["region"]] for r in net.regions], float)
    L_in = np.array([[t == r for t in net.lines["to_region"]] for r in net.regions], float)
    L_out = np.array([[f == r for f in net.lines["from_region"]] for r in net.regions], float)
    return G, L_in, L_out


def build(net: Network, regime: str, tau: float, opts: ModelOptions = ModelOptions(),
          cap_mode: bool = False, mer_mode: bool = False):
    """Build the LP (1)-(10) for `regime` at carbon price `tau` (or with a cap on A when
    `cap_mode`). `mer_mode` adds the forced-net-import constraint used for the MER.
    Returns (problem, handles); handles include the Parameters to set before solving."""
    T, w = net.T, net.weights
    Gm, L_in, L_out = incidence(net)
    k = net.regions.index(net.regulated)
    n_gen, n_line, n_reg = len(net.gens), len(net.lines), len(net.regions)
    # d, phi, the cap and the forced-import target are cvxpy Parameters so a compiled
    # problem can be re-solved for new values without rebuilding (tau stays a constant:
    # tau * d * u would not be DPP).
    sym = SymbolicPolicy(regime=regime, tau=tau,
                         default_rate=cp.Parameter(nonneg=True, name="d"),
                         reshuffle_share=cp.Parameter(nonneg=True, name="phi"))

    p = cp.Variable((n_gen, T), nonneg=True, name="p")
    f = cp.Variable((n_line, T), nonneg=True, name="f")
    s = cp.Variable((n_reg, T), nonneg=True, name="s")

    balance = Gm @ p + (L_in - L_out) @ f + s == net.load                       # (2)
    capacity = p <= net.avail * net.cap[:, None]                               # (3)
    line_limit = f <= net.lines["limit_mw"].to_numpy(float)[:, None]           # (5)
    cons = [balance, capacity, line_limit]

    budget = None
    E = net.energy                                                             # (G, B)
    budgeted = np.where(np.isfinite(E).any(axis=1))[0]
    if len(budgeted):
        blocks = net.blocks
        B = np.array([[b == blk for blk in blocks] for b in net.periods["day_block"]], float)
        H = E[budgeted]
        budget = p[budgeted, :] @ B <= H                                       # (4)
        cons.append(budget)

    imports = L_in[k] @ f                                                      # (6)
    ctx = LPContext(net=net, p=p, f=f, imports=imports, w=w)
    acc: Accounting = REGIMES[regime].build(ctx, sym)                         # (7)-(9)
    cons += list(acc.constraints.values())
    A = sum(acc.parts.values()) if acc.parts else None

    if net.varying_cost:                                                       # c_{g,t}
        gen_cost = cp.sum(cp.multiply(net.cost_matrix * w[None, :], p))
    else:
        gen_cost = net.cost @ p @ w
    objective = (gen_cost + opts.voll * (cp.sum(s, axis=0) @ w)
                 + opts.wheel * (cp.sum(f, axis=0) @ w))                       # (1)
    if net.hurdle.any():                                                       # trade friction
        objective = objective + net.hurdle @ f @ w
    must = None
    if net.must_run is not None:                                               # (3b)
        members, floor, _ = net.must_run
        must = members @ p >= floor
        cons.append(must)
    cap_con = cap = None
    if A is not None:
        if cap_mode:
            cap = cp.Parameter(name="cap")
            cap_con = A <= cap                                                 # (10)
            cons.append(cap_con)
        elif tau > 0:
            objective = objective + tau * A

    mask = forced_mw = None
    if mer_mode:
        # Net imports into the regulated region forced in the periods where mask = 1:
        # mask_t * N_t == mask_t * target_t (mask and mask*target are both Parameters).
        mask = cp.Parameter(T, nonneg=True, name="mask")
        forced_mw = cp.Parameter(T, name="mask_x_target")
        cons.append(cp.multiply(mask, (L_in[k] - L_out[k]) @ f) == forced_mw)

    prob = cp.Problem(cp.Minimize(objective), cons)
    handles = dict(p=p, f=f, s=s, balance=balance, capacity=capacity, line_limit=line_limit,
                   budget=budget, budgeted=budgeted, imports=imports, exports=L_out[k] @ f,
                   acc=acc, cap_con=cap_con, gen_cost=gen_cost, d=sym.default_rate,
                   phi=sym.reshuffle_share, cap=cap, mask=mask, forced_mw=forced_mw,
                   must=must)
    return prob, handles


@dataclass
class SymbolicPolicy:
    """What regime functions receive at build time: numbers that vary between solves
    of the same compiled problem are cvxpy Parameters."""

    regime: str
    tau: float
    default_rate: cp.Parameter
    reshuffle_share: cp.Parameter


_CACHE: OrderedDict = OrderedDict()
CACHE_SIZE = 16


def compiled(net: Network, pol: Policy, opts: ModelOptions, mer_mode: bool):
    """The compiled problem for (network, regime, tau or cap mode, MER mode), built on
    first use and kept in a small LRU cache."""
    cap_mode = pol.cap is not None
    key = (id(net), pol.regime, None if cap_mode else float(pol.tau), cap_mode, mer_mode, opts)
    hit = _CACHE.get(key)
    if hit is not None and hit[0]() is net:
        _CACHE.move_to_end(key)
        return hit[1], hit[2]
    prob, h = build(net, pol.regime, float(pol.tau), opts, cap_mode, mer_mode)
    _CACHE[key] = (weakref.ref(net), prob, h)
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    return prob, h


def solve(net: Network, pol: Policy, opts: ModelOptions = ModelOptions(),
          fix_net_import: dict[int, float] | None = None, allow_shed: bool = False) -> Result:
    """Solve the LP for one policy and package primal and dual results.
    `fix_net_import` maps period index -> MW of net imports into the regulated region
    (used to measure the marginal emission rate). Raises UnservedLoad if any
    load is shed, unless `allow_shed` (T7)."""
    prob, h = compiled(net, pol, opts, mer_mode=fix_net_import is not None)
    h["d"].value = float(pol.default_rate)
    h["phi"].value = float(pol.reshuffle_share)
    if h["cap"] is not None:
        h["cap"].value = float(pol.cap)
    if h["mask"] is not None:
        mask = np.zeros(net.T)
        target = np.zeros(net.T)
        for t, mw in fix_net_import.items():
            mask[t], target[t] = 1.0, mw
        h["mask"].value = mask
        h["forced_mw"].value = mask * target
    # No warm start: with a cached compiled problem, a warm start can make a degenerate LP
    # return a different (equally optimal) dispatch depending on what was solved before.
    prob.solve(solver=opts.solver, warm_start=False)
    if prob.status in ("infeasible", "infeasible_inaccurate"):
        raise Infeasible(f"{pol.row_id}: infeasible")
    if prob.status not in OK_STATUS:
        raise RuntimeError(f"{pol.row_id}: solver status {prob.status}")

    w = net.weights
    periods = net.periods["period"].to_list()
    names = net.gens["name"].to_list()
    line_names = [f"{a}->{b}" for a, b in zip(net.lines["from_region"], net.lines["to_region"])]
    P = np.maximum(h["p"].value, 0.0)
    acc: Accounting = h["acc"]
    out_names = [n for n, reg in zip(names, net.is_regulated) if not reg]

    emissions = {r: float((net.rate * net.in_region(r)) @ P @ w) for r in net.regions}
    # cvxpy's equality duals carry the opposite sign of the textbook marginal cost.
    prices = -np.asarray(h["balance"].dual_value) / w
    res = Result(
        policy=pol, status=prob.status, objective=float(prob.value),
        gen_cost=float(((net.cost_matrix * P) @ w).sum()) if net.varying_cost else float(net.cost @ P @ w),
        shed_mwh=float(np.maximum(h["s"].value, 0).sum(axis=0) @ w),
        dispatch=pd.DataFrame(P, index=names, columns=periods),
        flows=pd.DataFrame(np.maximum(h["f"].value, 0), index=line_names, columns=periods),
        imports=np.maximum(np.asarray(h["imports"].value, float), 0),
        exports=np.maximum(np.asarray(h["exports"].value, float), 0),
        prices=pd.DataFrame(prices, index=net.regions, columns=periods),
        line_duals=pd.DataFrame(np.asarray(h["line_limit"].dual_value) / w,
                                index=line_names, columns=periods),
        cap_rents=pd.DataFrame(np.asarray(h["capacity"].dual_value) / w, index=names,
                               columns=periods),
        water_values=_water_values(net, h),
        emissions=emissions, regulated=net.regulated, weights=w,
        books_parts={k: float(v.value) for k, v in acc.parts.items()},
        cap_dual=None if h["cap_con"] is None else float(h["cap_con"].dual_value),
    )
    if h["must"] is not None:
        res.must_run_duals = pd.DataFrame(np.asarray(h["must"].dual_value) / w,
                                          index=net.must_run[2], columns=periods)
    if net.hurdle.any():
        res.hurdle_cost = float(net.hurdle @ res.flows.to_numpy() @ w)
    if acc.tags is not None:
        res.tags = pd.DataFrame(np.maximum(acc.tags.value, 0), index=out_names, columns=periods)
        res.unspecified = np.maximum(acc.unspecified.value, 0)
        res.import_charge = -np.asarray(acc.constraints["import_split"].dual_value) / w
        res.tag_rents = pd.DataFrame(np.asarray(acc.constraints["tag_cap"].dual_value) / w,
                                     index=out_names, columns=periods)
    if res.shed_mwh > SHED_TOL_MWH and not allow_shed:
        raise UnservedLoad(f"{pol.row_id}: {res.shed_mwh:.3f} MWh of unserved load")
    return res


def _water_values(net: Network, h) -> pd.DataFrame:
    """omega_{g,b} in $/MWh: the budget dual divided by the block's weight."""
    blocks = net.blocks
    idx = h["budgeted"]
    if h["budget"] is None:
        return pd.DataFrame(index=[], columns=blocks, dtype=float)
    wb = net.periods.groupby("day_block")["weight_days"].first().reindex(blocks).to_numpy(float)
    vals = np.asarray(h["budget"].dual_value).reshape(len(idx), len(blocks)) / wb
    return pd.DataFrame(vals, index=net.gens["name"].to_numpy()[idx], columns=blocks)
