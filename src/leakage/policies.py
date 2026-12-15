"""Policies and the regime registry (MATH (7a)-(9)).

A regime is one function that receives the LP context (generator output p, gross imports
I_t, weights, emission helper) and returns its accounting term A as named parts, plus any
extra variables and constraints it needs. Adding a regime means adding one decorated
function here; model.py does not change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cvxpy as cp
import numpy as np

CARB_DEFAULT_RATE = 0.428   # tCO2/MWh, CARB default for unspecified imports


@dataclass(frozen=True)
class Policy:
    """One policy: a regime plus its numbers.

    tau             carbon price, $/tCO2 (ignored when `cap` is set)
    cap             limit on A in tCO2, MATH (10); its dual is the permit price
    default_rate    d, tCO2/MWh charged on unspecified imports
    reshuffle_share phi in [0, 1], share of each out-of-state plant's output importers may claim
    """

    regime: str = "none"
    tau: float = 0.0
    default_rate: float = CARB_DEFAULT_RATE
    reshuffle_share: float = 0.0
    cap: float | None = None

    def __post_init__(self):
        if self.regime not in REGIMES:
            raise ValueError(f"unknown regime '{self.regime}'; known: {sorted(REGIMES)}")
        if self.tau < 0 or self.default_rate < 0:
            raise ValueError("tau and default_rate must be nonnegative")
        if not 0.0 <= self.reshuffle_share <= 1.0:
            raise ValueError("reshuffle_share must lie in [0, 1]")

    @property
    def row_id(self) -> str:
        """Stable id for tables and paper_numbers keys, e.g. first_deliverer_d0p428_phi0."""
        if not REGIMES[self.regime].uses_default_rate:
            return self.regime
        rid = f"{self.regime}_d{num_key(self.default_rate)}"
        if REGIMES[self.regime].uses_reshuffle_share:
            rid += f"_phi{num_key(self.reshuffle_share)}"
        return rid

    @property
    def label(self) -> str:
        spec = REGIMES[self.regime]
        if not spec.uses_default_rate:
            return spec.label
        text = f"{spec.label}, d={self.default_rate:g}"
        if spec.uses_reshuffle_share:
            text += f", φ={self.reshuffle_share:g}"
        return text


def num_key(x: float) -> str:
    """0.428 -> '0p428', 1.0 -> '1', 0.25 -> '0p25' (dots would break dotted keys)."""
    return f"{x:g}".replace(".", "p").replace("-", "m")


@dataclass
class Accounting:
    """What a regime adds to the LP.

    parts        A = sum of parts (tCO2, weighted by w_t). Parts named "imports_*" are the
                 emissions attributed to imports (used for CLH's E3).
    constraints  named constraints, so their duals can be read back
    tags         x_{g,t} for g in G_O (first-deliverer family), else None
    unspecified  u_t (first-deliverer family), else None
    """

    parts: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)
    tags: cp.Variable | None = None
    unspecified: cp.Variable | None = None


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    build: Callable
    label: str
    charged: str                    # whose own output pays tau*e at the margin: none | regulated | all
    uses_default_rate: bool = False
    uses_reshuffle_share: bool = False


REGIMES: dict[str, RegimeSpec] = {}


def regime(name: str, label: str, charged: str = "regulated", uses_default_rate: bool = False,
           uses_reshuffle_share: bool = False):
    """Register an accounting function under `name`."""
    def deco(fn):
        REGIMES[name] = RegimeSpec(name, fn, label, charged, uses_default_rate, uses_reshuffle_share)
        return fn
    return deco


# ---------------------------------------------------------------------------
# Regimes. `ctx` is model.LPContext: ctx.p, ctx.imports, ctx.w, ctx.net, ctx.tons(mask).
# ---------------------------------------------------------------------------
@regime("none", "No policy", charged="none")
def _none(ctx, pol: Policy) -> Accounting:
    """MATH (7a): A = 0."""
    return Accounting()


@regime("ca_only", "CA plants only")
def _ca_only(ctx, pol: Policy) -> Accounting:
    """MATH (7b): A = sum_t w_t sum_{g in G_CA} e_g p_{g,t}."""
    return Accounting(parts={"in_state": ctx.tons(ctx.net.is_regulated)})


@regime("first_deliverer", "First deliverer", uses_default_rate=True, uses_reshuffle_share=True)
def _first_deliverer(ctx, pol: Policy) -> Accounting:
    """MATH (7c)-(9). Imports split into claimed x (at each plant's rate, x <= phi p) and
    unspecified u (at d). The LP tags only plants cleaner than d (adverse selection)."""
    out = ~ctx.net.is_regulated
    x = cp.Variable((int(out.sum()), ctx.net.T), nonneg=True, name="x")
    u = cp.Variable(ctx.net.T, nonneg=True, name="u")
    split = cp.sum(x, axis=0) + u == ctx.imports                       # (8)
    tag_cap = x <= pol.reshuffle_share * ctx.p[np.where(out)[0], :]    # (9)
    e_out = ctx.net.rate[out]
    return Accounting(
        parts={"in_state": ctx.tons(ctx.net.is_regulated),
               "imports_claimed": cp.sum(cp.multiply(np.outer(e_out, ctx.w), x)),
               "imports_unspecified": pol.default_rate * (ctx.w @ u)},
        constraints={"import_split": split, "tag_cap": tag_cap},
        tags=x, unspecified=u)


@regime("west_wide", "West-wide price", charged="all")
def _west_wide(ctx, pol: Policy) -> Accounting:
    """MATH (7d): A = sum_t w_t sum_g e_g p_{g,t} (first-best benchmark)."""
    return Accounting(parts={"in_state": ctx.tons(ctx.net.is_regulated),
                             "out_of_state": ctx.tons(~ctx.net.is_regulated)})


# Legacy seed regimes, coded literally as in the original prototype model so that T6
# compares two different formulations rather than an alias with itself.
@regime("importer_default", "Importer rule, default rate", uses_default_rate=True)
def _importer_default(ctx, pol: Policy) -> Accounting:
    """Seed `importer_default`: CA plants + every gross imported MWh at d. Equals
    first_deliverer with phi = 0."""
    return Accounting(parts={"in_state": ctx.tons(ctx.net.is_regulated),
                             "imports_unspecified": pol.default_rate * (ctx.w @ ctx.imports)})


@regime("importer_specified", "Importer rule, specified sources", uses_default_rate=True)
def _importer_specified(ctx, pol: Policy) -> Accounting:
    """Seed `importer_specified`: tags may claim up to all of each out-of-state plant's
    output; untagged imports pay d. Equals first_deliverer with phi = 1."""
    out = np.where(~ctx.net.is_regulated)[0]
    spec = cp.Variable((len(out), ctx.net.T), nonneg=True, name="spec")
    unspec = cp.Variable(ctx.net.T, nonneg=True, name="unspec")
    cons = {"import_split": cp.sum(spec, axis=0) + unspec == ctx.imports,
            "tag_cap": spec <= ctx.p[out, :]}
    return Accounting(
        parts={"in_state": ctx.tons(ctx.net.is_regulated),
               "imports_claimed": cp.sum(cp.multiply(np.outer(ctx.net.rate[out], ctx.w), spec)),
               "imports_unspecified": pol.default_rate * (ctx.w @ unspec)},
        constraints=cons, tags=spec, unspecified=unspec)


LEGACY = {"importer_default": 0.0, "importer_specified": 1.0}   # name -> equivalent phi
