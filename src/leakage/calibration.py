"""Pre-registered calibration report: does the model, run on 2023 data under
2023 rules, reproduce what actually happened in 2023?

The rules were fixed before any results (config `calibration`):
- Reference case: first deliverer at d = 0.428 and the 2023 carbon price, at each
  reshuffle share phi in the config (phi is unknown, so the model gives a range).
- One unobserved parameter may be estimated (config `calibration.estimate`): the
  trade-friction scale k on the published line hurdles, chosen so the model's California
  net imports at phi = 0 equal the physically measured 2023 value (EIA-930). That target
  is then used up and isn't scored; every other target is an out-of-sample check.
- A target passes if its 2023 value lies within [min, max] of the model over phi,
  widened by `tolerance` (15%) on each side.
- Targets: California's demand-weighted average price; CO2 by region; generation by
  region and fuel, for fuels above `min_fuel_share` of a region (and California net
  imports when no parameter is estimated).
If any target fails, the run stops there. No tuning.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Network, scale_hurdles
from .model import ModelOptions, Result, solve
from .policies import Policy

FUEL_GROUP = {"gas CC": "gas", "gas CT": "gas", "gas steam": "gas"}


def model_values(net: Network, res: Result) -> dict:
    """The model's counterpart of each target, annual."""
    w = net.weights
    k = net.regions.index(net.regulated)
    D = net.load[k]
    price = res.prices.loc[net.regulated].to_numpy()
    gen = res.dispatch.to_numpy() @ w
    g = net.gens.assign(gen=gen, grp=net.gens["tech"].replace(FUEL_GROUP))
    by_fuel = g.groupby(["region", "grp"])["gen"].sum() / 1e3
    flows = res.flows.to_numpy() @ w / 1e3
    lines = dict(zip(res.flows.index, flows))
    return {
        "ca_net_imports_gwh": float(((res.imports - res.exports) * w).sum()) / 1e3,
        "ca_price_usd_per_mwh": float((price * D * w).sum() / (D * w).sum()),
        "co2_kt": {r: v / 1e3 for r, v in res.emissions.items()},
        "generation_gwh": {r: by_fuel.loc[r].to_dict() for r in net.regions},
        "line_flow_gwh": lines,
    }


def check(actual: float, values: list[float], tol: float) -> dict:
    lo, hi = min(values), max(values)
    lo_w, hi_w = lo - tol * abs(lo), hi + tol * abs(hi)
    ok = lo_w <= actual <= hi_w
    # how far outside the widened band, as a share of the actual value
    miss = 0.0 if ok else (min(abs(actual - lo_w), abs(actual - hi_w)) / abs(actual) if actual else np.inf)
    return {"actual": actual, "model_min": lo, "model_max": hi, "band": [lo_w, hi_w],
            "pass": bool(ok), "miss_share": float(miss)}


def reference(c: dict, phi: float) -> Policy:
    return Policy(c["regime"], float(c["price"]), default_rate=float(c["default_rate"]),
                  reshuffle_share=float(phi))


def estimate_hurdle_scale(net: Network, c: dict, target_gwh: float, opts: ModelOptions,
                          rel_tol: float = 1e-3, iters: int = 40) -> dict:
    """k such that California net imports at phi = `at_reshuffle_share` equal the target.
    Imports fall as trade gets costlier, so bisect on the bracket."""
    e = c["estimate"]
    pol = reference(c, e["at_reshuffle_share"])

    def imports(k: float) -> float:
        scaled = scale_hurdles(net, k)
        return model_values(scaled, solve(scaled, pol, opts))["ca_net_imports_gwh"]

    lo, hi = map(float, e["bracket"])
    f_lo, f_hi = imports(lo), imports(hi)
    if f_lo <= target_gwh:
        return {"k": lo, "imports_gwh": f_lo, "at_bound": "low", "converged": False}
    if f_hi >= target_gwh:
        return {"k": hi, "imports_gwh": f_hi, "at_bound": "high", "converged": False}
    for _ in range(iters):
        mid = (lo + hi) / 2
        f_mid = imports(mid)
        if abs(f_mid - target_gwh) <= rel_tol * target_gwh:
            return {"k": mid, "imports_gwh": f_mid, "at_bound": None, "converged": True}
        lo, hi = (mid, hi) if f_mid > target_gwh else (lo, mid)
    # Imports are a step function of k (an LP): the target can sit between two plateaus.
    # Report both sides and keep the one closer to the target.
    f_lo, f_hi = imports(lo), imports(hi)
    k, f = (lo, f_lo) if abs(f_lo - target_gwh) <= abs(f_hi - target_gwh) else (hi, f_hi)
    return {"k": k, "imports_gwh": f, "at_bound": None, "converged": False,
            "plateaus": {"k_lo": lo, "imports_lo_gwh": f_lo, "k_hi": hi, "imports_hi_gwh": f_hi}}


def score(net: Network, c: dict, targets: dict, opts: ModelOptions,
          score_imports: bool) -> tuple[pd.DataFrame, dict]:
    """Model values over phi and the pass/fail table for one network."""
    vals = {phi: model_values(net, solve(net, reference(c, phi), opts)) for phi in c["reshuffle_shares"]}
    tol = float(c["tolerance"])
    rows = []
    t = targets["ca_net_imports_gwh"]
    if score_imports:
        physical = c.get("import_target") == "eia930_physical"
        rows.append({"target": "CA net imports (GWh)" + (", physical" if physical else ""),
                     **check(t["eia930_physical_gwh"] if physical else t["target"],
                             [v["ca_net_imports_gwh"] for v in vals.values()], tol)})
    rows.append({"target": "CA demand-weighted price ($/MWh)",
                 **check(targets["ca_price_usd_per_mwh"]["usd_per_mwh"],
                         [v["ca_price_usd_per_mwh"] for v in vals.values()], tol)})
    for r, actual in targets["co2_kt_by_region_egrid"].items():
        rows.append({"target": f"CO2, {r} (kt)", **check(actual, [v["co2_kt"][r] for v in vals.values()], tol)})
    for r, fuels in targets["generation_gwh_by_region_fuel_egrid"].items():
        total = sum(fuels.values())
        for fuel, actual in sorted(fuels.items()):
            if actual < c["min_fuel_share"] * total:
                continue
            rows.append({"target": f"Generation, {r} {fuel} (GWh)",
                         **check(actual, [v["generation_gwh"][r].get(fuel, 0.0) for v in vals.values()], tol)})
    return pd.DataFrame(rows), vals


def run(net: Network, cfg: dict, targets: dict, opts: ModelOptions | None = None) -> dict:
    """`net` must carry the published hurdles unscaled (data.hurdle_scale = 1)."""
    c = cfg["calibration"]
    opts = opts or ModelOptions.from_config(cfg)
    t = targets["ca_net_imports_gwh"]
    est = None
    # Without an estimate, score the configured friction scale (an out-of-sample test when
    # k was estimated on another year).
    scored_net = scale_hurdles(net, float(cfg["data"].get("hurdle_scale", 1.0)))
    if c.get("estimate"):
        est = estimate_hurdle_scale(net, c, t["eia930_physical_gwh"], opts)
        est["target_gwh"] = t["eia930_physical_gwh"]
        scored_net = scale_hurdles(net, est["k"])
    table, vals = score(scored_net, c, targets, opts, score_imports=est is None)
    published, _ = score(net, c, targets, opts, score_imports=True)

    secondary = {
        "ca_net_imports_eia930_physical_gwh": t["eia930_physical_gwh"],
        "ca_net_imports_cec_adjusted_gwh": t["target"],
        "cec_nw_sw_split_gwh": {"NW": t["cec_reported"]["nw_imports_gwh"], "SW": t["cec_reported"]["sw_imports_gwh"]},
        "model_ca_net_imports_gwh": {phi: v["ca_net_imports_gwh"] for phi, v in vals.items()},
        "model_line_flows_gwh": {phi: v["line_flow_gwh"] for phi, v in vals.items()},
        "published_hurdles_table": published.to_dict("records"),
    }
    return {"passed": bool(table["pass"].all()), "year": targets.get("year"), "rules": c, "estimate": est,
            "table": table.to_dict("records"), "model": vals, "secondary": secondary}


def to_markdown(report: dict, label: str) -> str:
    t = pd.DataFrame(report["table"])
    verdict = "PASS: every target is within its band." if report["passed"] else \
        f"FAIL: {int((~t['pass']).sum())} of {len(t)} targets are outside their band. Stopping here (no tuning)."
    lines = [f"# Calibration report ({label})", "",
             f"**{verdict}**", ""]
    est = report.get("estimate")
    if est:
        bound = f" (at the {est['at_bound']} end of the bracket)" if est["at_bound"] else ""
        conv = "" if est.get("converged", True) else (
            " Imports are a step function of k, so the target falls between two plateaus; the closer one is used "
            f"({est.get('plateaus')}).")
        lines += [f"**Estimated trade-friction scale k = {est['k']:.3f}**{bound}: the published line hurdles "
                  f"times k reproduce California's physically measured 2023 net imports "
                  f"({est['target_gwh']:,.0f} GWh; model {est['imports_gwh']:,.0f} GWh at phi = "
                  f"{report['rules']['estimate']['at_reshuffle_share']}). That target is used up; "
                  "the table below is out-of-sample." + conv, ""]
    lines += [
             f"Pre-registered rule: a target passes if its {report.get('year', '')} value lies within the model's range over "
             f"phi in {report['rules']['reshuffle_shares']}, widened by {report['rules']['tolerance']:.0%} on each side. "
             f"Reference case: {report['rules']['regime']} at d = {report['rules']['default_rate']} and "
             f"${report['rules']['price']}/t.", "",
             f"| Target | {report.get('year', '')} actual | Model min | Model max | Pass | Miss beyond band |",
             "|---|---|---|---|---|---|"]
    for r in report["table"]:
        lines.append(f"| {r['target']} | {r['actual']:,.1f} | {r['model_min']:,.1f} | {r['model_max']:,.1f} | "
                     f"{'yes' if r['pass'] else '**no**'} | {'' if r['pass'] else f'{r['miss_share']:.0%}'} |")
    s = report["secondary"]
    lines += ["", "## Secondary (not scored)", "",
              f"- CA net imports measured physically by EIA-930 (same boundary as the model): "
              f"{s['ca_net_imports_eia930_physical_gwh']:,.0f} GWh. CEC's figure, adjusted to the model's "
              f"boundary: {s['ca_net_imports_cec_adjusted_gwh']:,.0f} GWh (contract-based accounting). "
              "Model at each phi: " + ", ".join(f"{k}: {v:,.0f}" for k, v in s["model_ca_net_imports_gwh"].items())
              + " GWh.",
              f"- CEC's NW / SW import split: {s['cec_nw_sw_split_gwh']['NW']:,} / {s['cec_nw_sw_split_gwh']['SW']:,} GWh."]
    pub = pd.DataFrame(s["published_hurdles_table"])
    fails = [f"{r['target']} ({r['actual']:,.0f} vs model {r['model_min']:,.0f} to {r['model_max']:,.0f})"
             for r in s["published_hurdles_table"] if not r["pass"]]
    lines += [f"- At the published hurdles (k = 1), {len(fails)} of {len(pub)} targets fail"
              + (": " + "; ".join(fails) + "." if fails else "."), "",
              "- Model annual line flows (GWh) at each phi:", ""]
    flows = pd.DataFrame(s["model_line_flows_gwh"]).round(0)
    lines.append(flows.to_markdown() if hasattr(flows, "to_markdown") and _has_tabulate() else
                 "```\n" + flows.to_string() + "\n```")
    return "\n".join(lines) + "\n"


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def write(report: dict, run_dir: Path, label: str) -> None:
    from .reporting import write_json
    write_json(run_dir / "calibration.json", report)
    (run_dir / "calibration.md").write_text(to_markdown(report, label), encoding="utf-8")
