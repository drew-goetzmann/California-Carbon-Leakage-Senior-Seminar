"""Run folder, manifest, paper_numbers.json and summary.md.

Every number the paper cites comes from runs/<run>/paper_numbers.json."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import rel, resolve
from .data import FILES, OPTIONAL_FILES, Network


def new_run_dir(cfg: dict, now: datetime | None = None) -> Path:
    base = resolve(cfg.get("outputs", {}).get("dir", "runs"))
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M")
    path = base / f"{stamp}_{cfg.get('run_name', 'run')}"
    k = 2
    while path.exists():
        path = base / f"{stamp}_{cfg.get('run_name', 'run')}-{k}"
        k += 1
    (path / "tables").mkdir(parents=True)
    (path / "figures").mkdir()
    return path


def _clean(v):
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return None if not math.isfinite(v) else round(v, 6)
    return v


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def manifest(cfg: dict, net: Network) -> dict:
    d = resolve(cfg["data"]["dir"])
    files = {}
    for name in FILES + OPTIONAL_FILES:
        p = d / f"{name}.csv"
        if p.exists():
            files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"data_dir": rel(d),
            "data_source": cfg["data"].get("source"), "data_label": net.label,
            "regions": net.regions, "regulated_region": net.regulated,
            "n_generators": len(net.gens), "n_periods": net.T, "sha256": files}


def write_run(run_dir: Path, cfg: dict, net: Network, outs: dict, elapsed_s: float,
              figures: list[Path]) -> dict:
    """Write everything except figures; return paper_numbers."""
    snap = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(snap, sort_keys=False), encoding="utf-8")
    write_json(run_dir / "data_manifest.json", manifest(cfg, net))
    for o in outs.values():
        for name, df in o.tables.items():
            df.to_csv(run_dir / "tables" / f"{name}.csv", index=False)
        for name, obj in o.files.items():
            write_json(run_dir / name, obj)

    nums = {"data_label": net.label, "run": run_dir.name,
            "generated": datetime.now().isoformat(timespec="seconds"),
            "config": rel(cfg["_path"]) if "_path" in cfg else None,
            "runtime_s": round(elapsed_s, 1)}
    for o in outs.values():
        nums.update(o.numbers)
    write_json(run_dir / "paper_numbers.json", nums)
    (run_dir / "summary.md").write_text(summary(nums, outs, net, cfg, figures), encoding="utf-8")
    latest = resolve(cfg.get("outputs", {}).get("dir", "runs")) / "LATEST.txt"
    latest.write_text(rel(run_dir) + "\n", encoding="utf-8")
    return nums


def _f(v, nd=2, pct=False, unit=""):
    """Format a number; n/a for missing, no '-0.0' for values that round to zero."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a"
    v = 100 * v if pct else v
    if abs(v) < 0.5 * 10 ** -nd:
        v = 0.0
    return f"{v:,.{nd}f}" + ("%" if pct else unit)


def units(net: Network) -> tuple[float, str, str]:
    """(scale from t, emissions unit, energy unit) for what the periods stand for."""
    return (1e6, "Mt/yr", "TWh/yr") if net.days > 1.5 else (1e3, "kt/day", "GWh/day")


def summary(n: dict, outs: dict, net: Network, cfg: dict, figures: list[Path]) -> str:
    """Plain-English summary generated from paper_numbers (never hand-typed)."""
    S, EM, EN = units(net)
    L = [f"# Run summary: {n['run']}", "",
         f"**{n['data_label']}.** Every number below is from `paper_numbers.json` of this run.", ""]
    if "e0.all_ok" in n:
        status = "all passed" if n["e0.all_ok"] else "SOME FAILED (see validation.json)"
        L += [f"**Runtime checks (T3–T7):** {status}.", ""]
    tau = n.get("e1.headline_price")
    if "regime_compare" in outs:
        df = outs["regime_compare"].tables["regime_compare"]
        unit = EM.split("/")[0]
        L += [f"## E1: regimes at ${tau:g}/t", "",
              f"| Regime | Total {EM} | Claimed cut {unit} | Real cut {unit} | CLH leakage | CLH reshuffling | Simple leakage | Gap closed |",
              "|---|---|---|---|---|---|---|---|"]
        for r in df.itertuples():
            L.append(f"| {r.label} | {_f(r.total_t / S, 1)} | {_f(r.claimed_reduction_t / S, 1)} | "
                     f"{_f(r.real_reduction_t / S, 1)} | {_f(r.leakage_clh_pct, 0, unit='%')} | "
                     f"{_f(r.reshuffling_clh_pct, 0, unit='%')} | {_f(r.leakage_simple, 2)} | {_f(r.gap_closed, 1, True)} |")
        L += ["", f"Baseline import attribution: `{n.get('e1.baseline_import_attribution')}`. "
              "CLH ratios are n/a when their denominator is under 1% of its baseline, or when the "
              "regime doesn't account imports.", ""]
        if "exports_mwh" in df:
            L += [f"California's imports and exports ({EN}): " + "; ".join(
                f"{r.label}: in {_f(r.imports_mwh * 1e3 / S / 1e3, 1)}, out {_f(r.exports_mwh * 1e3 / S / 1e3, 1)}"
                for r in df.itertuples()) + ". Exports are generated by California plants, so their "
                "emissions are already in California's total.", ""]
    if "e3.mer_import_weighted" in n:
        L += ["## E3: marginal emission rate of imports", "",
              f"Under `{n['e3.primary_policy']}`, the import-weighted MER is "
              f"**{_f(n['e3.mer_import_weighted'], 3)} t/MWh** (up {_f(n['e3.mer_up_weighted'], 3)}, "
              f"down {_f(n['e3.mer_down_weighted'], 3)}). Hourly values range "
              f"{_f(n['e3.mer_min'], 3)}–{_f(n['e3.mer_max'], 3)}. The upward MER is undefined in "
              f"{n['e3.hours_up_infeasible']} periods because an import line binds.", ""]
        hf = f"e3.{n['e3.primary_policy']}.hydro_fixed.mer_import_weighted"
        if hf in n:
            L += [f"With hydro held at its base schedule (hour-isolated MER), the import-weighted "
                  f"MER is {_f(n[hf], 3)} t/MWh. The full re-optimization above is the primary measure.", ""]
    if "e4a.tolerance_share_of_gap" in n:
        L += ["## E4a: the model's approximation error", "",
              f"Acting on this model's d* ({n['e4a.coarse_d_star_exact'][0]:.2f}) costs "
              f"**{_f(n['e4a.tolerance_share_of_gap'], 2, True)} of the CA-only → West-wide gap** by the "
              f"finer model's reckoning (`{n['e4a.fine_data']}`, whose own d* is "
              f"{n['e4a.fine_d_star_exact'][0]:.2f}). Social-cost differences smaller than that regret can't "
              "be trusted, so it is the d* near-best tolerance. It measures only the representative-day "
              "averaging, so it's a lower bound.", ""]
    if "default_rate_sweep" in outs:
        ds = outs["default_rate_sweep"].tables["d_star"]
        L += ["## E4: the default rate", "",
              "| τ | φ | d* exact | d* within tolerance | d*_E | m̄ | gap closed at d* | gap closed at 0.428 |",
              "|---|---|---|---|---|---|---|---|"]
        for r in ds.itertuples():
            mb = getattr(r, "m_bar", float("nan"))
            L.append(f"| {r.tau:g} | {r.phi:g} | {r.d_star_exact_lo:.2f}–{r.d_star_exact_hi:.2f} | "
                     f"{r.d_star_lo:.2f}–{r.d_star_hi:.2f} | {r.d_star_E_lo:.2f}–{r.d_star_E_hi:.2f} | "
                     f"{_f(mb, 3)} | {_f(r.gap_closed, 1, True)} | {_f(r.gap_closed_reference, 1, True)} |")
        basis = n.get("e4.d_star_tolerance_basis", "total")
        what = "of the CA-only → West-wide gap" if basis == "gap" else "of minimum social cost (relative)"
        L += ["", f"Tolerance for 'within tolerance': {_f(n.get('e4.d_star_tolerance'), 4)} {what}. "
              "'Exact' = numerical ties on the step function.", ""]
        ft = outs["default_rate_sweep"].tables.get("d_star_by_friction_treatment")
        if ft is not None and len(ft):
            L += [f"How much trade friction counts as a real cost (primary: "
                  f"`{n.get('e4.trade_friction_in_social_cost')}`), at φ = 0:", "",
                  "| τ | Treatment | Share counted | d* exact | d* within tol. | gap closed at d* | at 0.428 |",
                  "|---|---|---|---|---|---|---|"]
            for r in ft[ft["phi"] == 0.0].itertuples():
                L.append(f"| {r.tau:g} | {r.treatment} | {r.share:.2f} | {r.d_star_exact_lo:.2f}–{r.d_star_exact_hi:.2f} | "
                         f"{r.d_star_lo:.2f}–{r.d_star_hi:.2f} | {_f(r.gap_closed, 1, True)} | "
                         f"{_f(r.gap_closed_reference, 1, True)} |")
            L.append("")
    if "scc_sweep" in outs:
        L += ["## E4b: the social cost of carbon", "",
              "Social cost is linear in τ_s for each d, so d*(τ_s) and the break-even values are exact "
              "(no extra solves).", ""]
        for key, v in sorted(n.items()):
            if key.startswith("e4b.") and key.endswith("d_star_range_over_scc"):
                L.append(f"- d* over τ_s in {n['e4b.scc_grid'][0]:g}–{n['e4b.scc_grid'][1]:g} $/t "
                         f"(`{key}`): {v[0]:.2f}–{v[1]:.2f}.")
        words = {"above": "beats 0.428 only above", "below": "beats 0.428 only below",
                 "never": "never beats 0.428 (costs more, cuts nothing)",
                 "always": "beats 0.428 at every τ_s"}
        L.append("- When does a CARB band point (+20%, +50%) beat 0.428, at φ = 0?")
        for key in sorted(k for k in n if k.startswith("e4b.") and k.endswith("_vs_reference_kind")
                          and ".phi0." in k):
            kind, v = n[key], n[key[:-len("_kind")]]
            when = f" ${v:,.0f}/t" if kind in ("above", "below") and v is not None else ""
            L.append(f"  - `{key[:-len('_kind')]}`: {words.get(kind, kind)}{when}.")
        L.append("")
    if "robustness" in outs:
        rb = outs["robustness"].tables["robustness"]
        lo, hi = n["e5.d_star_exact_range"]
        L += ["## E5: robustness (one factor at a time)", "",
              f"At τ = ${n.get('e5.price', 0):g}/t, φ = {n.get('e5.reshuffle_share', 0):g}.", "",
              f"Exact d* ranges over **{lo:.2f}–{hi:.2f}**; m̄ over "
              f"{n['e5.m_bar_range'][0]:.2f}–{n['e5.m_bar_range'][1]:.2f}; gap closed over "
              f"{_f(n['e5.gap_closed_range'][0], 0, True)}–{_f(n['e5.gap_closed_range'][1], 0, True)}.", "",
              "| Scenario | d* exact | d* within tol. | m̄ | gap closed |", "|---|---|---|---|---|"]
        for r in rb.itertuples():
            L.append(f"| {r.scenario} | {r.d_star_exact_lo:.2f}–{r.d_star_exact_hi:.2f} | "
                     f"{r.d_star_lo:.2f}–{r.d_star_hi:.2f} | {_f(r.m_bar, 3)} | {_f(r.gap_closed, 1, True)} |")
        L.append("")
    k = cfg.get("data", {}).get("hurdle_scale")
    L += ["## Conventions", "",
          "- Imports are gross flows into California; exports earn no credit.",
          *([f"- Trade friction: line hurdles × k = {k:g} (`data.hurdle_scale`). Social cost counts "
             f"them as treatment `{cfg['policy'].get('trade_friction_in_social_cost', 'all')}` "
             "(`policy.trade_friction_in_social_cost`; E4 also reports the other treatments)."]
            if k is not None else []),
          "- φ (reshuffle share) is reduced-form: how much clean out-of-state output importers can "
          "credibly claim through contracts, ownership and CARB's anti-shuffling rules.",
          f"- Social cost = generation cost + τ_s × real total emissions; τ_s = "
          f"{cfg['policy'].get('social_cost_of_carbon') or 'τ'} (config `policy.social_cost_of_carbon`).",
          "- Duals are reported with the textbook sign ($/MWh, price = +∂cost/∂demand).", "",
          "## Files", ""]
    L += [f"- `figures/{p.name}`" for p in figures]
    L += ["- `tables/*.csv`, `validation.json`, `paper_numbers.json`, `data_manifest.json`, `config.yaml`",
          "", f"Runtime: {n['runtime_s']} s."]
    return "\n".join(L) + "\n"
