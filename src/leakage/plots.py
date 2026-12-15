"""Figures F1-F7 with one shared style.

Rules: one y-axis per chart, direct labels where they help, a colorblind-safe
palette (the dataviz reference palette in its validated slot order), the same color for
the same regime in every figure, PNGs sized to read well on screen, and the data label on every figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, WASH = "#e1e0d9", "#c3c2b7", "#f0efec"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# One color per regime, in every figure. The first-deliverer family shares one hue;
# full reshuffling (phi = 1) is drawn dashed.
REGIME_COLORS = {"none": MUTED, "ca_only": SLOTS[0], "first_deliverer": SLOTS[1],
                 "importer_default": SLOTS[1], "importer_specified": SLOTS[1],
                 "west_wide": SLOTS[2]}
BAND_LABEL = "CARB +20–50% band"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "lines.solid_capstyle": "round",
})


def regime_color(rid: str) -> str:
    for name, col in REGIME_COLORS.items():
        if rid == name or rid.startswith(name + "_"):
            return col
    return INK2


def regime_style(rid: str) -> str:
    return (0, (5, 3)) if rid.endswith("_phi1") or rid.startswith("importer_specified") else "-"


class Figures:
    def __init__(self, outdir: Path, cfg: dict, label: str, run_name: str, days: float = 1.0):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        o = cfg.get("outputs", {})
        self.size = tuple(o.get("figure_size_in", (10, 5.6)))
        self.dpi = int(o.get("dpi", 200))
        self.label = label
        self.run_name = run_name
        self.written: list[Path] = []
        # Units follow what the periods stand for: one day (v1) or a year (v2).
        annual = days > 1.5
        self.em_scale, self.em_unit = (1e6, "Mt CO₂/yr") if annual else (1e3, "kt CO₂/day")
        self.usd_scale, self.usd_unit = (1e9, "$B/yr") if annual else (1e6, "$M/day")

    def new(self, title: str, subtitle: str, ncols: int = 1, sharey: bool = True,
            sharex: bool = False, width_ratios=None):
        fig, axes = plt.subplots(1, ncols, figsize=self.size, sharey=sharey, sharex=sharex,
                                 gridspec_kw={"width_ratios": width_ratios} if width_ratios else None)
        fig.subplots_adjust(top=0.80, bottom=0.17, left=0.08, right=0.97)
        fig.text(0.08, 0.94, title, fontsize=15, fontweight="bold", color=INK, ha="left")
        fig.text(0.08, 0.885, subtitle, fontsize=10.5, color=INK2, ha="left")
        return fig, axes

    def save(self, fig, name: str, note: str = "") -> Path:
        fig.text(0.08, 0.045, f"{self.label}." + (f"  {note}" if note else ""), fontsize=8,
                 color=MUTED, ha="left")
        fig.text(0.08, 0.018, f"Run: {self.run_name}", fontsize=7.5, color=MUTED, ha="left")
        path = self.outdir / f"{name}.png"
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        self.written.append(path)
        return path


def _band(ax, band, label=True):
    if band:
        ax.axvspan(band[0], band[1], color=WASH, zorder=0, lw=0)
        if label:
            ax.text((band[0] + band[1]) / 2, 0.98, BAND_LABEL, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=INK2)


def _vref(ax, x, text, y=0.90):
    ax.axvline(x, color=INK2, lw=1, zorder=1)
    ax.text(x, y, f" {text}", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2,
            ha="left", va="top")


# ---------------------------------------------------------------------------
# F1: claimed vs real reductions by regime
# ---------------------------------------------------------------------------
def f1_claimed_vs_real(F: Figures, e1: pd.DataFrame, tau: float):
    df = e1[e1["regime"] != "none"].reset_index(drop=True)
    fig, axes = F.new(f"Claimed cuts vs. real cuts at ${tau:g}/t",
                      f"Emission reduction vs. no policy, {F.em_unit} (positive = reduction)",
                      ncols=2, sharey=True, sharex=True)
    y = np.arange(len(df))
    vals = {"Claimed by California's books": df["claimed_reduction_t"] / F.em_scale,
            "Real change in total Western emissions": df["real_reduction_t"] / F.em_scale}
    hi = max(v.max() for v in vals.values())
    lo = min(v.min() for v in vals.values())
    span = hi - min(lo, 0)
    for ax, (name, v) in zip(axes, vals.items()):
        ax.barh(y, v, height=0.5, color=[regime_color(r) for r in df["id"]], zorder=2)
        for yi, vi in zip(y, v):
            ax.annotate(f"{vi:+.1f}", (vi, yi), xytext=(5 if vi >= 0 else -5, 0),
                        textcoords="offset points", va="center",
                        ha="left" if vi >= 0 else "right", fontsize=9.5, color=INK)
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(lo, 0) - 0.12 * span, hi + 0.15 * span)
        ax.set_xlabel(F.em_unit)
    axes[0].set_yticks(y, df["label"])
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.27, wspace=0.12)
    return F.save(fig, "F1_claimed_vs_real",
                  "Claimed = books A at no-policy dispatch minus books under the policy (imports at "
                  "exporter-average rate in the baseline).")


# ---------------------------------------------------------------------------
# F2: total emissions vs carbon price
# ---------------------------------------------------------------------------
def f2_emissions_vs_price(F: Figures, e2: pd.DataFrame):
    d_values = sorted(e2.loc[e2["regime"] == "first_deliverer", "default_rate"].unique())
    d_note = f" First deliverer uses d = {', '.join(f'{d:g}' for d in d_values)}." if d_values else ""
    fig, axes = F.new("Only a West-wide price moves total emissions",
                      f"Total Western power-sector CO₂ by carbon price, {F.em_unit}. Right: the "
                      "California-only designs, zoomed in." + d_note, ncols=2, sharey=False,
                      width_ratios=[1, 1])
    S = F.em_scale
    none_total = e2["none_total_t"].iloc[0] / S
    xmax = e2["tau"].max()
    for k, ax in enumerate(axes):
        ax.hlines(none_total, 0, xmax, color=MUTED, lw=1.5, ls=(0, (2, 2)), zorder=1, label="No policy")
        ends = [(none_total, "No policy", MUTED)]
        for rid, g in e2.groupby("id", sort=False):
            if k == 1 and rid.startswith("west_wide"):
                continue
            g = g.sort_values("tau")
            r0 = g.iloc[0]
            name = (f"First deliverer, φ={r0['reshuffle_share']:g}" if r0["regime"] == "first_deliverer"
                    else r0["label"])
            ax.plot(g["tau"], g["total_t"] / S, color=regime_color(rid), ls=regime_style(rid),
                    lw=2, label=name, zorder=3)
            ends.append((g["total_t"].iloc[-1] / S, name, regime_color(rid)))
        ax.set_xticks(np.arange(0, xmax + 1, 50))
        ax.set_xlabel("Carbon price τ ($/t CO₂)")
        if k == 0:
            ww = [e for e in ends if e[1].startswith("West")]
            _end_labels(ax, xmax, ww)
            ax.text(xmax, none_total * 1.011, "California-only designs ", ha="right", va="bottom",
                    fontsize=8.5, color=INK2)
            ax.set_xlim(0, xmax * 1.45)
            ax.set_ylabel(F.em_unit)
        else:
            vals = e2[~e2["id"].str.startswith("west_wide")]["total_t"] / S
            pad = (vals.max() - min(vals.min(), none_total)) * 0.25
            ax.set_ylim(min(vals.min(), none_total) - pad, vals.max() + pad)
            _end_labels(ax, xmax, [e for e in ends], min_gap_frac=0.07)
            ax.set_xlim(0, xmax * 1.9)
            ax.legend(loc="lower left", fontsize=8.5)
    fig.subplots_adjust(wspace=0.18)
    return F.save(fig, "F2_emissions_vs_price",
                  "First deliverer φ=1 coincides with CA plants only (reshuffling neutrality, P3).")


def _end_labels(ax, x, ends, min_gap_frac=0.045):
    """Direct end labels. Series ending at the same value share one label."""
    ylo, yhi = ax.get_ylim()
    gap = (yhi - ylo) * min_gap_frac
    ends = sorted(ends, key=lambda e: e[0])
    groups: list[list] = []
    for e in ends:
        if groups and abs(e[0] - groups[-1][-1][0]) < 3.4e-4 * max(abs(e[0]), 1.0):   # identical lines
            groups[-1].append(e)
        else:
            groups.append([e])
    placed = []
    for g in groups:
        yv = g[0][0]
        ypos = max(yv, placed[-1] + gap) if placed else yv
        placed.append(ypos)
        text = " = ".join(e[1] for e in g)
        ax.annotate(text, (x, yv), xytext=(x * 1.02, ypos), textcoords="data", fontsize=8.5,
                    color=INK, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8) if abs(ypos - yv) > 1e-9 else None)
        for _, _, col in g:
            ax.plot([x], [yv], "o", ms=6, color=col, mec=SURFACE, mew=2, zorder=4)


# ---------------------------------------------------------------------------
# F3: hourly MER of imports
# ---------------------------------------------------------------------------
def f3_mer(F: Figures, e3: pd.DataFrame, labels: dict, mbar: dict, d0: float, band):
    """One panel per policy (facets, not a fourth hue: no fourth slot clears the all-pairs
    palette check next to the three regime colors). The policies come first and the
    no-policy reference last, drawn in the reference gray it has in every figure."""
    pids = sorted(dict.fromkeys(e3["policy"]), key=lambda p: p == "none")
    fig, axes = F.new("The marginal emission rate of imports, hour by hour",
                      "tCO₂ per MWh added to out-of-state emissions by one more MWh of California "
                      "imports. Whiskers: up vs. down.", ncols=len(pids), sharey=True)
    fig.subplots_adjust(top=0.74, wspace=0.08)
    axes = np.atleast_1d(axes)
    ymax = max(0.9, float(e3[["mer_up", "mer_down"]].max().max()) * 1.25)
    for ax, pid in zip(axes, pids):
        col = regime_color(pid)
        g = e3[(e3["policy"] == pid) & (e3["imports_mw"] > 1)]
        if band:
            ax.axhspan(band[0], band[1], color=WASH, zorder=0, lw=0, label=BAND_LABEL)
        ax.axhline(d0, color=INK, lw=1, zorder=2, label=f"CARB default {d0:g}")
        ax.vlines(g["hour"], g[["mer_up", "mer_down"]].min(axis=1),
                  g[["mer_up", "mer_down"]].max(axis=1), color=col, lw=1.2, alpha=0.7, zorder=3)
        both = g["mer_up"].notna() & g["mer_down"].notna()
        ax.plot(g["hour"][both], g["mer"][both], "o", ms=6.5, color=col, mec=SURFACE, mew=1.5, zorder=4)
        ax.plot(g["hour"][~both], g["mer"][~both], "o", ms=6.5, mfc=SURFACE, mec=col, mew=1.5, zorder=4)
        title = labels[pid] + (" (reference)" if pid == "none" else "")
        ax.set_title(f"{title}\nimport-weighted mean {mbar[pid]:.2f} t/MWh", loc="left",
                     fontsize=9.5, linespacing=1.5)
        ax.set_xticks(range(0, 24, 6))
        ax.set_xlim(-0.8, 23.8)
        ax.set_ylim(-0.03, ymax)
        ax.set_xlabel("Hour of the representative day")
    axes[0].set_ylabel("tCO₂/MWh")
    axes[0].legend(loc="upper left", fontsize=9)
    return F.save(fig, "F3_mer_by_hour",
                  "Hollow: import line binds, only the downward MER exists. Hours with no imports omitted.")


def f3_mer_seasons(F: Figures, e3: pd.DataFrame, pid: str, label: str, mbar: float, d0: float, band):
    """F3 for several day blocks: one panel per block (season) for the primary policy.
    Dots: full re-optimization (primary); diamonds: hydro held at its base schedule."""
    blocks = list(dict.fromkeys(e3["day_block"]))
    fig, axes = F.new("The marginal emission rate of imports, hour by hour",
                      f"{label}: tCO₂ added out of state per extra MWh of CA imports "
                      f"(import-weighted mean {mbar:.2f}).",
                      ncols=len(blocks), sharey=True)
    fig.subplots_adjust(top=0.76, wspace=0.08)
    axes = np.atleast_1d(axes)
    col = regime_color(pid)
    g_all = e3[(e3["policy"] == pid) & (e3["imports_mw"] > 1)]
    ymax = max(0.9, float(g_all[["mer_up", "mer_down"]].max().max()) * 1.15)
    ymin = min(-0.03, float(g_all[["mer_up", "mer_down"]].min().min()) * 1.15)
    for ax, b in zip(axes, blocks):
        if band:
            ax.axhspan(band[0], band[1], color=WASH, zorder=0, lw=0, label=BAND_LABEL)
        ax.axhline(d0, color=INK, lw=1, zorder=2, label=f"CARB default {d0:g}")
        for variant, marker, ms in (("full", "o", 6), ("hydro_fixed", "D", 4.5)):
            g = g_all[(g_all["day_block"] == b) & (g_all["variant"] == variant)]
            if g.empty:
                continue
            name = "Full re-optimization" if variant == "full" else "Hydro held fixed"
            ax.plot(g["hour"], g["mer"], marker, ms=ms, color=col if variant == "full" else SURFACE,
                    mec=col, mew=1.5, ls="none", zorder=4, label=name)
        ax.set_title(str(b).capitalize(), loc="left", fontsize=10)
        ax.set_xticks(range(0, 24, 6))
        ax.set_xlim(-0.8, 23.8)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Hour (PST)")
    axes[0].set_ylabel("tCO₂/MWh")
    axes[0].legend(loc="upper left", fontsize=8)
    return F.save(fig, "F3_mer_by_hour",
                  "Representative day of each season; hours with no imports omitted. Hourly values come from one of "
                  "several equally optimal dispatches; the import-weighted mean is stable (±0.004).")


# ---------------------------------------------------------------------------
# F4: social cost (and emissions) vs default rate, one panel per phi
# ---------------------------------------------------------------------------
def f4_default_rate(F: Figures, sweep: pd.DataFrame, dstar: pd.DataFrame, tau: float, d0: float,
                    band, metric: str = "social_cost"):
    sw = sweep[sweep["tau"] == tau]
    ds = dstar[dstar["tau"] == tau].set_index("phi")
    phis = sorted(sw["phi"].unique())
    if metric == "social_cost":
        title = f"How much does the default rate matter? (τ = ${tau:g}/t)"
        sub = (f"Social cost above the West-wide first best, {F.usd_unit}. "
               "Lower is better; one panel per reshuffling share φ.")
        name = f"F4_social_cost_vs_d_tau{tau:g}"
    else:
        title = f"Real emissions vs. the default rate (τ = ${tau:g}/t)"
        sub = f"Total Western CO₂, {F.em_unit}; one panel per reshuffling share φ."
        name = f"F4E_emissions_vs_d_tau{tau:g}"
    fig, axes = F.new(title, sub, ncols=len(phis), sharey=True)
    fig.subplots_adjust(top=0.74)
    axes = np.atleast_1d(axes)
    col = REGIME_COLORS["first_deliverer"]
    ymin, ymax = np.inf, -np.inf
    for ax, phi in zip(axes, phis):
        g = sw[sw["phi"] == phi].sort_values("d")
        s = ds.loc[phi]
        _band(ax, band, label=False)
        ax.axvline(d0, color=INK2, lw=1, zorder=1)
        if metric == "social_cost":
            yv = (g["social_cost_usd"] - s["sc_west_wide_usd"]) / F.usd_scale
            ref = (s["sc_ca_only_usd"] - s["sc_west_wide_usd"]) / F.usd_scale
            ax.axhline(ref, color=REGIME_COLORS["ca_only"], lw=1.5, ls=(0, (2, 2)), zorder=1)
            ax.axhline(0, color=REGIME_COLORS["west_wide"], lw=1.5, ls=(0, (2, 2)), zorder=1)
            ymin, ymax = min(ymin, 0, yv.min()), max(ymax, ref, yv.max())
            lo, hi = s["d_star_exact_lo"], s["d_star_exact_hi"]
            ystar = (s["sc_min_usd"] - s["sc_west_wide_usd"]) / F.usd_scale
            tag = "d* = " + _interval(lo, hi) + f"  ·  gap closed {_pct(s['gap_closed'])}"
        else:
            yv = g["total_t"] / F.em_scale
            ymin, ymax = min(ymin, yv.min()), max(ymax, yv.max())
            lo, hi = s["d_star_E_lo"], s["d_star_E_hi"]
            ystar = s["total_min_t"] / F.em_scale
            tag = "d*ₑ = " + _interval(lo, hi)
        # the argmin plateau as a light wash, so it never hides the curve
        ax.axvspan(lo - 0.01, hi + 0.01, color=col, alpha=0.13, lw=0, zorder=0)
        ax.plot(g["d"], yv, color=col, lw=2, drawstyle="steps-mid", zorder=3,
                ls=regime_style(f"first_deliverer_phi{'1' if phi == 1 else '0'}"))
        ax.plot([(lo + hi) / 2], [ystar], "o", ms=7, color=INK, mec=SURFACE, mew=2, zorder=5)
        ax.set_title(f"φ = {phi:g}\n{tag}", loc="left", fontsize=9.5, linespacing=1.5)
        ax.set_xlim(-0.02, max(g["d"]) + 0.02)
        ax.set_xticks([0, 0.4, 0.8, 1.2])
        ax.set_xlabel("Default rate d (t/MWh)")
    pad = (ymax - ymin) * 0.08
    axes[0].set_ylim(ymin - pad, ymax + pad)
    if metric == "social_cost":
        axes[0].set_ylabel(f"{F.usd_unit} above first best")
        y_ref = (ds.iloc[0]["sc_ca_only_usd"] - ds.iloc[0]["sc_west_wide_usd"]) / F.usd_scale
        axes[-1].text(1.0, y_ref, "CA plants only ", fontsize=8, color=INK2, ha="right", va="bottom",
                      transform=axes[-1].get_yaxis_transform())
        axes[-1].text(1.0, 0, "West-wide ", fontsize=8, color=INK2, ha="right", va="bottom",
                      transform=axes[-1].get_yaxis_transform())
    else:
        axes[0].set_ylabel(F.em_unit)
    note = (f"Vertical line: CARB default {d0:g}; gray: {BAND_LABEL}; orange wash and dot: the "
            "exact argmin. Steps: dispatch changes at discrete d.")
    fig.subplots_adjust(wspace=0.08)
    return F.save(fig, name, note)


def _interval(lo: float, hi: float) -> str:
    return f"{lo:.2f}" if lo == hi else f"{lo:.2f}–{hi:.2f}"


def _pct(v: float) -> str:
    v = 0.0 if abs(v) < 0.005 else v
    return f"{100 * v:.0f}%"


# ---------------------------------------------------------------------------
# F5: d* across robustness scenarios
# ---------------------------------------------------------------------------
SCENARIO_LABELS = {"base": "Base case", "gas_price": "Gas price", "coal_price": "Coal price",
                   "hydro_energy": "Hydro energy", "line_capacity": "Line capacity",
                   "ca_interties": "CA intertie capacity", "hurdle": "Line hurdles",
                   "trade_friction": "Trade friction"}


def tolerance_label(tol: float, basis: str) -> str:
    if basis == "gap":
        return f"d* range within {100 * tol:.2g}% of the CA-only → West-wide gap"
    return f"d* range within {100 * tol:.2g}% of minimum social cost"


def f5_robustness(F: Figures, e5: pd.DataFrame, d0: float, band, tau: float,
                  tol: float = 0.001, basis: str = "total"):
    fig, ax = F.new("How the best default rate moves across scenarios",
                    f"Social-cost-minimizing default rate by scenario, τ = ${tau:g}/t, φ = 0. "
                    "One factor changed at a time.")
    df = e5.reset_index(drop=True)
    labels = [SCENARIO_LABELS["base"] if r.factor == "base"
              else f"Trade friction k = {r.level:g}" if r.factor == "trade_friction"
              else f"{SCENARIO_LABELS.get(r.factor, r.factor)} ×{r.level:g}" for r in df.itertuples()]
    y = np.arange(len(df))
    _band(ax, band)
    ax.axvline(d0, color=INK, lw=1.2, zorder=1)
    col = REGIME_COLORS["first_deliverer"]
    ax.hlines(y, df["d_star_lo"], df["d_star_hi"], color=col, alpha=0.35, lw=7, zorder=2,
              label=tolerance_label(tol, basis))
    ax.hlines(y, df["d_star_exact_lo"], df["d_star_exact_hi"], color=col, lw=7, zorder=3)
    ax.plot((df["d_star_exact_lo"] + df["d_star_exact_hi"]) / 2, y, "o", ms=8, color=col,
            mec=SURFACE, mew=2, zorder=4, label="d* (exact argmin)")
    ax.plot(df["m_bar"], y, "D", ms=6.5, mfc=SURFACE, mec=INK2, mew=1.5, zorder=4,
            label="m̄, import-weighted MER at d = 0.428")
    for yi, g in zip(y, df["gap_closed"]):
        ax.text(1.27, yi, _pct(g), va="center", ha="right", fontsize=9, color=INK)
    ax.text(1.27, -0.9, "gap closed", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.03, 1.3)
    ax.set_xlabel("Default rate d (tCO₂/MWh)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.18, 0.86),
               ncol=3, fontsize=8.5)
    fig.subplots_adjust(left=0.18, top=0.78)
    return F.save(fig, "F5_robustness_d_star",
                  f"Vertical line: CARB default {d0:g}. Gap closed = share of the CA-only → West-wide "
                  "social-cost gap recovered at d*.")


# ---------------------------------------------------------------------------
# F6: dispatch stack by hour
# ---------------------------------------------------------------------------
TECH_GROUPS = [("Nuclear & geothermal", ("nuclear", "geothermal")), ("Wind & solar", ("wind", "solar")),
               ("Hydro", ("hydro",)), ("Coal", ("coal",)), ("Gas CC", ("gas CC",)),
               ("Gas peaker & steam", ("gas peaker", "gas CT", "gas steam")),
               ("Other", ("oil", "biomass", "other"))]
GROUP_COLORS = dict(zip([g for g, _ in TECH_GROUPS] + ["Imports"], SLOTS))


def tech_group_check(techs) -> None:
    """Every technology must belong to a group, or it would silently vanish from F6."""
    known = {t for _, ts in TECH_GROUPS for t in ts}
    missing = sorted(set(techs) - known)
    if missing:
        raise ValueError(f"technologies with no F6 group: {missing}")


def f6_dispatch(F: Figures, disp: pd.DataFrame, policy_label: str, regulated: str,
                block: str | None = None):
    tech_group_check(disp["tech"].unique())
    regions = list(dict.fromkeys(disp["region"]))
    when = "" if block is None else f" ({block} representative day)"
    fig, axes = F.new(f"Dispatch by hour: {policy_label}{when}",
                      "Generation stacked by technology, GW; line = demand. Imports and exports "
                      "close each region's balance.", ncols=len(regions), sharey=True)
    axes = np.atleast_1d(axes)
    present = [(g, ts) for g, ts in TECH_GROUPS if disp["tech"].isin(ts).any()]
    for ax, region in zip(axes, regions):
        d = disp[disp["region"] == region]
        hours = sorted(d["hour"].unique())
        stack = []
        for gname, techs in present:
            v = d[d["tech"].isin(techs)].groupby("hour")["mw"].sum().reindex(hours, fill_value=0)
            stack.append((gname, v.to_numpy() / 1e3))
        flow = d.groupby("hour")[["net_import_mw", "demand_mw"]].first().reindex(hours)
        imports = np.clip(flow["net_import_mw"].to_numpy(), 0, None) / 1e3
        stack.append(("Imports", imports))
        ys = np.vstack([v for _, v in stack])
        ax.stackplot(hours, ys, colors=[GROUP_COLORS[n] for n, _ in stack], edgecolor=SURFACE,
                     linewidth=0.8, labels=[n for n, _ in stack], zorder=2)
        ax.plot(hours, flow["demand_mw"] / 1e3, color=INK, lw=2, zorder=3, label="Demand")
        ax.set_title(region, loc="left", fontsize=11)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(0, 23)
        ax.set_xlabel("Hour")
    axes[0].set_ylabel("GW")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="center right", fontsize=8.5)
    fig.subplots_adjust(right=0.80, wspace=0.08)
    return F.save(fig, "F6_dispatch_stack" + ("" if block is None else f"_{block}"),
                  "Exports appear as generation above demand in the exporting region. "
                  "Values: tables/dispatch.csv.")


# ---------------------------------------------------------------------------
# F7: the best default rate as a function of the social cost of carbon
# ---------------------------------------------------------------------------
def f7_scc(F: Figures, env: pd.DataFrame, tau: float, d0: float, band, breakevens: dict):
    """d*(tau_s) at the headline tau and phi = 0, from the exact lower envelope."""
    e = env[(env["tau"] == tau) & (env["phi"] == 0.0)].sort_values("scc_lo")
    fig, ax = F.new("The best default rate depends on how much carbon damage is worth",
                    f"Social-cost-minimizing default rate d* as the social cost of carbon τ_s varies; "
                    f"τ = ${tau:g}/t, φ = 0. Exact: no extra solves (social cost is linear in τ_s).")
    col = REGIME_COLORS["first_deliverer"]
    if band:
        ax.axhspan(band[0], band[1], color=WASH, zorder=0, lw=0)
        ax.text(0.01, (band[0] + band[1]) / 2, BAND_LABEL, transform=ax.get_yaxis_transform(),
                fontsize=8, color=INK2, va="center")
    ax.axhline(d0, color=INK, lw=1.2, zorder=1)
    ax.text(0.01, d0, f" CARB default {d0:g}", transform=ax.get_yaxis_transform(), fontsize=8,
            color=INK, va="bottom")
    for r in e.itertuples():
        ax.fill_between([r.scc_lo, r.scc_hi], r.d_lo, r.d_hi + 1e-3, color=col, alpha=0.35, lw=0, zorder=2)
        ax.hlines((r.d_lo + r.d_hi) / 2, r.scc_lo, r.scc_hi, color=col, lw=2.5, zorder=3)
    shown = []
    for name, v in breakevens.items():
        if v is not None and np.isfinite(v) and v < e["scc_hi"].max():
            shown.append(name)
            ax.axvline(v, color=INK2, lw=1, ls=(0, (2, 2)), zorder=1)
            ax.text(v, 0.97, f" {name}: ${v:,.0f}/t", transform=ax.get_xaxis_transform(),
                    fontsize=8, color=INK2, va="top", rotation=90)
    ax.set_xlim(0, e["scc_hi"].max())
    ax.set_ylim(-0.03, 1.25)
    ax.set_xlabel("Social cost of carbon τ_s ($/t CO₂)")
    ax.set_ylabel("Best default rate d* (t/MWh)")
    top = e["scc_hi"].max()
    note = ("Dashed: τ_s above which the CARB band point beats 0.428." if shown else
            f"The CARB band points don't beat 0.428 for any τ_s up to ${top:,.0f}/t (see e4b break-evens).")
    return F.save(fig, "F7_d_star_vs_scc", "Bars: d values tied at the minimum. " + note)


def make_all(F: Figures, outs: dict, cfg: dict) -> list[Path]:
    """Draw every figure whose experiment ran."""
    pol = cfg["policy"]
    d0, band, tau = float(pol["default_rate"]), pol.get("carb_band"), float(pol["headline_price"])
    if "regime_compare" in outs:
        e1 = outs["regime_compare"].tables["regime_compare"]
        f1_claimed_vs_real(F, e1, tau)
        disp = outs["regime_compare"].tables.get("dispatch")
        if disp is not None:
            blocks = list(dict.fromkeys(disp["day_block"])) if "day_block" in disp else [None]
            for b in blocks:
                d = disp if b is None or len(blocks) == 1 else disp[disp["day_block"] == b]
                f6_dispatch(F, d, disp["policy_label"].iloc[0], cfg["policy"].get("regulated", "CA"),
                            block=None if len(blocks) == 1 else b)
    if "price_sweep" in outs:
        f2_emissions_vs_price(F, outs["price_sweep"].tables["price_sweep"])
    if "mer_profile" in outs:
        o = outs["mer_profile"]
        e3 = o.tables["mer_profile"]
        labels = dict(zip(e3["policy"], e3["policy_label"]))
        mbar = {pid: o.numbers[f"e3.{pid}.mer_import_weighted"] for pid in labels}
        if "day_block" in e3 and e3["day_block"].nunique() > 1:
            pid = o.numbers["e3.primary_policy"]
            f3_mer_seasons(F, e3, pid, labels[pid], mbar[pid], d0, band)
        else:
            f3_mer(F, e3[e3["variant"] == "full"] if "variant" in e3 else e3, labels, mbar, d0, band)
    if "default_rate_sweep" in outs:
        o = outs["default_rate_sweep"]
        for t in sorted(o.tables["d_star"]["tau"].unique(), key=lambda v: v != tau):
            f4_default_rate(F, o.tables["default_rate_sweep"], o.tables["d_star"], t, d0, band)
            f4_default_rate(F, o.tables["default_rate_sweep"], o.tables["d_star"], t, d0, band,
                            metric="emissions")
    if "robustness" in outs:
        n4 = outs.get("default_rate_sweep")
        tol = n4.numbers.get("e4.d_star_tolerance", 0.001) if n4 else 0.001
        basis = n4.numbers.get("e4.d_star_tolerance_basis", "total") if n4 else "total"
        f5_robustness(F, outs["robustness"].tables["robustness"], d0, band,
                      float(cfg["experiments"]["robustness"]["price"]), tol, basis)
    if "scc_sweep" in outs:
        o = outs["scc_sweep"]
        k = f"e4b.tau{_num_key(tau)}.phi0"
        be = {f"+{round(100 * (x / d0 - 1))}%": o.numbers.get(f"{k}.break_even_scc_band{i}_vs_reference")
              for i, x in enumerate(band or [])}
        f7_scc(F, o.tables["scc_envelope"], tau, d0, band, be)
    return F.written


def _num_key(x: float) -> str:
    from .policies import num_key
    return num_key(x)
