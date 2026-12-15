"""The paper's figures V1, V2 and V4-V7: pictures of the model and its main results.

    python paper/make_figures.py        # writes paper/figures/V*.png

V1  the network: three regions, generation mix, power flows (main case, re-solved)
V2  the small example (MATH §5): how the default rate decides an import, solved across d
V4  extra social cost of each default rate at $50/t (from the run's sweep table)
V5  change in emissions from raising d vs. from reshuffling
V6  the best default rate against the value of CO2 damage, 2023 and 2022 (exact envelopes)
V7  claimed vs. real emission cuts by policy (a plain-language F1)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from leakage.config import load_config, network_from_config, options_from_config  # noqa: E402
from leakage.data import network_from_dict  # noqa: E402
from leakage.model import ModelOptions, solve  # noqa: E402
from leakage.plots import (AXIS, GROUP_COLORS, INK, INK2, MUTED, SLOTS, SURFACE,  # noqa: E402
                           TECH_GROUPS, WASH, Figures, plt, tech_group_check)
from leakage.policies import Policy  # noqa: E402

plt.rcParams["text.parse_math"] = False     # dollar signs are money here, not math

OUT = ROOT / "paper" / "figures"
RUN = ROOT / "results" / "2023"
RUN_2022 = ROOT / "results" / "2022"
EPA_SCC = (190, 230)   # EPA 2023 estimate, $/t CO2: 2020 emissions (2020 $, 2% discount) to 2030 emissions
REGION_NAMES = {"CA": "California", "NW": "Northwest", "SW": "Southwest"}
# Schematic positions (rough geography): NW top, CA lower left, SW right.
POS = {"NW": (2.9, 3.4), "CA": (1.75, 0.95), "SW": (6.6, 1.8)}
BOX_W, BOX_H = 3.0, 1.5


class PaperFigures(Figures):
    """Wide figures: a slightly smaller canvas at the same pixel size (so text reads larger)
    and a single short source line instead of the two-line run footer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size, self.dpi = (8.8, 4.95), 227

    def save(self, fig, name: str, note: str = "") -> Path:
        if note:
            fig.text(0.08, 0.03, note, fontsize=8.5, color=MUTED, ha="left")
        path = self.outdir / f"{name}.png"
        fig.savefig(path, dpi=self.dpi)
        plt.close(fig)
        self.written.append(path)
        return path


def main_case(cfg):
    net = network_from_config(cfg)
    c = cfg["calibration"]
    pol = Policy("first_deliverer", float(c["price"]), float(c["default_rate"]), 0.0)
    return net, pol, solve(net, pol, options_from_config(cfg))


# ---------------------------------------------------------------------------
# V1: the network
# ---------------------------------------------------------------------------
def _mix(net, res, region):
    """Annual generation (TWh) by F6 technology group for one region."""
    mwh = res.dispatch.to_numpy(float) @ net.weights
    gens = net.gens.assign(mwh=mwh)
    g = gens[gens["region"] == region]
    return [(name, g.loc[g["tech"].isin(techs), "mwh"].sum() / 1e6) for name, techs in TECH_GROUPS]


def _node(ax, region, net, res):
    x, y = POS[region]
    x0 = x - BOX_W / 2 + 0.15
    ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=WASH, ec=AXIS, lw=1, zorder=3))
    demand = (net.load[net.regions.index(region)] @ net.weights) / 1e6
    mix = _mix(net, res, region)
    total = sum(v for _, v in mix)
    ax.text(x0, y + 0.47, REGION_NAMES[region], fontsize=13, fontweight="bold", color=INK,
            va="center", zorder=4)
    ax.text(x0, y + 0.16, f"Uses {demand:,.0f} TWh/yr", fontsize=10, color=INK2, va="center", zorder=4)
    left, bar_w = x0, BOX_W - 0.3
    for name, v in mix:
        if v > 0:
            seg = bar_w * v / total
            ax.add_patch(plt.Rectangle((left, y - 0.2), seg, 0.24, fc=GROUP_COLORS[name], ec=SURFACE,
                                       lw=1.2, zorder=4))
            left += seg
    ax.text(x0, y - 0.48, f"Generates {total:,.0f} TWh/yr", fontsize=10, color=INK2, va="center", zorder=4)


def _edge_point(a, b):
    """Where the segment from box a's center toward box b leaves box a."""
    (x0, y0), (x1, y1) = POS[a], POS[b]
    dx, dy = x1 - x0, y1 - y0
    s = min((BOX_W / 2 + 0.08) / abs(dx) if dx else np.inf, (BOX_H / 2 + 0.08) / abs(dy) if dy else np.inf)
    return np.array([x0 + s * dx, y0 + s * dy])


def v1_network(F, net, res):
    fig, ax = F.new("Our model of the Western grid (2023)",
                    "Bars: where each region’s power comes from. Arrows: power sent between regions.")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)      # headroom so the legend sits above the Southwest box
    ax.axis("off")
    flows = res.flows.to_numpy(float) @ net.weights / 1e6       # TWh/yr per line
    lines = net.lines.reset_index(drop=True)
    for i, ln in lines.iterrows():
        twh = flows[i]
        if twh <= 0.05:      # only directions that carry power; a pair never needs two arrows
            continue
        a, b = ln["from_region"], ln["to_region"]
        p0, p1 = _edge_point(a, b), _edge_point(b, a)
        col = GROUP_COLORS["Imports"] if b == net.regulated else INK2
        ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="-|>", mutation_scale=18,
                                     color=col, zorder=2, lw=1.5 + 7.0 * twh / flows.max(),
                                     shrinkA=0, shrinkB=0))
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        normal = np.array([-u[1], u[0]])
        out = (p0 + p1) / 2 - np.mean(list(POS.values()), axis=0)   # label outside the triangle
        n_out = normal * (1 if normal @ out > 0 else -1)
        if abs(u[1]) > 0.7:   # near-vertical arrow: put the label straight beside it
            mid = (p0 + p1) / 2 + np.array([0.9 * np.sign(n_out[0]), 0.0])
        else:
            mid = (p0 + p1) / 2 + 0.4 * n_out
        ax.text(mid[0], mid[1], f"{twh:,.1f} TWh/yr", fontsize=10.5, color=INK, ha="center", va="center",
                zorder=5)
    for r in net.regions:
        _node(ax, r, net, res)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=GROUP_COLORS[n]) for n, _ in TECH_GROUPS]
    handles += [plt.Line2D([0], [0], color=GROUP_COLORS["Imports"], lw=3)]
    labels = [n for n, _ in TECH_GROUPS] + ["Power sent to California"]
    ax.legend(handles, labels, loc="upper right", fontsize=9.5, title="Power source", ncol=2,
              columnspacing=1.0, title_fontsize=10, alignment="left")
    imports = (res.imports @ net.weights) / 1e6
    ax.text(10, 0.1, f"California imports: {imports:,.0f} TWh/yr\nWestern emissions: "
            f"{res.total_t / 1e6:,.0f} Mt CO₂/yr", fontsize=10.5, color=INK, ha="right", va="bottom",
            linespacing=1.5)
    return F.save(fig, "V1_network", "Today’s rule (default rate 0.428, no reshuffling), carbon price $33/t. "
                  "78 groups of plants, 4 typical days.")


# ---------------------------------------------------------------------------
# V2: the toy, solved across d
# ---------------------------------------------------------------------------
def v2_toy(F):
    spec = yaml.safe_load((ROOT / "tests" / "oracle" / "toy_case.yaml").read_text(encoding="utf-8"))
    net = network_from_dict(spec["network"], label="Toy example (MATH §5)")
    tau = float(spec["carbon_price"])
    opts = ModelOptions(**spec["model"])
    ds = np.round(np.arange(0, 1.2001, 0.005), 3)
    tons = np.array([solve(net, Policy("first_deliverer", tau, d, 0.0), opts).total_t for d in ds])
    g = net.gens.set_index("name")
    c_ca = g.loc["CA gas", "cost"] + tau * g.loc["CA gas", "co2_rate"]
    fig, ax = F.new("Toy example: how the default rate decides an import",
                    f"Cost of one more MWh for California, carbon price ${tau:.0f}/t. "
                    "California imports when an import costs less than its own gas.")
    fig.subplots_adjust(right=0.79)
    edges = [0.0] + [float(ds[i]) for i in range(1, len(ds)) if abs(tons[i] - tons[i - 1]) > 1e-6] + [1.2]
    notes = {68: "Imports old gas\nand coal\n68 t (leakage)", 64: "Imports coal only\n64 t (same as no policy)",
             40: "No imports\n40 t (best possible)"}
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        t = tons[np.searchsorted(ds, (lo + hi) / 2)]
        if k % 2 == 0:
            ax.axvspan(lo, hi, color=WASH, lw=0, zorder=0)
        ax.text((lo + hi) / 2, 0.97, notes.get(int(round(t)), f"{t:.0f} t"), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10, color=INK, linespacing=1.4)
    d = np.linspace(0, 1.2, 50)
    series = [("California gas", f"${c_ca:.0f}", np.full_like(d, c_ca), GROUP_COLORS["Gas CC"])]
    for name, group in [("WEST old gas", "Gas peaker & steam"), ("WEST coal", "Coal")]:
        c = g.loc[name, "cost"]
        series.append((f"Imported {name.split(' ', 1)[1]}", f"${c:.0f} + {tau:.0f}d", c + tau * d,
                       GROUP_COLORS[group]))
    for label, formula, y, col in series:
        ax.plot(d, y, color=col, lw=2.6, zorder=3)
        ax.text(1.215, y[-1], f"{label}\n{formula}", fontsize=10, color=INK, va="center", ha="left",
                linespacing=1.3, clip_on=False)
    for x in edges[1:-1]:
        ax.axvline(x, color=INK2, lw=1, ls=(0, (2, 2)), zorder=1)
        ax.text(x, 0.02, f" {x:.2f}", transform=ax.get_xaxis_transform(), fontsize=10, color=INK2)
    ax.axvline(0.428, ymax=0.8, color=INK, lw=1.2, zorder=1)
    ax.text(0.428, 0.78, " today: 0.428", transform=ax.get_xaxis_transform(), fontsize=10, color=INK, va="top")
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Default rate d (t CO₂/MWh)")
    ax.set_ylabel("$ per MWh delivered to California")
    return F.save(fig, "V2_toy_default_rate", "Hand-checkable example (docs/MATH.md §5); every band comes from "
                  "solving our model.")


# ---------------------------------------------------------------------------
# V4, V5: two headline results, one simple picture each (from the run's sweep table)
# ---------------------------------------------------------------------------
def _sweep(tau):
    s = pd.read_csv(RUN / "tables" / "default_rate_sweep.csv")
    return s[s["tau"] == tau]


def v4_best_rate(F, tau, d0, band):
    s = _sweep(tau)
    z = s[s["phi"] == 0].sort_values("d")
    extra = (z["social_cost_usd"] - z["social_cost_usd"].min()) / 1e6
    at = dict(zip(z["d"].round(3), extra))
    fig, ax = F.new("Extra cost of each default rate (carbon damage at $50/t)",
                    "Social cost above the best choice, $ million per year. No reshuffling.")
    ax.step(z["d"], extra, where="post", color=SLOTS[1], lw=2.6, zorder=3)
    best = z["d"].iloc[int(np.argmin(extra.to_numpy()))]
    marks = [(best, None, None), (d0, f"best ({best:.2f}) and today ({d0:g}): ≈ $0", (-80, 110)),
             (band[0], "+20%", (40, 55)), (band[1], "+50%", (60, 35))]
    for x, label, off in marks:
        y = at.get(round(x, 3), np.interp(x, z["d"], extra))
        ax.plot([x], [y], "o", ms=9, color=SLOTS[1], mec=SURFACE, mew=2, zorder=4)
        if label:
            text = label if "≈" in label else f"{label}: +${y:,.0f}M"
            ax.annotate(text, (x, y), xytext=off, textcoords="offset points", ha="center", fontsize=11,
                        color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, extra.max() * 1.18)
    ax.set_xlabel("Default rate d (t CO₂/MWh)")
    ax.set_ylabel("$ million per year")
    return F.save(fig, "V4_best_rate", "2023 data, carbon price $33/t.")


def v5_stakes(F, tau, d0, band):
    s = _sweep(tau).assign(d=lambda x: x["d"].round(3))
    tons = {(r.phi, r.d): r.total_t for r in s.itertuples()}
    base = tons[(0.0, d0)]
    rows = [("Raise default rate 20% (0.514)", tons[(0.0, band[0])] - base),
            ("Raise default rate 50% (0.642)", tons[(0.0, band[1])] - base),
            ("Allow half the clean power to be reshuffled", tons[(0.5, d0)] - base),
            ("Allow all of it to be reshuffled", tons[(1.0, d0)] - base)]
    fig, ax = F.new("Change in Western emissions, compared with today’s rule",
                    "Million tons of CO₂ per year. Positive = more emissions.")
    fig.subplots_adjust(left=0.40)
    ys = np.arange(len(rows))[::-1]
    for y, (label, v) in zip(ys, rows):
        ax.barh(y, v / 1e6, height=0.55, color=SLOTS[1], zorder=3)
        ax.text(max(v / 1e6, 0) + 0.15, y, f"{v / 1e6:+.2f}" if abs(v) < 1e6 else f"{v / 1e6:+.1f}",
                va="center", ha="left", fontsize=12, color=INK)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=11.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-1.5, 10)
    ax.set_xlabel("Mt CO₂ per year")
    ax.grid(axis="y", visible=False)
    return F.save(fig, "V5_stakes", "Today’s rule: default rate 0.428, no reshuffling. 2023 data, carbon price $33/t.")


# ---------------------------------------------------------------------------
# V6: the best default rate against the value of CO2 damage
# ---------------------------------------------------------------------------
def v6_carbon_value(F, d0, band, headline=50):
    """Best d against the value of CO2 damage, read from each run's exact envelope (phi = 0)."""
    fig, ax = F.new("Best default rate vs. value of carbon damage",
                    f"No reshuffling. Shaded: EPA’s 2023 estimate (${EPA_SCC[0]}–{EPA_SCC[1]} per ton).")
    fig.subplots_adjust(right=0.85)
    ax.axvspan(*EPA_SCC, color=WASH, lw=0, zorder=0)
    ax.text(sum(EPA_SCC) / 2, 0.97, "EPA", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=10.5, color=INK)
    ax.axhspan(*band, color=SLOTS[3], alpha=0.12, lw=0, zorder=0)
    ax.text(3, band[1] - 0.01, "CARB staff’s proposal (+20–50%)", fontsize=10, color=INK2, va="top")
    ax.axhline(d0, color=INK, lw=1.2, zorder=1)
    ax.text(3, d0 + 0.01, f"today: {d0:g}", fontsize=10, color=INK, va="bottom")
    ax.axvline(headline, color=INK2, lw=1, ls=(0, (2, 2)), zorder=1)
    ax.text(headline, 0.02, f" ${headline}", transform=ax.get_xaxis_transform(), fontsize=10, color=INK2)
    for run, label, col in [(RUN, "2023", SLOTS[1]), (RUN_2022, "2022", SLOTS[6])]:
        e = pd.read_csv(run / "tables" / "scc_envelope.csv")
        own_tau = e["tau"].min()                       # each year's own carbon price ($33, $28)
        e = e[(e["tau"] == own_tau) & (e["phi"] == 0)].sort_values("scc_lo")
        xs = np.r_[e["scc_lo"].to_numpy(), e["scc_hi"].iloc[-1]]
        ys = np.r_[e["d_lo"].to_numpy(), e["d_lo"].iloc[-1]]
        ax.step(xs, ys, where="post", color=col, lw=2.8, zorder=3)
        wide = e[e["d_hi"] - e["d_lo"] > 1e-9]
        for r in wide.itertuples():
            ax.fill_between([r.scc_lo, r.scc_hi], r.d_lo, r.d_hi, color=col, alpha=0.25, lw=0, zorder=2)
        at = lambda v: e[(e["scc_lo"] <= v) & (e["scc_hi"] >= v)].iloc[0]
        assert at(EPA_SCC[0])["d_lo"] == at(EPA_SCC[1])["d_lo"], "best d should be flat across the EPA range"
        ax.text(303, ys[-1], f"{label} data: {ys[-1]:.2f}", fontsize=11, color=INK, va="center")
    ax.set_xlim(0, 300)
    ax.set_ylim(0.3, 0.75)
    ax.set_xlabel("Value of CO₂ damage ($ per ton)")
    ax.set_ylabel("Best default rate (t CO₂/MWh)")
    return F.save(fig, "V6_carbon_value", "Each year at its own carbon price ($33/t in 2023, $28/t in 2022).")


# ---------------------------------------------------------------------------
# V7: claimed vs. real cuts (a plain-language F1)
# ---------------------------------------------------------------------------
def v7_claimed_vs_real(F, tau):
    t = pd.read_csv(RUN / "tables" / "regime_compare.csv")
    if "tau" in t:
        t = t[t["tau"] == tau]
    t = t.set_index("id")
    rows = [("ca_only", "Charge only California’s plants\n(imports pay nothing)"),
            ("first_deliverer_d0p428_phi0", "Today’s rule: charge imports too\n(importers play it straight)"),
            ("first_deliverer_d0p428_phi1", "Today’s rule, but importers\nrelabel clean power on paper"),
            ("west_wide", "Charge every plant in the West\n(the ideal)")]
    fig, ax = F.new("Claimed vs. real emission cuts",
                    "Cut in emissions compared with no policy, million tons of CO₂ per year. "
                    "Below zero means emissions went up.")
    fig.subplots_adjust(left=0.36, right=0.95)
    ys = np.arange(len(rows))[::-1] * 1.0
    hgt = 0.36
    series = [("claimed_reduction_t", "What California’s records claim", SLOTS[0], hgt / 2),
              ("real_reduction_t", "What actually happened", SLOTS[1], -hgt / 2)]
    for col, name, color, dy in series:
        for y, (rid, _) in zip(ys, rows):
            v = t.loc[rid, col] / 1e6
            ax.barh(y + dy, v, height=hgt, color=color, zorder=3, label=name if rid == rows[0][0] else None)
            ax.text(v + (0.6 if v >= 0 else -0.6), y + dy, f"{v:+.1f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=11, color=INK)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=11)
    for lab in ax.get_yticklabels():
        lab.set_linespacing(1.35)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-8, 48)
    ax.set_xlabel("Million tons of CO₂ cut per year")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.70), fontsize=10.5)
    return F.save(fig, "V7_claimed_vs_real", "Today’s rule: default rate 0.428. 2023 data, carbon price $33/t.")


def main() -> None:
    cfg = load_config(ROOT / "config" / "calibrated.yaml")
    net, pol, res = main_case(cfg)
    tech_group_check(net.gens["tech"].unique())
    F = PaperFigures(OUT, cfg, net.label or "Calibrated data (2023)", "", days=net.days)
    band = tuple(cfg["policy"]["carb_band"])
    paths = [v1_network(F, net, res),
             v4_best_rate(F, pol.tau, pol.default_rate, band), v5_stakes(F, pol.tau, pol.default_rate, band),
             v6_carbon_value(F, pol.default_rate, band, int(cfg["policy"]["social_cost_of_carbon"])),
             v7_claimed_vs_real(F, pol.tau), v2_toy(F)]
    print(f"main case: total {res.total_t / 1e6:.2f} Mt/yr")
    for p in paths:
        print(p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
