"""Demo: streamlit run app.py

Pick the data (stylized v1 or calibrated 2023), move the sliders, and the dispatch LP
re-solves (cached per data set and slider combination)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from leakage.config import load_config, network_from_config, options_from_config  # noqa: E402
from leakage.data import SCALERS  # noqa: E402
from leakage.experiments import dispatch_table  # noqa: E402
from leakage.model import solve  # noqa: E402
from leakage.plots import INK, INK2, MUTED, SLOTS, TECH_GROUPS, regime_color  # noqa: E402
from leakage.policies import Policy  # noqa: E402

st.set_page_config(page_title="Carbon leakage LP", layout="wide")


CONFIGS = {"Stylized (v1)": "config/base.yaml", "Calibrated 2023 (v2)": "config/calibrated.yaml"}


@st.cache_resource
def base_setup(config_path: str = "config/base.yaml"):
    cfg = load_config(config_path)
    return cfg, network_from_config(cfg), options_from_config(cfg)


@st.cache_data(max_entries=256, show_spinner="Solving the LP…")
def run_case(config_path: str, regime: str, tau: float, d: float, phi: float, line_scale: float,
             gas_scale: float):
    """Solve one policy on the scaled network; return plain tables (cacheable)."""
    cfg, net, opts = base_setup(config_path)
    net = SCALERS["gas_price"](SCALERS["line_capacity"](net, line_scale), gas_scale)
    pol = Policy(regime, 0.0 if regime == "none" else tau, d, phi)
    r = solve(net, pol, opts)
    summary = {"label": pol.label, "id": pol.row_id, "regime": regime,
               "total_kt": r.total_t / 1e3, "ca_kt": r.ca_t / 1e3, "out_kt": r.out_t / 1e3,
               "books_kt": r.books_t / 1e3, "imports_gwh": r.imports_mwh / 1e3,
               "gen_cost_musd": r.gen_cost / 1e6}
    prices = r.prices.T.reset_index(names="period")
    return summary, prices, dispatch_table(net, r)


with st.sidebar:
    data_name = st.radio("Data", list(CONFIGS), index=0)
config_path = CONFIGS[data_name]
cfg, net, opts = base_setup(config_path)
annual = net.days > 1.5
S, EM, EN = (1e3, "Mt/yr", "TWh/yr") if annual else (1, "kt/day", "GWh/day")
st.title("Carbon leakage and California's default import rate")
st.caption(f"**{net.label}.** Dispatch LP of a {len(net.regions)}-region Western grid (see docs/MATH.md). "
           "φ is reduced-form: the share of out-of-state output importers can credibly claim.")

with st.sidebar:
    st.header("Policy")
    regime = st.radio("Regime shown in detail", ["first_deliverer", "ca_only", "west_wide", "none"],
                      format_func=lambda r: {"first_deliverer": "First deliverer", "ca_only": "CA plants only",
                                             "west_wide": "West-wide price", "none": "No policy"}[r])
    tau = st.slider("Carbon price τ ($/t)", 0, 150, int(cfg["policy"]["headline_price"]), 5)
    d = st.slider("Default rate d (t/MWh)", 0.0, 1.2, float(cfg["policy"]["default_rate"]), 0.002)
    phi = st.slider("Reshuffle share φ", 0.0, 1.0, float(cfg["policy"]["reshuffle_share"]), 0.05)
    st.header("Scenario")
    line_scale = st.slider("Line capacity ×", 0.5, 1.5, 1.0, 0.05)
    gas_scale = st.slider("Gas price ×", 0.5, 1.5, 1.0, 0.05)

args = (config_path, float(tau), float(d), float(phi), float(line_scale), float(gas_scale))
rows = {reg: run_case(args[0], reg, *args[1:]) for reg in ("none", "ca_only", "first_deliverer", "west_wide")}
sel, prices, disp = rows[regime]
base = rows["none"][0]

c = st.columns(5)
c[0].metric(f"Real total ({EM})", f"{sel['total_kt'] / S:.1f}",
            f"{(sel['total_kt'] - base['total_kt']) / S:+.1f} vs no policy", delta_color="inverse")
c[1].metric(f"California's books A ({EM})", f"{sel['books_kt'] / S:.1f}")
c[2].metric(f"CA in-state ({EM})", f"{sel['ca_kt'] / S:.1f}")
c[3].metric(f"Out-of-state ({EM})", f"{sel['out_kt'] / S:.1f}")
c[4].metric(f"Imports ({EN})", f"{sel['imports_gwh'] / S:.0f}")

summ = pd.DataFrame([r[0] for r in rows.values()])
for col in ("total_kt", "ca_kt", "out_kt", "books_kt", "imports_gwh"):
    summ[col] = summ[col] / S
left, right = st.columns(2)
with left:
    st.subheader("Real emissions by region vs. California's books")
    fig = go.Figure()
    fig.add_bar(x=summ["label"], y=summ["ca_kt"], name="Real: California plants", marker_color=SLOTS[0])
    fig.add_bar(x=summ["label"], y=summ["out_kt"], name="Real: out of state", marker_color=MUTED)
    fig.add_scatter(x=summ["label"], y=summ["books_kt"], mode="markers", name="Books A",
                    marker=dict(symbol="diamond", size=13, color=INK, line=dict(color="white", width=2)))
    fig.update_layout(barmode="stack", height=400, yaxis_title=f"CO₂, {EM}", legend_orientation="h",
                      margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader(f"Prices by hour: {sel['label']}")
    fig = go.Figure()
    for region, col in zip(net.regions, [SLOTS[0], INK2, MUTED, *SLOTS[3:]]):
        fig.add_scatter(x=prices["period"], y=prices[region], name=region, line=dict(color=col, width=2))
    fig.update_layout(height=400, xaxis_title="Period (24 h per representative day)" if annual else "Hour",
                      yaxis_title="$/MWh", legend_orientation="h",
                      margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.subheader(f"Dispatch stack: {sel['label']}" + ("" if regime == "none" else f" at ${tau}/t"))
if "day_block" in disp and disp["day_block"].nunique() > 1:
    season = st.selectbox("Representative day", list(dict.fromkeys(disp["day_block"])))
    disp = disp[disp["day_block"] == season]
names = [g for g, _ in TECH_GROUPS] + ["Imports"]
fig = make_subplots(rows=1, cols=len(net.regions), shared_yaxes=True, subplot_titles=net.regions)
for k, region in enumerate(net.regions, start=1):
    dd = disp[disp["region"] == region]
    hours = sorted(dd["hour"].unique())
    for gname, color in zip(names, SLOTS):
        if gname == "Imports":
            y = dd.groupby("hour")["net_import_mw"].first().clip(lower=0).reindex(hours)
        else:
            techs = dict(TECH_GROUPS)[gname]
            y = dd[dd["tech"].isin(techs)].groupby("hour")["mw"].sum().reindex(hours, fill_value=0)
        fig.add_scatter(x=hours, y=y / 1e3, stackgroup=region, name=gname, legendgroup=gname,
                        showlegend=k == 1, line=dict(width=0.5, color=color), fillcolor=color, row=1, col=k)
    dem = dd.groupby("hour")["demand_mw"].first().reindex(hours) / 1e3
    fig.add_scatter(x=hours, y=dem, name="Demand", legendgroup="Demand", showlegend=k == 1,
                    line=dict(color=INK, width=2), row=1, col=k)
fig.update_layout(height=420, yaxis_title="GW", margin=dict(t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

st.dataframe(summ.set_index("label")[["total_kt", "ca_kt", "out_kt", "books_kt", "imports_gwh",
                                      "gen_cost_musd"]].round(2)
             .rename(columns={"total_kt": f"total {EM}", "ca_kt": f"CA {EM}", "out_kt": f"out of state {EM}",
                              "books_kt": f"books {EM}", "imports_gwh": f"imports {EN}",
                              "gen_cost_musd": "generation cost $M"}), use_container_width=True)
st.caption(f"{net.label}. Same color per regime as the paper figures: CA plants only = blue "
           f"({regime_color('ca_only')}), first deliverer = orange, West-wide = aqua.")
