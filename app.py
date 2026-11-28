"""FEEDER-24 · Grid Control Room dashboard.   streamlit run app.py"""
from __future__ import annotations

import io
import json
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.pipeline import REQUIRED, FolderFormatError, load_models, run, validate_folder
from src.planner import plan_station_day
from src.report import briefing_lines, html_report, zip_bundle
from src.simulator import replay_station_day

st.set_page_config(page_title="FEEDER-24 · Grid Control Room", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

TEAL, AMBER, RED, BLUE, VIOLET, GREY = "#2DD4BF", "#F59E0B", "#EF4444", "#60A5FA", "#A78BFA", "#64748B"
BLOCK_LABELS = {0: "00–06", 1: "06–12", 2: "12–18", 3: "18–24"}
PALETTE = ["#2DD4BF", "#60A5FA", "#A78BFA", "#F472B6", "#FBBF24", "#34D399", "#F87171", "#38BDF8", "#C084FC"]

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg, #0F2A3D 0%, #13213B 55%, #1B1640 100%);
       border: 1px solid #1F2C47; border-radius: 18px; padding: 22px 28px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.0rem; color: #E6EDF7;}
.hero p {margin: 4px 0 0 0; color: #9FB0CC; font-size: 0.98rem;}
.pill {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.75rem; margin-right: 6px;
       background: rgba(45,212,191,0.12); color: #2DD4BF; border: 1px solid rgba(45,212,191,0.35);}
.kpi {background: #111A2E; border: 1px solid #1F2C47; border-radius: 14px; padding: 14px 16px; height: 100%;}
.kpi .l {color: #8EA0BD; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;}
.kpi .v {color: #E6EDF7; font-size: 1.65rem; font-weight: 700; margin-top: 2px;}
.kpi .s {color: #6F84A6; font-size: 0.78rem;}
.kpi.good .v {color: #2DD4BF;} .kpi.warn .v {color: #F59E0B;} .kpi.bad .v {color: #EF4444;}
.brief {background: #0F1A2E; border-left: 4px solid #2DD4BF; border-radius: 10px; padding: 14px 18px; margin: 6px 0 14px 0;}
.brief p {margin: 4px 0; color: #D5DEEC;}
.fixcard {background:#111A2E;border:1px solid #1F2C47;border-radius:12px;padding:12px 14px;margin-bottom:10px;}
.fixcard b {color:#2DD4BF}
div[data-testid="stTabs"] button p {font-size: 0.95rem;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub="", tone=""):
    col.markdown(f"<div class='kpi {tone}'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


FRIENDLY = {
    "prof_mean": "same hour, 7-day avg", "baseline": "7-day baseline level", "prof_max": "same hour, 7-day max",
    "prof_med": "same hour, 7-day median", "prof_prev_h": "previous hour, 7-day avg", "prof_next_h": "next hour, 7-day avg",
    "lag1": "same hour yesterday", "lag7": "same hour last week", "heat_index": "heat index (forecast)",
    "temp": "temperature (forecast)", "temp_delta_h": "temp vs last week, same hour", "tmean_delta": "daily temp vs last week",
    "temp_3h": "3-h avg temperature", "cdd": "cooling degree", "dow": "day of week", "hour": "hour of day",
    "is_holiday": "public holiday", "ramadan": "Ramadan", "category": "feeder category", "trend_ratio": "3-day vs 7-day trend",
    "day_mean1": "yesterday's avg load", "day_mean7": "7-day avg load", "shape_ratio": "hour share of daily load",
    "pred_blk_max_util": "forecast peak / capacity", "pred_blk_mean_util": "forecast avg / capacity",
    "days_since_trip": "days since last trip", "feeder_trip_rate_blk": "feeder history (this block)",
    "feeder_trip_rate": "feeder trip history", "tr1": "trips yesterday", "tr3": "trips last 3 days", "tr7": "trips last 7 days",
    "hist_shed_h": "hours shed last week", "hist_dmean": "avg load last week", "hist_dmax": "peak load last week",
    "blk_wind_kmh_max": "max wind in block", "blk_rain_mm_sum": "rain in block", "blk_temp_c_max": "max temp in block",
    "blk_humidity_mean": "humidity in block", "weather_stress": "wind × rain × age", "heat_stress": "heat × loading",
    "complaints": "complaints snapshot", "transformer_age": "transformer age", "prev_dmax": "yesterday's peak",
    "hist_util_max": "peak / capacity last week", "day_temp_c_max": "day max temp",
}


def nice(names):
    return [FRIENDLY.get(n, n) for n in names]


def md_bold(text: str) -> str:
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def style_fig(fig, h=380, legend=True):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=70 if legend else 40, b=10), font=dict(color="#C9D5E8"),
                      title_y=0.98, title_yanchor="top",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1) if legend else None,
                      showlegend=legend)
    fig.update_xaxes(gridcolor="#1C2740")
    fig.update_yaxes(gridcolor="#1C2740")
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


@st.cache_resource(show_spinner=False)
def cached_meta():
    return load_models()[2]


@st.cache_resource(show_spinner=False, max_entries=6)
def cached_run(folder: str, margin: float, supply_scale: float, n_sims: int, _stamp: float):
    return run(folder, margin=margin, supply_scale=supply_scale, n_sims=n_sims)


def find_data_folder(root: Path) -> Path | None:
    """Pick the folder inside an extracted ZIP that has the most of the 7 required CSVs."""
    best, best_n = None, 0
    for p in [root, *root.rglob("*")]:
        if p.is_dir() and "__MACOSX" not in p.parts:
            n = sum((p / f).exists() for f in REQUIRED)
            if n > best_n:
                best, best_n = p, n
    return best


def show_format_error(folder: str, problems: list[str]):
    st.error("**This folder is not in the FEEDER-24 `data/test` format**, so the models can't run on it.")
    st.markdown(f"Checked: `{folder}`")
    st.markdown("**What's wrong:**\n" + "\n".join(f"- {p}" for p in problems[:12]))
    with st.expander("Expected layout (same as data/test)", expanded=True):
        st.dataframe(pd.DataFrame([{"file": f, "required columns": ", ".join(c), "optional": "window_id"}
                                   for f, c in REQUIRED.items()]), use_container_width=True, hide_index=True)
        st.caption("Feeders must be F01–F40 from feeders.csv. Try the bundled test folder, "
                   "`datasets/new_windows.zip` or `datasets/stress_test.zip`.")


# ----------------------------------------------------------------------------- sidebar
try:
    META = cached_meta()
except Exception as e:  # models missing
    st.error(f"Trained models not found in `models/`. Run `python -m src.train` first. ({e})")
    st.stop()

with st.sidebar:
    st.markdown("## ⚡ FEEDER-24")
    st.caption("Next-day load, trip-risk & shedding planner for LDC's 40 feeders")
    st.markdown("### 1 · Input data")
    src_mode = st.radio("Source", ["Bundled test folder", "Folder path", "Upload ZIP"], label_visibility="collapsed")
    folder = None
    if src_mode == "Bundled test folder":
        folder = str(C.TEST_DIR)
        st.caption(f"`{C.TEST_DIR.relative_to(C.ROOT)}`")
    elif src_mode == "Folder path":
        folder = st.text_input("Folder in data/test layout", value=str(C.TEST_DIR))
    else:
        up = st.file_uploader("ZIP with a data/test-style folder", type=["zip"])
        if up is not None:
            key = f"zip_{up.name}_{up.size}"
            if key not in st.session_state:
                tmp = Path(tempfile.mkdtemp(prefix="feeder24_"))
                with zipfile.ZipFile(io.BytesIO(up.getvalue())) as z:
                    z.extractall(tmp)
                st.session_state[key] = str(find_data_folder(tmp) or tmp)
            folder = st.session_state[key]
            st.caption(f"Extracted to `{folder}`")

    st.markdown("### 2 · Planning settings")
    margin = st.slider("Safety margin on forecast", 0.0, 0.30, float(META["margin"]), 0.01,
                       help="The plan keeps forecast × (1 + margin) under supply. Tuned on validation days: "
                            f"{META['margin']:.2f}. Higher = fewer breaker trips, more unserved load.")
    supply_scale = st.slider("Supply scenario (what-if)", 0.70, 1.20, 1.00, 0.01,
                             help="Scale every grid station's available MW, e.g. 0.9 = 10% less power than announced.")
    n_sims = st.select_slider("Risk simulations per station-day", options=[20, 40, 60, 100, 200], value=60)
    go_btn = st.button("▶  Run models", type="primary", use_container_width=True)
    st.markdown("---")
    st.caption(f"Models trained {META.get('trained_at', '')[:16].replace('T', ' ')} · "
               f"{META.get('model_size_mb', 0):.1f} MB · LightGBM + MILP (HiGHS)")

if go_btn:
    st.session_state["params"] = (folder, margin, supply_scale, n_sims, time.time())
params = st.session_state.get("params")

st.markdown("""<div class='hero'><span class='pill'>Technoverse 5.0</span><span class='pill'>ML · Decision Support</span>
<h1>Grid Control Room — next-day plan</h1>
<p>Hour-by-hour demand forecast, unplanned-trip risk and an optimised load-shedding schedule for every grid station,
straight from raw field exports.</p></div>""", unsafe_allow_html=True)

if not params:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 📈 Task B · Demand")
        st.write("LightGBM ensemble forecasts the MW each feeder **would** draw if left on, from 7 days of cleaned "
                 "history, the weather forecast and the calendar.")
        st.metric("Validation RMSE (Jul–Oct)", f"{META['demand_season_rmse']:.3f} MW", f"R² {META['demand_season_r2']:.3f}")
    with c2:
        st.markdown("#### 🌩️ Task A · Trip risk")
        st.write("Gradient-boosted classifier scores each feeder × 6-hour block using weather stress, recent trips, "
                 "forecast loading vs capacity and asset age.")
        st.metric("Validation ROC-AUC", f"{META['trip_oof_auc']:.3f}", f"F1 {META['trip_oof_f1']:.3f} @ {META['threshold']:.3f}")
    with c3:
        st.markdown("#### 🔌 Task C · Shedding")
        st.write("A mixed-integer program picks who to switch off each hour: minimum priority-weighted unserved "
                 "load, no breaker overloads, pick-up surges and rotation rules built in.")
        mt = pd.read_csv(C.REPORTS / "margin_tuning.csv") if (C.REPORTS / "margin_tuning.csv").exists() else None
        if mt is not None:
            best = mt.loc[mt["cost"].idxmin()]
            st.metric("Validation cost vs no plan", f"{best['cost']:,.0f}", f"-{100 * (1 - best['cost'] / best['no_shed_cost']):.0f}% vs {best['no_shed_cost']:,.0f}", delta_color="inverse")
    st.info("👈 Choose the input folder and press **Run models**.")
    st.stop()

folder, margin_p, scale_p, sims_p, stamp = params
if not folder or not Path(folder).exists():
    st.error(f"Folder not found: {folder}")
    st.stop()
problems = validate_folder(Path(folder))
if problems:
    show_format_error(folder, problems)
    st.stop()

with st.status("Running the full pipeline on the folder…", expanded=False) as status:
    try:
        res = cached_run(folder, margin_p, scale_p, sims_p, stamp)
        status.update(label=f"Pipeline finished in {res.timings['total_s']} s", state="complete")
    except FolderFormatError as e:
        status.update(label="Folder format not recognised", state="error")
        show_format_error(e.folder, e.problems)
        st.stop()
    except Exception as e:
        status.update(label="Pipeline failed", state="error")
        st.error(f"The pipeline stopped: {e.__class__.__name__}: {e}")
        with st.expander("Technical details"):
            st.exception(e)
        st.stop()

D, TR, SH, CO = res.demand, res.trips, res.station_hourly, res.costs
groups = sorted(D["group"].unique())
gdate = D.groupby("group")["date"].first()
stations = sorted(D["grid_station"].unique())

# ----------------------------------------------------------------------------- KPIs
k = st.columns(6)
saved = CO["no_shed_expected"].sum() - CO["expected_cost"].sum()
kpi(k[0], "Target days", f"{len(groups)}", f"{len(stations)} stations · {D['feeder_id'].nunique()} feeders")
kpi(k[1], "Forecast energy", f"{D['demand_mw'].sum():,.0f} MWh", f"peak feeder-hour {D['demand_mw'].max():.1f} MW")
kpi(k[2], "Expected cost", f"{CO['expected_cost'].sum():,.0f}",
    f"vs {CO['no_shed_expected'].sum():,.0f} with no plan", "good")
kpi(k[3], "Cost avoided", f"{100 * saved / max(CO['no_shed_expected'].sum(), 1e-9):.0f}%", f"{saved:,.0f} cost units", "good")
hi = int(TR["trip_flag"].sum())
kpi(k[4], "Trip alerts", f"{hi}", f"of {len(TR)} feeder-blocks flagged", "warn" if hi else "")
ov = SH["overload_prob"].mean() * 100
kpi(k[5], "Breaker-trip risk", f"{ov:.1f}%", f"avg per station-hour · run {res.timings['total_s']}s", "bad" if ov > 5 else "")
st.write("")

tabs = st.tabs(["⚡ Station view", "🗺️ Overview", "🔍 Feeder drill-down", "🧪 What-if lab",
                "🧹 Data quality", "📊 Model performance", "⬇️ Downloads"])

# ----------------------------------------------------------------------------- Station view
with tabs[0]:
    c1, c2 = st.columns([1, 1])
    g = c1.selectbox("Target day", groups, format_func=lambda x: f"{pd.to_datetime(gdate[x]):%a %d %b %Y}  · window {x}")
    stn = c2.radio("Grid station", stations, horizontal=True)
    d = D[(D["group"] == g) & (D["grid_station"] == stn)].copy()
    sh = SH[(SH["group"] == g) & (SH["grid_station"] == stn)].sort_values("hour")
    tr = TR[(TR["group"] == g) & (TR["grid_station"] == stn)]
    st.markdown("<div class='brief'>" + "".join(f"<p>{md_bold(l)}</p>" for l in briefing_lines(res, g, stn)) + "</div>",
                unsafe_allow_html=True)

    # supply vs demand
    fig = go.Figure()
    on = d[d["shed"] == 0].pivot_table(index="hour", columns="feeder_id", values="demand_mw", aggfunc="sum").reindex(range(24)).fillna(0)
    for i, fid in enumerate(on.columns):
        fig.add_trace(go.Bar(x=on.index, y=on[fid], name=fid, marker_color=PALETTE[i % len(PALETTE)], opacity=0.85))
    off = d[d["shed"] == 1].groupby("hour")["demand_mw"].sum().reindex(range(24)).fillna(0)
    fig.add_trace(go.Bar(x=off.index, y=off.values, name="Shed (off)", marker_color="rgba(239,68,68,0.25)",
                         marker_line=dict(color=RED, width=1), marker_pattern_shape="/"))
    fig.add_trace(go.Scatter(x=sh["hour"], y=sh["available_mw"], name="Available supply", mode="lines+markers",
                             line=dict(color="#FDE68A", width=3, shape="hv")))
    fig.add_trace(go.Scatter(x=sh["hour"], y=sh["planned_draw_mw"], name="Planned draw (incl. pick-up)", mode="lines",
                             line=dict(color="white", width=1.5, dash="dot")))
    fig.update_layout(barmode="stack", title="Forecast demand by feeder vs available supply", xaxis_title="Hour (PKT)",
                      yaxis_title="MW", xaxis=dict(dtick=1))
    show(style_fig(fig, 430))

    c1, c2 = st.columns([3, 2])
    with c1:
        sp = d.pivot(index="feeder_id", columns="hour", values="shed").reindex(columns=range(24))
        dp = d.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(columns=range(24))
        crit = d.groupby("feeder_id")["critical"].first()
        wts = d.groupby("feeder_id")["priority_weight"].first()
        labels = [f"{f} {'★' if crit[f] else ''} w{wts[f]:g}" for f in sp.index]
        z = sp.values.astype(float)
        z = np.where(crit.reindex(sp.index).values[:, None] == 1, 0.5, z)
        fig = go.Figure(go.Heatmap(z=z, x=list(range(24)), y=labels, zmin=0, zmax=1, showscale=False,
                                   colorscale=[[0, "#13304A"], [0.5, "#3B3F8F"], [1, RED]], xgap=2, ygap=2,
                                   text=np.round(dp.values, 1), texttemplate="%{text}",
                                   hovertemplate="%{y}<br>hour %{x}:00<br>forecast %{text} MW<extra></extra>"))
        fig.update_layout(title="Shedding schedule (red = switched off, ★ critical never shed)", xaxis=dict(dtick=1))
        show(style_fig(fig, 340, legend=False))
    with c2:
        tp = tr.pivot(index="feeder_id", columns="block", values="trip_prob").reindex(columns=range(4))
        fig = go.Figure(go.Heatmap(z=tp.values, x=[BLOCK_LABELS[b] for b in range(4)], y=tp.index,
                                   colorscale=[[0, "#0E2A33"], [0.35, "#0F766E"], [0.65, AMBER], [1, RED]],
                                   zmin=0, zmax=max(0.4, float(np.nanmax(tp.values))), xgap=2, ygap=2,
                                   text=(tp.values * 100).round(0), texttemplate="%{text:.0f}%",
                                   colorbar=dict(title="P(trip)", tickformat=".0%")))
        fig.update_layout(title=f"Trip risk by block (alert ≥ {res.meta['threshold']:.0%})")
        show(style_fig(fig, 340, legend=False))

    c1, c2 = st.columns([2, 3])
    with c1:
        fig = go.Figure(go.Bar(x=sh["hour"], y=sh["overload_prob"], marker_color=[RED if p > 0.1 else AMBER if p > 0.02 else TEAL for p in sh["overload_prob"]]))
        fig.update_layout(title="Breaker-trip probability per hour (Monte-Carlo)", yaxis_tickformat=".0%",
                          xaxis=dict(dtick=2), yaxis_range=[0, max(0.1, sh["overload_prob"].max() * 1.2)])
        show(style_fig(fig, 300, legend=False))
    with c2:
        tbl = d.groupby("feeder_id").agg(category=("category", "first"), critical=("critical", "first"),
                                         weight=("priority_weight", "first"), peak_mw=("demand_mw", "max"),
                                         energy_mwh=("demand_mw", "sum"), shed_hours=("shed", "sum"))
        tbl["max_trip_risk"] = tr.groupby("feeder_id")["trip_prob"].max()
        tbl["trip_alerts"] = tr.groupby("feeder_id")["trip_flag"].sum()
        st.dataframe(tbl.style.format({"peak_mw": "{:.2f}", "energy_mwh": "{:.1f}", "max_trip_risk": "{:.0%}", "weight": "{:g}"})
                     .background_gradient(subset=["max_trip_risk"], cmap="YlOrRd")
                     .background_gradient(subset=["shed_hours"], cmap="Reds"),
                     use_container_width=True, height=300)

# ----------------------------------------------------------------------------- Overview
with tabs[1]:
    co = CO.copy()
    co["date"] = pd.to_datetime(co["date"]).dt.strftime("%d %b")
    c1, c2 = st.columns([3, 2])
    with c1:
        piv = SH.assign(gap=(SH["forecast_mw"] - SH["available_mw"]).clip(lower=0)).groupby(["group", "grid_station"])["gap"].sum().unstack()
        piv.index = [f"{pd.to_datetime(gdate[i]):%d %b} (w{i})" for i in piv.index]
        fig = px.imshow(piv, color_continuous_scale=["#0B1F33", "#0F766E", AMBER, RED], aspect="auto", text_auto=".0f",
                        labels=dict(color="MWh short"))
        fig.update_layout(title="Energy shortfall (forecast − supply, MWh) by day and station")
        show(style_fig(fig, 520, legend=False))
    with c2:
        agg = CO.groupby("grid_station")[["expected_cost", "no_shed_expected"]].sum().reset_index()
        fig = go.Figure([go.Bar(x=agg["grid_station"], y=agg["no_shed_expected"], name="No plan", marker_color=GREY),
                         go.Bar(x=agg["grid_station"], y=agg["expected_cost"], name="Our plan", marker_color=TEAL)])
        fig.update_layout(title="Expected cost: our plan vs doing nothing", barmode="group")
        show(style_fig(fig, 300))
        fig = px.histogram(TR, x="trip_prob", nbins=40, color_discrete_sequence=[VIOLET])
        fig.add_vline(x=res.meta["threshold"], line_dash="dash", line_color=AMBER, annotation_text="alert cut-off")
        fig.update_layout(title="Distribution of trip probabilities", xaxis_tickformat=".0%")
        show(style_fig(fig, 220, legend=False))
    st.markdown("#### Station-day plan summary")
    show_cols = ["group", "date", "grid_station", "expected_cost", "cost_p90", "no_shed_expected", "shed_feeder_hours", "unserved_mwh", "overload_hours_planned"]
    st.dataframe(co[show_cols].rename(columns={"group": "window"}).style.format(
        {"expected_cost": "{:.1f}", "cost_p90": "{:.1f}", "no_shed_expected": "{:.1f}", "unserved_mwh": "{:.1f}"})
        .background_gradient(subset=["expected_cost"], cmap="Oranges"), use_container_width=True, height=360)

# ----------------------------------------------------------------------------- Feeder drill-down
with tabs[2]:
    c1, c2 = st.columns([1, 3])
    g2 = c1.selectbox("Target day ", groups, format_func=lambda x: f"{pd.to_datetime(gdate[x]):%d %b %Y} · w{x}", key="g2")
    fid = c1.selectbox("Feeder", sorted(D["feeder_id"].unique()))
    finfo = res.feeders.set_index("feeder_id").loc[fid]
    c1.markdown(f"""
| | |
|---|---|
| Station | **{finfo.grid_station}** |
| Category | {finfo.category} |
| Critical | {'yes ★' if finfo.critical else 'no'} |
| Capacity | {finfo.capacity_mw} MW |
| Priority weight | {finfo.priority_weight:g} |
| Transformer age | {finfo.transformer_age_years} y |
| Loss band | {finfo.loss_band} |
""")
    hist = res.hourly_hist[(res.hourly_hist["group"] == g2) & (res.hourly_hist["feeder_id"] == fid)]
    fut = D[(D["group"] == g2) & (D["feeder_id"] == fid)].copy()
    fut["t"] = pd.to_datetime(fut["date"]) + pd.to_timedelta(fut["hour"], unit="h")
    sig = np.sqrt(res.meta["sigma_station"] ** 2 + res.meta["sigma_feeder"] ** 2)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["load"], name="Meter reading (raw, cleaned units)", line=dict(color=GREY, width=1)))
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["demand"], name="Clean demand (training signal)", mode="lines", line=dict(color=BLUE, width=2)))
        for col, colr, nm in [("off_shed", "rgba(239,68,68,0.18)", "shed"), ("off_trip", "rgba(245,158,11,0.25)", "trip")]:
            hh = hist[hist[col] > 0]
            if len(hh):
                fig.add_trace(go.Bar(x=hh["t"], y=[finfo.capacity_mw * 0.9] * len(hh), name=f"{nm} hour",
                                     marker_color=colr, width=3600 * 1000, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=list(fut["t"]) + list(fut["t"][::-1]),
                                 y=list(fut["demand_mw"] * (1 + 1.28 * sig)) + list((fut["demand_mw"] * (1 - 1.28 * sig))[::-1]),
                                 fill="toself", fillcolor="rgba(45,212,191,0.18)", line=dict(width=0), name="80% band"))
        fig.add_trace(go.Scatter(x=fut["t"], y=fut["demand_mw"], name="Forecast (target day)", line=dict(color=TEAL, width=3)))
        sf = fut[fut["shed"] == 1]
        if len(sf):
            fig.add_trace(go.Scatter(x=sf["t"], y=sf["demand_mw"], mode="markers", name="Planned shed",
                                     marker=dict(color=RED, size=10, symbol="x")))
        fig.add_hline(y=finfo.capacity_mw, line_dash="dash", line_color=RED, annotation_text="rated capacity")
        fig.update_layout(title=f"{fid}: 7-day history → next-day forecast", yaxis_title="MW", barmode="overlay")
        show(style_fig(fig, 420))

    st.markdown("#### Why does the model say this? (SHAP feature contributions)")
    from src.pipeline import load_models as _lm
    dm, tm, _ = _lm()
    e1, e2 = st.columns(2)
    with e1:
        pk = fut.loc[fut["demand_mw"].idxmax()]
        xrow = res.Xb.loc[[pk.name]]
        contrib = dm.contributions(xrow).iloc[0].drop("_bias").sort_values(key=np.abs, ascending=False).head(10)[::-1]
        fig = go.Figure(go.Bar(x=contrib.values, y=nice(contrib.index), orientation="h",
                               marker_color=[TEAL if v > 0 else RED for v in contrib.values]))
        fig.update_layout(title=f"Peak-hour forecast {pk['demand_mw']:.2f} MW at {int(pk['hour']):02d}:00 — top drivers (MW)")
        show(style_fig(fig, 360, legend=False))
    with e2:
        ftr = TR[(TR["group"] == g2) & (TR["feeder_id"] == fid)]
        rk = ftr.loc[ftr["trip_prob"].idxmax()]
        xa = res.Xa.loc[[rk.name]]
        contrib = tm.contributions(xa).iloc[0].drop("_bias").sort_values(key=np.abs, ascending=False).head(10)[::-1]
        fig = go.Figure(go.Bar(x=contrib.values, y=nice(contrib.index), orientation="h",
                               marker_color=[RED if v > 0 else TEAL for v in contrib.values]))
        fig.update_layout(title=f"Riskiest block {BLOCK_LABELS[int(rk['block'])]}: P(trip) {rk['trip_prob']:.0%} — drivers (log-odds)")
        show(style_fig(fig, 360, legend=False))

# ----------------------------------------------------------------------------- What-if lab
with tabs[3]:
    st.markdown("Re-optimise one station-day live and see how the **safety margin** trades unserved load against breaker trips. "
                "Each point is a fresh MILP solve, scored on simulated real-world demand (forecast ± model error).")
    c1, c2, c3 = st.columns(3)
    g3 = c1.selectbox("Target day  ", groups, format_func=lambda x: f"{pd.to_datetime(gdate[x]):%d %b %Y} · w{x}", key="g3")
    s3 = c2.selectbox("Station", stations, key="s3")
    extra_cut = c3.slider("Extra supply cut at evening peak (18–23h)", 0.0, 0.3, 0.0, 0.01)
    if st.button("Run margin sweep", type="primary"):
        d3 = D[(D["group"] == g3) & (D["grid_station"] == s3)]
        fids = sorted(d3["feeder_id"].unique())
        P = d3.pivot(index="feeder_id", columns="hour", values="demand_mw").reindex(index=fids, columns=range(24)).values
        S = res.supply[(res.supply["group"] == g3) & (res.supply["grid_station"] == s3)].sort_values("hour")["available_mw"].values.copy()
        S[18:24] *= (1 - extra_cut)
        f = res.feeders.set_index("feeder_id").loc[fids]
        w, cr = f["priority_weight"].values, f["critical"].values
        rng = np.random.default_rng(0)
        sims = [np.clip(P * (1 + res.meta["sigma_station"] * rng.standard_normal() + res.meta["sigma_feeder"] * rng.standard_normal(P.shape)), 0, None) for _ in range(80)]
        rows = []
        prog = st.progress(0.0)
        margins = [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]
        for i, mg in enumerate(margins):
            X = plan_station_day(P, S, w, cr, mg)
            out = [replay_station_day(T, X, S, w, cr) for T in sims]
            rows.append({"margin": mg, "expected_cost": np.mean([o["total"] for o in out]),
                         "p90_cost": np.quantile([o["total"] for o in out], 0.9),
                         "breaker_trips": np.mean([o["overload_hours"] for o in out]),
                         "shed_hours": int(X.sum())})
            prog.progress((i + 1) / len(margins))
        none = np.mean([replay_station_day(T, np.zeros_like(P), S, w, cr)["total"] for T in sims])
        sw = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sw["margin"], y=sw["expected_cost"], name="Expected cost", mode="lines+markers", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=sw["margin"], y=sw["p90_cost"], name="P90 cost", mode="lines", line=dict(color=VIOLET, dash="dot")))
        fig.add_trace(go.Bar(x=sw["margin"], y=sw["breaker_trips"], name="Breaker trips / day", yaxis="y2", marker_color="rgba(239,68,68,0.45)", width=0.012))
        fig.add_hline(y=none, line_dash="dash", line_color=GREY, annotation_text=f"no plan: {none:.0f}")
        fig.update_layout(title=f"{s3} — margin sweep", xaxis_title="Safety margin", yaxis_title="Cost",
                          yaxis2=dict(overlaying="y", side="right", title="Breaker trips", showgrid=False))
        show(style_fig(fig, 420))
        best = sw.loc[sw["expected_cost"].idxmin()]
        st.success(f"Best margin for this station-day: **{best['margin']:.2f}** → expected cost {best['expected_cost']:.1f} "
                   f"({100 * (1 - best['expected_cost'] / none):.0f}% below doing nothing).")
        st.dataframe(sw.style.format({"expected_cost": "{:.1f}", "p90_cost": "{:.1f}", "breaker_trips": "{:.2f}"}), use_container_width=True)

# ----------------------------------------------------------------------------- Data quality
with tabs[4]:
    q = res.quality
    st.markdown("Every input folder is checked and repaired automatically before the models see it. "
                "These are the issues found in **this** folder:")
    cols = st.columns(4)
    items = [
        ("Duplicate meter rows dropped", q.get("meter_duplicates_dropped", 0), "Meter re-sends the same hour twice."),
        ("kW readings rescaled to MW", q.get("meter_kw_readings_rescaled", 0), f"Meters reconfigured to kW: {', '.join(q.get('meter_kw_feeders', [])) or 'none'}"),
        ("Missing meter hours", q.get("meter_missing_hours", 0), "Link drops — left empty, never filled with fake data."),
        ("Shedding entries past midnight fixed", q.get("shedding_midnight_wraps_fixed", 0), "end_time < start_time → ends next day."),
        ("Shed feeder-hours", q.get("hours_shed", 0), "Meter shows 0 — not real demand, removed from training targets."),
        ("Tripped feeder-hours", q.get("hours_tripped", 0), "Unplanned outages — removed from demand targets."),
        ("Pick-up hours excluded", q.get("hours_pickup_excluded", 0), "First hour back after shedding is inflated by 1+0.12k."),
        ("Partially shed hours", q.get("hours_partial_shed", 0), "Shedding started/stopped mid-hour → under-reads demand."),
        ("Unexplained zero readings", q.get("hours_zero_unexplained", 0), "Zero load with no log entry — treated as outage."),
        ("Trips with no cause", q.get("trips_missing_cause", 0), "Kept, cause set to 'unknown'."),
        ("Clean demand hours", f"{q.get('hours_clean', 0):,} / {q.get('hours_total', 0):,}", "Hours where meter = true demand."),
        ("Timestamps", "UTC → PKT", "Meter clock is UTC; everything else is Pakistan time (+5 h)."),
    ]
    for i, (t, v, s) in enumerate(items):
        cols[i % 4].markdown(f"<div class='fixcard'><div style='color:#8EA0BD;font-size:.78rem'>{t}</div>"
                             f"<div style='font-size:1.4rem;font-weight:700'>{v}</div><div style='color:#6F84A6;font-size:.78rem'>{s}</div></div>",
                             unsafe_allow_html=True)
    st.markdown("#### Issues found in the training data (fixed before training)")
    tq = res.meta.get("data_quality", {})
    st.markdown(f"""
- **{tq.get('meter_kw_readings_rescaled', 0):,} readings in kW** on {', '.join(tq.get('meter_kw_feeders', []))} (meters reconfigured for months, values up to 11,000).
- **{tq.get('meter_duplicates_dropped', 0):,} duplicate rows**, **{tq.get('meter_missing_hours', 0):,} missing hours**, **{tq.get('shedding_midnight_wraps_fixed', 0):,} shedding entries crossing midnight**.
- **Leakage trap:** `complaints_24h` in training comes from the archive and includes complaints logged *after* a trip (ROC-AUC {res.meta.get('complaints_leak_auc', 0):.2f} on its own!). Test rows are a 00:00 snapshot, so the model is trained on the previous evening's count instead.
- **Feeder rearrangement:** F12 lost ~40% of its load in Feb 2026 when the new F40 (same station GS2) was commissioned. Features are relative to each feeder's own last 7 days, so the model adapts instantly.
- **Pick-up effect verified in history:** first hour after 1 h of shedding ≈ +16%, after 2 h ≈ +29% — those hours are excluded from demand targets.
""")

# ----------------------------------------------------------------------------- Model performance
with tabs[5]:
    m = res.meta
    k = st.columns(5)
    kpi(k[0], "Demand RMSE (Jul–Oct CV)", f"{m['demand_season_rmse']:.3f} MW", f"R² {m['demand_season_r2']:.3f}", "good")
    kpi(k[1], "Demand RMSE (all CV)", f"{m['demand_oof_rmse']:.3f} MW", f"baseline {m['demand_baseline_rmse']:.3f} · last-week {m['demand_lag7_rmse']:.3f}")
    kpi(k[2], "Trip ROC-AUC (CV)", f"{m['trip_oof_auc']:.3f}", f"Jul–Oct {m['trip_season_auc']:.3f}", "good")
    kpi(k[3], "Trip F1 @ cut-off", f"{m['trip_oof_f1']:.3f}", f"cut-off {m['threshold']:.3f} · base rate {m['trip_base_rate']:.1%}")
    kpi(k[4], "Model size", f"{m['model_size_mb']:.1f} MB", f"train {m['train_time_s']:.0f}s · inference {res.timings['total_s']}s")
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        imp = pd.read_csv(C.REPORTS / "demand_importance.csv", index_col=0).iloc[:, 0].head(15)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=nice(imp.index), orientation="h", marker_color=TEAL))
        fig.update_layout(title="Demand model — top features (gain share)")
        show(style_fig(fig, 430, legend=False))
    with c2:
        imp = pd.read_csv(C.REPORTS / "trip_importance.csv", index_col=0).iloc[:, 0].head(15)[::-1]
        fig = go.Figure(go.Bar(x=imp.values, y=nice(imp.index), orientation="h", marker_color=VIOLET))
        fig.update_layout(title="Trip model — top features (gain share)")
        show(style_fig(fig, 430, legend=False))
    c1, c2, c3 = st.columns(3)
    with c1:
        th = pd.read_csv(C.REPORTS / "trip_threshold_curve.csv")
        fig = go.Figure(go.Scatter(x=th["threshold"], y=th["f1"], line=dict(color=VIOLET, width=3)))
        fig.add_vline(x=m["threshold"], line_dash="dash", line_color=AMBER, annotation_text="chosen")
        fig.update_layout(title="F1 vs cut-off (out-of-fold, fixed before test)", xaxis_title="cut-off")
        show(style_fig(fig, 320, legend=False))
    with c2:
        mt = pd.read_csv(C.REPORTS / "margin_tuning.csv")
        fig = go.Figure([go.Scatter(x=mt["margin"], y=mt["cost"], name="plan cost", line=dict(color=TEAL, width=3)),
                         go.Scatter(x=mt["margin"], y=mt["no_shed_cost"], name="no plan", line=dict(color=GREY, dash="dash"))])
        fig.add_vline(x=m["margin"], line_dash="dash", line_color=AMBER)
        fig.update_layout(title="Shedding cost vs safety margin (validation replay)", xaxis_title="margin")
        show(style_fig(fig, 320))
    with c3:
        he = pd.read_csv(C.REPORTS / "demand_error_by_hour.csv")
        fig = go.Figure(go.Bar(x=he["hour"], y=he["rmse"], marker_color=BLUE))
        fig.update_layout(title="Demand RMSE by hour of day (CV)", xaxis=dict(dtick=2))
        show(style_fig(fig, 320, legend=False))
    with st.expander("Validation approach"):
        st.markdown("""
* **Time-based cross-validation**: training history split into 4 contiguous folds with an 8-day purge gap, so no
  information leaks between neighbouring days. Each validation day only sees its own previous 7 days — exactly like a test window.
* **Season check**: Jul–Oct 2025 metrics reported separately because the test windows are Jul–Oct 2026.
* **Trip cut-off** picked on out-of-fold predictions (middle of the F1 plateau), never on the scoreboard.
* **Safety margin** chosen by replaying MILP plans on validation days against the real demand with the exact cost rules.
""")

# ----------------------------------------------------------------------------- Downloads
with tabs[6]:
    st.markdown("All three files come straight out of the models — no manual editing.")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("⬇️ submission_a.csv", res.sub_a.to_csv(index=False), "submission_a.csv", "text/csv", use_container_width=True)
    c2.download_button("⬇️ submission_b.csv", res.sub_b.to_csv(index=False), "submission_b.csv", "text/csv", use_container_width=True)
    c3.download_button("⬇️ submission_c.csv", res.sub_c.to_csv(index=False), "submission_c.csv", "text/csv", use_container_width=True)
    c4.download_button("📦 All + report (.zip)", zip_bundle(res), "feeder24_outputs.zip", "application/zip", use_container_width=True, type="primary")
    st.download_button("🖨️ Printable control-room report (.html)", html_report(res), "daily_plan_report.html", "text/html")
    c1, c2, c3 = st.columns(3)
    c1.caption(f"submission_a: {len(res.sub_a):,} rows"); c1.dataframe(res.sub_a.head(8), use_container_width=True)
    c2.caption(f"submission_b: {len(res.sub_b):,} rows"); c2.dataframe(res.sub_b.head(8), use_container_width=True)
    c3.caption(f"submission_c: {len(res.sub_c):,} rows · {int(res.sub_c['shed'].sum())} shed hours"); c3.dataframe(res.sub_c.head(8), use_container_width=True)
    st.json(res.timings, expanded=False)
