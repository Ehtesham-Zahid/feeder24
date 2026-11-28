"""FEEDER-24 control room dashboard.   streamlit run app.py"""
from __future__ import annotations

import io
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.pipeline import REQUIRED, FolderFormatError, load_models, run, validate_folder
from src.report import html_report, zip_bundle

st.set_page_config(page_title="FEEDER-24", layout="wide")

BLUE, GREY, RED, AMBER, INK = "#1F4FD8", "#9AA3AF", "#D64545", "#E0A100", "#1F2328"
BLOCKS = ["00–06", "06–12", "12–18", "18–24"]

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {font-size: 1.7rem; font-weight: 650; margin-bottom: 0;}
h3 {font-size: 1.1rem; font-weight: 600;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
[data-testid="stMetric"] {border: 1px solid #E4E7EB; border-radius: 8px; padding: 10px 14px;}
.card {border: 1px solid #E4E7EB; border-radius: 8px; padding: 10px 14px;}
.card .l {color: #5F6B7A; font-size: .82rem;}
.card .v {font-size: 1.6rem; font-weight: 600; color: #1F2328;}
.card .n {color: #5F6B7A; font-size: .78rem;}
.summary {border-left: 3px solid #1F4FD8; padding: 4px 14px; margin: 8px 0 16px 0; color: #333;}
</style>
""", unsafe_allow_html=True)


def chart(fig, height=340):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(size=12, color=INK), legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


@st.cache_resource(show_spinner=False)
def get_meta():
    return load_models()[2]


@st.cache_resource(show_spinner=False, max_entries=4)
def get_result(folder: str, margin: float):
    import os
    return run(folder, margin=margin, n_sims=int(os.environ.get("FEEDER_SIMS", "40")),
               time_limit=float(os.environ.get("FEEDER_SOLVER_SECONDS", "2")))


def find_data_folder(root: Path) -> Path | None:
    best, best_n = None, 0
    for p in [root, *root.rglob("*")]:
        if p.is_dir() and "__MACOSX" not in p.parts:
            n = sum((p / f).exists() for f in REQUIRED)
            if n > best_n:
                best, best_n = p, n
    return best


def format_error(folder, problems):
    st.error("This folder is not in the `data/test` format, so the models can't run on it.")
    st.markdown("\n".join(f"- {p}" for p in problems[:10]))
    st.caption("Expected the 7 files of data/test: " + ", ".join(REQUIRED) + ", for feeders F01–F40.")


try:
    META = get_meta()
except Exception as e:
    st.error(f"No trained models found in `models/`. Run `python -m src.train` first. ({e})")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### FEEDER-24")
    st.caption("Next-day plan for 40 feeders on 5 grid stations")
    source = st.radio("Input data", ["Test folder (data/test)", "Another folder", "Upload ZIP"])
    folder = str(C.TEST_DIR)
    if source == "Another folder":
        folder = st.text_input("Folder path", value=str(C.TEST_DIR))
    elif source == "Upload ZIP":
        up = st.file_uploader("ZIP file", type=["zip"])
        folder = None
        if up is not None:
            key = f"zip_{up.name}_{up.size}"
            if key not in st.session_state:
                tmp = Path(tempfile.mkdtemp(prefix="feeder24_"))
                with zipfile.ZipFile(io.BytesIO(up.getvalue())) as z:
                    z.extractall(tmp)
                st.session_state[key] = str(find_data_folder(tmp) or tmp)
            folder = st.session_state[key]
    with st.expander("Settings"):
        margin = st.slider("Safety margin", 0.0, 0.25, float(META["margin"]), 0.01,
                           help="The plan keeps forecast × (1 + margin) below supply. "
                                f"{META['margin']:.2f} was chosen on validation data.")
    if st.button("Run models", type="primary", use_container_width=True):
        st.session_state["job"] = (folder, margin)

st.title("FEEDER-24 · Next-day control room plan")
st.caption("Demand forecast, trip risk and load-shedding plan, produced by the trained models from a raw data folder.")

job = st.session_state.get("job")
if not job:
    st.write("")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Demand forecast**  \nMW each feeder will draw, hour by hour.")
    c2.markdown("**2. Trip risk**  \nChance of an unplanned trip in each 6-hour block.")
    c3.markdown("**3. Shedding plan**  \nWhich feeders to switch off, and when, so no station overloads.")
    st.info("Choose the input data on the left and press **Run models**.")
    st.stop()

folder, margin = job
if not folder or not Path(folder).exists():
    st.error(f"Folder not found: {folder}")
    st.stop()
problems = validate_folder(Path(folder))
if problems:
    format_error(folder, problems)
    st.stop()

with st.spinner("Running the models…"):
    try:
        res = get_result(folder, margin)
    except FolderFormatError as e:
        format_error(e.folder, e.problems)
        st.stop()
    except Exception as e:
        st.error(f"The run stopped: {e}")
        st.stop()

D, TR, SH, CO = res.demand, res.trips, res.station_hourly, res.costs
days = sorted(D["group"].unique())
day_label = D.groupby("group")["date"].first().map(lambda d: pd.to_datetime(d).strftime("%a %d %b %Y"))

# ------------------------------------------------------------------ headline numbers
def card(col, label, value, note=""):
    col.markdown(f"<div class='card'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='n'>{note}</div></div>", unsafe_allow_html=True)


m = st.columns(4)
saved = 1 - CO["expected_cost"].sum() / max(CO["no_shed_expected"].sum(), 1e-9)
card(m[0], "Target days", len(days), f"{D['feeder_id'].nunique()} feeders · {D['grid_station'].nunique()} stations")
card(m[1], "Shedding cost", f"{CO['expected_cost'].sum():,.0f}", f"{saved:.0%} lower than no plan")
card(m[2], "Trip alerts", int(TR["trip_flag"].sum()), f"of {len(TR):,} feeder-blocks")
card(m[3], "Run time", f"{res.timings['total_s']:.0f} s", "all three tasks")
st.write("")

tab_plan, tab_all, tab_scores, tab_dl = st.tabs(["Daily plan", "All days", "Model scores", "Downloads"])

# ------------------------------------------------------------------ daily plan
with tab_plan:
    c1, c2 = st.columns(2)
    g = c1.selectbox("Day", days, format_func=lambda x: day_label[x])
    stn = c2.selectbox("Grid station", sorted(D["grid_station"].unique()))
    d = D[(D["group"] == g) & (D["grid_station"] == stn)]
    sh = SH[(SH["group"] == g) & (SH["grid_station"] == stn)].sort_values("hour")
    tr = TR[(TR["group"] == g) & (TR["grid_station"] == stn)]
    co = CO[(CO["group"] == g) & (CO["grid_station"] == stn)].iloc[0]

    short = (sh["forecast_mw"] - sh["available_mw"]).clip(lower=0)
    n_short = int((short > 0).sum())
    shed_feeders = d.loc[d["shed"] == 1, "feeder_id"].nunique()
    top = tr.sort_values("trip_prob", ascending=False).iloc[0]
    lines = [
        f"Peak demand **{sh['forecast_mw'].max():.1f} MW** at {int(sh.loc[sh['forecast_mw'].idxmax(), 'hour']):02d}:00. "
        + (f"Supply is short in **{n_short} hours** (up to {short.max():.1f} MW)." if n_short else "Supply covers demand all day."),
        f"Plan: **{int(d['shed'].sum())} feeder-hours** switched off across {shed_feeders} feeders. "
        f"Cost **{co['expected_cost']:.0f}** vs {co['no_shed_expected']:.0f} with no plan.",
        f"Highest trip risk: **{top['feeder_id']}**, {BLOCKS[int(top['block'])]} ({top['trip_prob']:.0%}).",
    ]
    st.markdown("<div class='summary'>" + "<br>".join(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", l) for l in lines)
                + "</div>", unsafe_allow_html=True)

    st.markdown("### Demand vs supply")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sh["hour"], y=sh["forecast_mw"], name="Forecast demand", line=dict(color=GREY, width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=sh["hour"], y=sh["available_mw"], name="Available supply", line=dict(color=INK, width=2, shape="hv")))
    fig.add_trace(go.Scatter(x=sh["hour"], y=sh["planned_draw_mw"], name="Load after shedding", line=dict(color=BLUE, width=3)))
    fig.update_xaxes(title="Hour", dtick=2)
    fig.update_yaxes(title="MW")
    chart(fig, 320)

    st.markdown("### Shedding plan")
    st.caption("Red = switched off. Critical feeders (★) are never switched off.")
    sp = d.pivot(index="feeder_id", columns="hour", values="shed").reindex(columns=range(24))
    crit = d.groupby("feeder_id")["critical"].first()
    labels = [f"{f} ★" if crit[f] else f for f in sp.index]
    fig = go.Figure(go.Heatmap(z=sp.values, x=list(range(24)), y=labels, zmin=0, zmax=1, showscale=False,
                               colorscale=[[0, "#EEF1F4"], [1, RED]], xgap=2, ygap=2,
                               hovertemplate="%{y}, %{x}:00<extra></extra>"))
    fig.update_xaxes(dtick=1, title="Hour")
    fig.update_yaxes(autorange="reversed")
    chart(fig, 40 + 28 * len(sp))

    st.markdown("### Feeders")
    tp = tr.pivot(index="feeder_id", columns="block", values="trip_prob").reindex(columns=range(4))
    tp.columns = [f"Trip risk {b}" for b in BLOCKS]
    tbl = d.groupby("feeder_id").agg(Category=("category", "first"), Priority=("priority_weight", "first"),
                                     Critical=("critical", "first"), **{"Peak MW": ("demand_mw", "max")},
                                     **{"Hours off": ("shed", "sum")})
    tbl["Critical"] = tbl["Critical"].map({1: "yes", 0: ""})
    tbl = tbl.join(tp)
    tbl.index.name = "Feeder"
    tbl["Trip alert"] = tr.groupby("feeder_id")["trip_flag"].max().map({1: "yes", 0: ""})
    st.dataframe(tbl.style.format({"Peak MW": "{:.2f}", "Priority": "{:g}",
                                   **{c: "{:.0%}" for c in tp.columns}}),
                 use_container_width=True, height=36 + 35 * len(tbl))

# ------------------------------------------------------------------ all days
with tab_all:
    st.markdown("### Every day and station")
    st.caption("One row per target day and grid station.")
    shortfall = SH.assign(gap=(SH["forecast_mw"] - SH["available_mw"]).clip(lower=0)).groupby(
        ["group", "grid_station"]).agg(peak=("forecast_mw", "max"), short_h=("gap", lambda g: int((g > 0).sum())),
                                       short_max=("gap", "max"))
    alerts = TR.groupby(["group", "grid_station"])["trip_flag"].sum().rename("alerts")
    ov = CO.set_index(["group", "grid_station"]).join(shortfall).join(alerts).reset_index()
    ov["Day"] = ov["group"].map(day_label)
    ov = ov.rename(columns={"grid_station": "Station", "peak": "Peak MW", "short_h": "Hours short",
                            "short_max": "Max shortfall MW", "shed_feeder_hours": "Feeder-hours off",
                            "expected_cost": "Cost", "no_shed_expected": "Cost with no plan", "alerts": "Trip alerts"})
    st.dataframe(ov[["Day", "Station", "Peak MW", "Hours short", "Max shortfall MW", "Feeder-hours off",
                     "Cost", "Cost with no plan", "Trip alerts"]].style.format(
        {"Peak MW": "{:.1f}", "Max shortfall MW": "{:.1f}", "Cost": "{:.0f}", "Cost with no plan": "{:.0f}"}),
        use_container_width=True, hide_index=True, height=min(36 + 35 * len(ov), 560))

    st.markdown("### Cost by day and station")
    piv = ov.pivot(index="Day", columns="Station", values="Cost")
    piv = piv.loc[[day_label[g] for g in days]]
    piv["Total"] = piv.sum(axis=1)
    st.dataframe(piv.style.format("{:.0f}"), use_container_width=True, height=min(36 + 35 * len(piv), 560))

    st.markdown("### Highest trip risks")
    top = TR.sort_values("trip_prob", ascending=False).head(15).copy()
    top["Day"] = top["group"].map(day_label)
    top["Block"] = top["block"].map(lambda b: BLOCKS[int(b)])
    top = top.rename(columns={"feeder_id": "Feeder", "grid_station": "Station", "trip_prob": "Trip risk"})
    st.dataframe(top[["Day", "Station", "Feeder", "Block", "Trip risk"]].style.format({"Trip risk": "{:.0%}"}),
                 use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ model scores
with tab_scores:
    st.markdown("### Validation scores")
    st.caption("Measured on training history with time-based cross-validation (each day only sees its previous 7 days), "
               "never on the scoreboard.")
    mt = pd.read_csv(C.REPORTS / "margin_tuning.csv")
    best = mt.loc[(mt["margin"] - META["margin"]).abs().idxmin()]
    scores = pd.DataFrame([
        ["A · Trip risk", "ROC-AUC", f"{META['trip_oof_auc']:.3f}", "0.5 = random guess"],
        ["A · Trip risk", "F1", f"{META['trip_oof_f1']:.3f}", f"cut-off {META['threshold']:.2f}; only {META['trip_base_rate']:.0%} of blocks have a trip"],
        ["B · Demand", "RMSE", f"{META['demand_season_rmse']:.3f} MW", f"Jul–Oct days with forecast-like weather; last-week baseline {META['demand_lag7_rmse']:.3f} MW"],
        ["B · Demand", "R²", f"{META['demand_season_r2']:.3f}", "1.0 = perfect"],
        ["C · Shedding", "Replay cost", f"{best['cost']:,.0f}", f"vs {best['no_shed_cost']:,.0f} with no plan ({1 - best['cost'] / best['no_shed_cost']:.0%} lower)"],
        ["C · Shedding", "Safety margin", f"{META['margin']:.2f}", "chosen by replaying plans on validation days"],
    ], columns=["Task", "Metric", "Score", "Context"])
    st.dataframe(scores, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.metric("Model size", f"{META['model_size_mb']:.1f} MB")
    c2.metric("Run time on this folder", f"{res.timings['total_s']:.0f} s")

    st.markdown("### Data cleaning (this folder)")
    q = res.quality
    clean_tbl = pd.DataFrame([
        ["Duplicate meter rows removed", q.get("meter_duplicates_dropped", 0)],
        ["kW readings converted to MW", q.get("meter_kw_readings_rescaled", 0)],
        ["Missing meter hours (left empty)", q.get("meter_missing_hours", 0)],
        ["Shedding entries past midnight fixed", q.get("shedding_midnight_wraps_fixed", 0)],
        ["Shed hours excluded from demand", q.get("hours_shed", 0)],
        ["Tripped hours excluded from demand", q.get("hours_tripped", 0)],
        ["Pick-up hours excluded from demand", q.get("hours_pickup_excluded", 0)],
        ["Trips with no cause", q.get("trips_missing_cause", 0)],
        ["Clean demand hours", f"{q.get('hours_clean', 0):,} of {q.get('hours_total', 0):,}"],
    ], columns=["Check", "Count"])
    clean_tbl["Count"] = clean_tbl["Count"].astype(str)
    st.dataframe(clean_tbl, use_container_width=True, hide_index=True)

    st.markdown("### Most important inputs")
    NAMES = {"prof_mean": "Same hour, 7-day average", "baseline": "7-day baseline level", "prof_max": "Same hour, 7-day max",
             "prof_med": "Same hour, 7-day median", "dow": "Day of week", "lag7": "Same hour last week",
             "lag1": "Same hour yesterday", "temp_delta_h": "Temperature vs last week", "hour": "Hour of day",
             "is_holiday": "Public holiday", "category": "Feeder category", "trend_ratio": "Recent trend",
             "feeder_trip_rate_blk": "Feeder's trip history (block)", "feeder_trip_rate": "Feeder's trip history",
             "days_since_trip": "Days since last trip", "pred_blk_max_util": "Forecast peak / capacity",
             "pred_blk_mean_util": "Forecast average / capacity", "tr1": "Trips yesterday", "tr3": "Trips last 3 days",
             "tr7": "Trips last 7 days", "day_temp_c_max": "Day max temperature", "blk_temp_c_max": "Block max temperature",
             "blk_wind_kmh_max": "Block max wind", "heat_stress": "Heat x loading", "weather_stress": "Wind x rain x age",
             "complaints": "Complaints snapshot", "hist_shed_h": "Hours shed last week", "prev_dmax": "Yesterday's peak",
             "prof_prev_h": "Previous hour, 7-day avg", "prof_next_h": "Next hour, 7-day avg", "priority_weight": "Priority weight"}
    c1, c2 = st.columns(2)
    for col, fname, title in [(c1, "demand_importance.csv", "Demand (B)"), (c2, "trip_importance.csv", "Trip risk (A)")]:
        imp = pd.read_csv(C.REPORTS / fname, index_col=0).iloc[:, 0].head(8)
        t = pd.DataFrame({"Input": [NAMES.get(i, i) for i in imp.index], "Share": imp.values})
        col.markdown(f"**{title}**")
        col.dataframe(t.style.format({"Share": "{:.0%}"}), use_container_width=True, hide_index=True)

    st.markdown("### How it works")
    st.markdown(
        "- **Cleaning:** UTC → Pakistan time, kW meters converted to MW, duplicates removed, "
        "shed / tripped / pick-up hours excluded from demand.\n"
        "- **Demand (B):** LightGBM on the last 7 days of load, the weather forecast and the calendar; trained with simulated forecast error.\n"
        "- **Trip risk (A):** LightGBM (3-seed bag) on weather, recent trips, forecast load vs capacity and asset age.\n- **Tuning:** Optuna on time folds; settings kept only if they also win on an untouched Apr–Jun holdout.\n"
        "- **Shedding (C):** an optimiser picks the cheapest set of feeders to switch off each hour, "
        "respecting the 2-hour, 6-hour, critical-feeder and pick-up rules.")

# ------------------------------------------------------------------ downloads
with tab_dl:
    st.markdown("### Submission files")
    st.caption("Every number comes straight from the models.")
    c1, c2, c3 = st.columns(3)
    c1.download_button("submission_a.csv", res.sub_a.to_csv(index=False), "submission_a.csv", "text/csv", use_container_width=True)
    c2.download_button("submission_b.csv", res.sub_b.to_csv(index=False), "submission_b.csv", "text/csv", use_container_width=True)
    c3.download_button("submission_c.csv", res.sub_c.to_csv(index=False), "submission_c.csv", "text/csv", use_container_width=True)
    c1, c2 = st.columns(2)
    c1.download_button("All files (.zip)", zip_bundle(res), "feeder24_outputs.zip", "application/zip", use_container_width=True)
    c2.download_button("Printable report (.html)", html_report(res), "daily_plan_report.html", "text/html", use_container_width=True)
    st.caption(f"{len(res.sub_a):,} rows in A · {len(res.sub_b):,} rows in B and C · {int(res.sub_c['shed'].sum()):,} feeder-hours shed")
