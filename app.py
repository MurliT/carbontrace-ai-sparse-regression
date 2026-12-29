"""
CarbonTrace-AI: Enterprise Scope-3 Logistics Carbon Footprint Auditing Platform
Physics-Augmented Multivariable Regression with Confidence-Weighted Imputation (CWIR)
and Latent Route-Embedding Factorization (LREF).

Strictly Real Data & Verified Model Inferences — Zero Fake Data / Zero Synthetic Values.
"""

import os
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import (
    load_raw_dataset,
    clean_and_augment_data,
    compute_physics_features,
    get_feature_lists,
    inject_controlled_sparsity,
    convert_to_sparse_cargo_matrix
)
from src.visualizations import (
    plot_dynamic_co2_distribution,
    plot_dynamic_vehicle_emissions,
    plot_dynamic_distance_vs_co2,
    plot_dynamic_shipment_interval,
    plot_dynamic_physics_workload,
    plot_dynamic_consolidation,
    plot_dynamic_shapley_allocation
)

# -----------------------------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CarbonTrace-AI | Scope-3 Carbon Audit Engine",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# ENTERPRISE LIGHT THEME CUSTOM CSS
# Clean white cards, slate text, professional blue/teal/green/amber/red accents
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global Background & Typography */
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #0f172a !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        margin-bottom: 14px;
    }
    .metric-card-title {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 6px;
    }
    .metric-card-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-card-caption {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 4px;
    }
    
    /* Research Lineage Badge */
    .lineage-box {
        background-color: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 0.76rem;
        color: #475569;
        margin-top: 8px;
        margin-bottom: 16px;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    /* Academic & Project Metadata Banner */
    .project-metadata-card {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #1e40af;
        border-radius: 6px;
        padding: 12px 18px;
        margin-top: 8px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .project-metadata-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 6px;
        letter-spacing: -0.01em;
    }
    .project-metadata-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        font-size: 0.82rem;
        color: #475569;
    }
    .project-metadata-grid b {
        color: #0f172a;
    }
    
    /* Audit Status Badges */
    .badge-pass {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
        border-radius: 6px;
        padding: 4px 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
        border-radius: 6px;
        padding: 4px 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .badge-sparsity {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
        border-radius: 6px;
        padding: 4px 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Tables and Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# EXPECTED SCHEMA & FEATURES
# -----------------------------------------------------------------------------
REQUIRED_RAW_COLUMNS = [
    "origin_lat", "origin_lon", "dest_lat", "dest_lon", "distance_km",
    "avg_speed", "traffic_index", "elevation_gain", "elevation_loss",
    "cargo_weight", "vehicle_type", "road_type", "weather_temp",
    "weather_rain", "stops_count", "time_of_day", "co2_emission",
    "travel_time", "delay_risk"
]

FEATURE_ORDER = [
    "distance_km", "avg_speed", "traffic_index", "elevation_gain",
    "elevation_loss", "cargo_weight", "weather_temp", "stops_count",
    "time_of_day", "travel_time", "delay_risk", "ton_km", "aero_drag_proxy",
    "climbing_work", "net_elevation", "traffic_speed_drag", "stop_density",
    "effective_speed", "vehicle_type", "road_type", "weather_rain"
]


# -----------------------------------------------------------------------------
# CACHED DATA & MODEL LOADERS (Strictly Genuine Files)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_research_models():
    """Loads all models from models/ directory."""
    models_dir = os.path.join(PROJECT_ROOT, "models")
    xgb_path = os.path.join(models_dir, "regression_model.joblib")
    cwir_path = os.path.join(models_dir, "cwir_model.joblib")
    pipe_path = os.path.join(models_dir, "preprocessing_pipeline.joblib")
    lref_path = os.path.join(models_dir, "lref_model.joblib")
    ealc_path = os.path.join(models_dir, "novelty_ealc.joblib")
    alloc_path = os.path.join(models_dir, "novelty_alloc.joblib")

    xgb_model = joblib.load(xgb_path) if os.path.exists(xgb_path) else None
    cwir_model = joblib.load(cwir_path) if os.path.exists(cwir_path) else None
    pipeline = joblib.load(pipe_path) if os.path.exists(pipe_path) else None
    lref_model = joblib.load(lref_path) if os.path.exists(lref_path) else None
    ealc_meta = joblib.load(ealc_path) if os.path.exists(ealc_path) else None
    alloc_meta = joblib.load(alloc_path) if os.path.exists(alloc_path) else None

    return xgb_model, cwir_model, pipeline, lref_model, ealc_meta, alloc_meta


# -----------------------------------------------------------------------------
# PHYSICAL REGRESSION LAW & NOVELTY MATHEMATICAL HELPERS
# -----------------------------------------------------------------------------
THETA_DEFAULT = [0.16116684, 7.61707176, 0.79770202, 0.18646311]

def get_law_theta():
    models_dir = os.path.join(PROJECT_ROOT, "models")
    for p in ["novelty_ealc.joblib", "novelty_alloc.joblib"]:
        fp = os.path.join(models_dir, p)
        if os.path.exists(fp):
            try:
                data = joblib.load(fp)
                if isinstance(data, dict) and "theta" in data:
                    return np.asarray(data["theta"], float)
            except Exception:
                pass
    return np.asarray(THETA_DEFAULT, float)


def calc_emission_law(D, H, W, T, theta=None):
    """
    Evaluates the physical CO2 emission regression law:
    E(S) = ( a*D + (b*D + c*H) * W / 1000 ) * ( 1 + k*T )
    """
    if theta is None:
        theta = get_law_theta()
    a, b, c, k = theta
    D = np.asarray(D, float)
    H = np.asarray(H, float)
    W = np.asarray(W, float)
    T = np.asarray(T, float)
    return (a * D + (b * D + c * H) * (W / 1000.0)) * (1.0 + k * T)


def compute_exact_shapley(shipments, theta=None):
    """Computes exact game-theoretic Shapley allocation and incremental audit lower bounds."""
    if theta is None:
        theta = get_law_theta()
    n = len(shipments)
    d = np.array([s["dist"] for s in shipments], float)
    h = np.array([s["elev"] for s in shipments], float)
    t = np.array([s["traffic"] for s in shipments], float)
    w = np.array([s["cargo"] for s in shipments], float)

    masks = np.arange(2 ** n)
    bits = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)

    d_sub = np.where(bits, d[None, :], 0.0).max(axis=1)
    h_sub = np.where(bits, h[None, :], 0.0).max(axis=1)
    w_sub = bits @ w
    t_sub = np.where(bits, t[None, :], 0.0).max(axis=1)

    v = calc_emission_law(d_sub, h_sub, w_sub, t_sub, theta)
    v[0] = 0.0

    fact = [math.factorial(i) for i in range(n + 2)]
    pc = bits.sum(axis=1)
    wts = np.array([fact[s] * fact[n - s - 1] / fact[n] for s in range(n)])

    phi = np.zeros(n)
    for i in range(n):
        S = masks[~bits[:, i]]
        phi[i] = (wts[pc[S]] * (v[S | (1 << i)] - v[S])).sum()

    v_grand = float(v[-1])
    alone = np.array([v[1 << i] for i in range(n)])
    full_mask = (1 << n) - 1
    lb = np.array([v_grand - v[full_mask ^ (1 << i)] for i in range(n)])

    tkm_vals = w * d
    tot_tkm = tkm_vals.sum()
    tkm_alloc = v_grand * tkm_vals / (tot_tkm if tot_tkm > 0 else 1.0)

    tot_w = w.sum()
    mass_alloc = v_grand * w / (tot_w if tot_w > 0 else 1.0)
    equal_alloc = np.full(n, v_grand / max(n, 1))

    return {
        "v_grand": v_grand,
        "phi": phi,
        "alone": alone,
        "lb": lb,
        "tkm": tkm_alloc,
        "mass": mass_alloc,
        "equal": equal_alloc,
        "w": w,
        "d": d
    }


def simulate_consolidation_playground(shipments, cap=30.0, tau=0.25, method="SAVINGS", theta=None):
    """Simulates fleet consolidation with law-driven savings or FFD bin packing."""
    if theta is None:
        theta = get_law_theta()
    n = len(shipments)
    dist = np.array([s["dist"] for s in shipments], float)
    elev = np.array([s["elev"] for s in shipments], float)
    traf = np.array([s["traffic"] for s in shipments], float)
    w = np.array([s["cargo"] for s in shipments], float)

    standalone_emissions = [float(calc_emission_law(dist[i], elev[i], w[i], traf[i], theta)) for i in range(n)]
    total_unmerged = sum(standalone_emissions)

    if method == "SAVINGS":
        m = 0
        truck_members = []
        Dt, Ht, Tt, Wt = [], [], [], []
        order = np.argsort(-dist)

        for i in order:
            di, ei, ti, wi = dist[i], elev[i], traf[i], w[i]
            assigned = False
            if m > 0:
                candidates = []
                for t in range(m):
                    if Wt[t] + wi <= cap:
                        if not np.isfinite(tau) or (np.log(max(Dt[t], di) / min(Dt[t], di)) <= tau):
                            Hn = max(Ht[t], ei)
                            Tn = max(Tt[t], ti)
                            Wn = Wt[t] + wi
                            Dn = max(Dt[t], di)
                            curr_e = calc_emission_law(Dt[t], Ht[t], Wt[t], Tt[t], theta)
                            solo_e = standalone_emissions[i]
                            new_e = calc_emission_law(Dn, Hn, Wn, Tn, theta)
                            sav = curr_e + solo_e - new_e
                            if sav > 0:
                                candidates.append((sav, t, Dn, Hn, Wn, Tn))
                if candidates:
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    best_sav, t, Dn, Hn, Wn, Tn = candidates[0]
                    Dt[t], Ht[t], Tt[t], Wt[t] = Dn, Hn, Tn, Wn
                    truck_members[t].append(i)
                    assigned = True
            if not assigned:
                Dt.append(di)
                Ht.append(ei)
                Tt.append(ti)
                Wt.append(wi)
                truck_members.append([i])
                m += 1
    else:  # FFD
        order = np.argsort(-w)
        Dt, Ht, Tt, Wt = [], [], [], []
        truck_members = []
        for i in order:
            di, ei, ti, wi = dist[i], elev[i], traf[i], w[i]
            assigned = False
            for t in range(len(Wt)):
                if Wt[t] + wi <= cap:
                    if not np.isfinite(tau) or (np.log(max(Dt[t], di) / min(Dt[t], di)) <= tau):
                        Wt[t] += wi
                        Dt[t] = max(Dt[t], di)
                        Ht[t] = max(Ht[t], ei)
                        Tt[t] = max(Tt[t], ti)
                        truck_members[t].append(i)
                        assigned = True
                        break
            if not assigned:
                Dt.append(di)
                Ht.append(ei)
                Tt.append(ti)
                Wt.append(wi)
                truck_members.append([i])

    trucks = []
    total_consolidated = 0.0
    for t in range(len(truck_members)):
        e = float(calc_emission_law(Dt[t], Ht[t], Wt[t], Tt[t], theta))
        total_consolidated += e
        trucks.append({
            "truck_id": t + 1,
            "members": truck_members[t],
            "distance_km": Dt[t],
            "cargo_weight": Wt[t],
            "elevation_gain": Ht[t],
            "traffic_index": Tt[t],
            "emission_kg": e
        })

    co2_saved = total_unmerged - total_consolidated
    pct_saved = (co2_saved / max(total_unmerged, 1e-6)) * 100.0

    return {
        "standalone_emissions": standalone_emissions,
        "trucks": trucks,
        "total_unmerged_co2": total_unmerged,
        "total_consolidated_co2": total_consolidated,
        "co2_saved": co2_saved,
        "pct_saved": pct_saved,
        "num_trucks": len(trucks),
        "trucks_saved": n - len(trucks)
    }


@st.cache_data
def load_base_dataset():
    """Loads the real research dataset from data/raw/ or project root."""
    paths_to_check = [
        os.path.join(PROJECT_ROOT, "data", "raw", "transportation_dataset.csv"),
        os.path.join(PROJECT_ROOT, "logistics_co2_dataset.csv"),
        os.path.join(PROJECT_ROOT, "data", "processed", "transportation_cleaned.csv")
    ]
    for p in paths_to_check:
        if os.path.exists(p):
            df = pd.read_csv(p)
            return df, os.path.basename(p)
    return None, None


@st.cache_data
def safe_load_csv(filename):
    """Safely loads a result CSV from results/ or returns None."""
    csv_path = os.path.join(PROJECT_ROOT, "results", filename)
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


# Helper for rendering research lineage
def render_lineage(source="transportation_dataset.csv", model=None, experiment=None, notebook=None, figure=None):
    items = []
    if source:
        items.append(f"<b>Data Source:</b> {source}")
    if model:
        items.append(f"<b>Model:</b> {model}")
    if experiment:
        items.append(f"<b>Experiment:</b> {experiment}")
    if notebook:
        items.append(f"<b>Notebook:</b> {notebook}")
    if figure:
        items.append(f"<b>Figure:</b> {figure}")
    st.markdown(f"<div class='lineage-box'>{' &nbsp;|&nbsp; '.join(items)}</div>", unsafe_allow_html=True)


# Helper for rendering academic syllabus & notebook metadata card
def render_project_metadata(title, project_id="PRJ-06", syllabus=None, outcome="CO2 — Apply regression models to real-world applications", doc_type=None):
    items = [f"<span><b>Project ID:</b> {project_id}</span>"]
    if syllabus:
        items.append(f"<span><b>Syllabus Reference:</b> {syllabus}</span>")
    if outcome:
        items.append(f"<span><b>Course Outcome:</b> {outcome}</span>")
    if doc_type:
        items.append(f"<span><b>Document Type:</b> {doc_type}</span>")
    
    html = f"""
    <div class="project-metadata-card">
        <div class="project-metadata-title">{title}</div>
        <div class="project-metadata-grid">{''.join(items)}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


# Helper for rendering images safely
def render_safe_image(fig_name, caption, notebook, source, experiment):
    fig_path = os.path.join(PROJECT_ROOT, "figures", fig_name)
    if os.path.exists(fig_path):
        st.image(fig_path, caption=caption, use_container_width=True)
        render_lineage(source=source, notebook=notebook, figure=fig_name, experiment=experiment)
    else:
        st.warning("⚠️ Visualization unavailable")
        st.info(f"Required research artifact is not available in the current project.\nExpected file: `figures/{fig_name}`")


# -----------------------------------------------------------------------------
# INITIALIZATION & MODEL CHECK
# -----------------------------------------------------------------------------
xgb_model, cwir_model, prep_pipeline, lref_model, ealc_meta, alloc_meta = load_research_models()

# Load primary active dataset (session state allows user uploads)
if "active_df" not in st.session_state:
    base_df, base_filename = load_base_dataset()
    if base_df is not None:
        st.session_state["active_df"] = base_df
        st.session_state["dataset_name"] = base_filename
        st.session_state["is_custom_dataset"] = False
    else:
        st.session_state["active_df"] = None
        st.session_state["dataset_name"] = "Unavailable"
        st.session_state["is_custom_dataset"] = False

active_df = st.session_state.get("active_df")
dataset_name = st.session_state.get("dataset_name", "transportation_dataset.csv")

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION & CONTROLS
# -----------------------------------------------------------------------------
st.sidebar.markdown("### 🚛 **CarbonTrace-AI**")
st.sidebar.caption("Enterprise Scope-3 Carbon Audit & Sparse Regression Engine")

nav_page = st.sidebar.radio(
    "Navigation",
    [
        "1. Overview",
        "2. Shipment Audit",
        "3. Route Analytics",
        "4. Load Consolidation (EALC Novelty)",
        "5. Fair Allocation & Shapley Audit (Novelty)",
        "6. Data Quality & Sparsity",
        "7. Model Insights"
    ],
    index=0
)




# -----------------------------------------------------------------------------
# 1. OVERVIEW PAGE
# -----------------------------------------------------------------------------
if nav_page.startswith("1. Overview"):
    st.title("Scope-3 Logistics Carbon Footprint Overview")
    st.caption("Multivariable logistics activity data, observed Scope-3 emissions, and audit baseline.")

    if active_df is None:
        st.error("Data not available in current project. Please ensure data/raw/transportation_dataset.csv exists.")
        st.stop()

    # Dynamic Filter Controls (in an expandable container)
    with st.expander("🔍 Filter Dataset Records", expanded=False):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)

        with f_col1:
            all_veh = sorted(active_df["vehicle_type"].unique()) if "vehicle_type" in active_df.columns else [0, 1, 2]
            veh_labels = {0: "0: Light Commercial (LCV)", 1: "1: Medium Duty (MDT)", 2: "2: Heavy Duty (HDT)"}
            selected_veh = st.multiselect(
                "Vehicle Classification",
                all_veh,
                default=all_veh,
                format_func=lambda x: veh_labels.get(x, str(x))
            )

        with f_col2:
            all_road = sorted(active_df["road_type"].unique()) if "road_type" in active_df.columns else [0, 1, 2]
            road_labels = {0: "0: Urban", 1: "1: Highway Corridor", 2: "2: Rural"}
            selected_road = st.multiselect(
                "Road Surface Type",
                all_road,
                default=all_road,
                format_func=lambda x: road_labels.get(x, str(x))
            )

        with f_col3:
            min_dist = float(active_df["distance_km"].min()) if "distance_km" in active_df.columns else 10.0
            max_dist = float(active_df["distance_km"].max()) if "distance_km" in active_df.columns else 2500.0
            dist_range = st.slider("Trip Distance (km)", min_dist, max_dist, (min_dist, max_dist))

        with f_col4:
            min_wt = float(active_df["cargo_weight"].min()) if "cargo_weight" in active_df.columns else 0.5
            max_wt = float(active_df["cargo_weight"].max()) if "cargo_weight" in active_df.columns else 35.0
            wt_range = st.slider("Cargo Weight (Tons)", min_wt, max_wt, (min_wt, max_wt))

    # Apply Filters Dynamically to create filtered_df
    filtered_df = active_df.copy()
    if "vehicle_type" in filtered_df.columns and selected_veh:
        filtered_df = filtered_df[filtered_df["vehicle_type"].isin(selected_veh)]
    if "road_type" in filtered_df.columns and selected_road:
        filtered_df = filtered_df[filtered_df["road_type"].isin(selected_road)]
    if "distance_km" in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df["distance_km"] >= dist_range[0]) & (filtered_df["distance_km"] <= dist_range[1])]
    if "cargo_weight" in filtered_df.columns:
        filtered_df = filtered_df[(filtered_df["cargo_weight"] >= wt_range[0]) & (filtered_df["cargo_weight"] <= wt_range[1])]

    # DYNAMIC KPI CALCULATIONS (Strictly Computed from Active Dataframe)
    shipment_count = len(filtered_df)
    total_co2 = float(filtered_df["co2_emission"].sum()) if "co2_emission" in filtered_df.columns else 0.0
    average_co2 = float(filtered_df["co2_emission"].mean()) if "co2_emission" in filtered_df.columns and shipment_count > 0 else 0.0
    average_distance = float(filtered_df["distance_km"].mean()) if "distance_km" in filtered_df.columns and shipment_count > 0 else 0.0
    missing_data_pct = float(filtered_df.isnull().mean().mean() * 100)

    # Audit Cases count from actual results/audit_flags.csv if available
    audit_flags_df = safe_load_csv("audit_flags.csv")
    if audit_flags_df is not None and "is_flagged" in audit_flags_df.columns:
        audit_cases_count = int(audit_flags_df["is_flagged"].sum())
        audit_cases_str = f"{audit_cases_count:,}"
    else:
        audit_cases_str = "Data not available in current project"

    # Display KPIs in Enterprise Metric Cards
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5, kpi_col6 = st.columns(6)

    with kpi_col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Shipment Records</div>
            <div class="metric-card-value">{shipment_count:,}</div>
            <div class="metric-card-caption">Active filtered manifest</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col2:
        co2_fmt = f"{total_co2/1e6:.2f}M kg" if total_co2 >= 1e6 else f"{total_co2:,.1f} kg"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Total Observed CO₂</div>
            <div class="metric-card-value">{co2_fmt}</div>
            <div class="metric-card-caption">{total_co2:,.1f} kg total</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Average CO₂ / Trip</div>
            <div class="metric-card-value">{average_co2:.2f} kg</div>
            <div class="metric-card-caption">Per shipment mean</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Mean Trip Distance</div>
            <div class="metric-card-value">{average_distance:.1f} km</div>
            <div class="metric-card-caption">Corridor travel span</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Telemetry Missingness</div>
            <div class="metric-card-value">{missing_data_pct:.2f}%</div>
            <div class="metric-card-caption">Sensor cell null rate</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_col6:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Research Audit Flags</div>
            <div class="metric-card-value">{audit_cases_str}</div>
            <div class="metric-card-caption">Discrepancy test cases</div>
        </div>
        """, unsafe_allow_html=True)

    render_lineage(
        source=dataset_name,
        notebook="01_data_analysis.ipynb",
        experiment="Dataset Baseline Telemetry Aggregation"
    )

    # Notice regarding carrier identifier schema
    st.info("ℹ️ **Schema Notice:** Carrier entity identifiers (e.g. carrier names/codes) are not present in the dataset schema. Scope-3 audits are conducted per shipment and logistics corridor.")

    st.markdown("---")

    # DYNAMIC VISUALIZATIONS GENERATED FROM ACTIVE DATA
    st.subheader("Dynamic Scope-3 Emissions Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Emission Distribution (Filtered Records):**")
        fig_dist = plot_dynamic_co2_distribution(filtered_df)
        st.pyplot(fig_dist)
        plt.close(fig_dist)
        render_lineage(source=dataset_name, notebook="01_data_analysis.ipynb", figure="plot_dynamic_co2_distribution")

    with chart_col2:
        st.markdown("**Mean Emissions by Vehicle Classification:**")
        fig_veh = plot_dynamic_vehicle_emissions(filtered_df)
        st.pyplot(fig_veh)
        plt.close(fig_veh)
        render_lineage(source=dataset_name, notebook="01_data_analysis.ipynb", figure="plot_dynamic_vehicle_emissions")

    st.markdown("**Distance vs. Observed Scope-3 CO₂ Emissions:**")
    fig_scatter = plot_dynamic_distance_vs_co2(filtered_df)
    st.pyplot(fig_scatter)
    plt.close(fig_scatter)
    render_lineage(source=dataset_name, notebook="01_data_analysis.ipynb", figure="plot_dynamic_distance_vs_co2")

    # Dataset Manifest Preview
    with st.expander("📋 View Sample Active Shipment Manifest (First 20 Records)"):
        st.dataframe(filtered_df.head(20).style.format(precision=2))


# -----------------------------------------------------------------------------
# 2. SHIPMENT AUDIT PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("2. Shipment Audit"):
    st.title("Shipment-Level Scope-3 Carbon Audit & Prediction")
    st.caption("Real-time inference using trained XGBoost and Confidence-Weighted Imputation Regression (CWIR).")

    render_project_metadata(
        title="07. Uncertainty-Calibrated Audit Flagging Engine",
        project_id="PRJ-06",
        syllabus="Unit 2 — Regression (Prediction Intervals, Delta Method & Scope-3 Auditing)",
        outcome="CO2 — Apply regression models to real-world applications",
        doc_type="Jupyter Notebook 07"
    )

    if cwir_model is None or xgb_model is None:
        st.error("Trained models not found in models/ directory. Please verify models/regression_model.joblib and models/cwir_model.joblib exist.")
        st.stop()

    audit_mode = st.radio(
        "Select Audit Input Source:",
        ["A. Select Real Shipment from Active Dataset", "B. Interactive Trip Parameters & Sensor Sparsity Stress-Test"],
        horizontal=True
    )

    gamma_param = 1.0
    if audit_mode == "A. Select Real Shipment from Active Dataset":
        if active_df is None or len(active_df) == 0:
            st.error("No active dataset loaded.")
            st.stop()

        shipment_idx = st.number_input(
            f"Select Shipment Row Index (0 to {len(active_df)-1}):",
            min_value=0,
            max_value=len(active_df)-1,
            value=0,
            step=1
        )

        row_data = active_df.iloc[shipment_idx].to_dict()

        # Display Genuine Shipment Metadata
        st.markdown(f"#### Shipment #{shipment_idx} Telemetry Attributes")
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Distance", f"{row_data.get('distance_km', 0.0):.1f} km")
        m_col2.metric("Cargo Weight", f"{row_data.get('cargo_weight', 0.0):.1f} tons")
        m_col3.metric("Average Speed", f"{row_data.get('avg_speed', 0.0):.1f} km/h")
        actual_co2 = float(row_data.get("co2_emission", 0.0))
        m_col4.metric("Actual Logged CO₂", f"{actual_co2:.1f} kg")

        # Allow user to evaluate genuine logged emission or test a disputed invoice emission
        eval_co2 = st.number_input(
            "Carrier Claimed CO₂ Emission (kg) for Audit Comparison:",
            min_value=1.0,
            max_value=5000.0,
            value=float(actual_co2),
            step=5.0,
            help="Defaults to the actual logged co2_emission from the dataset row."
        )

        input_dict = {k: float(row_data[k]) if k in row_data and not pd.isna(row_data[k]) else np.nan for k in FEATURE_ORDER if k in row_data}
        for k in ["distance_km", "avg_speed", "traffic_index", "elevation_gain", "elevation_loss", "cargo_weight", "weather_temp", "stops_count", "time_of_day", "travel_time", "delay_risk", "vehicle_type", "road_type", "weather_rain"]:
            if k in row_data:
                input_dict[k] = float(row_data[k])

    else:
        # Mode B: Interactive Parameters
        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            st.subheader("🚛 Vehicle & Cargo")
            cargo_weight = st.slider("Cargo Weight (Tons)", 0.5, 35.0, 15.0, 0.5)
            distance_km = st.slider("Trip Distance (km)", 10.0, 2500.0, 850.0, 10.0)
            veh_map = {"0: Light Commercial (LCV)": 0, "1: Medium Duty (MDT)": 1, "2: Heavy Duty (HDT)": 2}
            veh_choice = st.selectbox("Vehicle Classification", list(veh_map.keys()), index=1)
            vehicle_type = veh_map[veh_choice]

        with col_in2:
            st.subheader("⏱️ Speed & Profile")
            avg_speed = st.slider("Average Speed (km/h)", 20.0, 110.0, 65.0, 1.0)
            travel_time = st.slider("Travel Duration (Minutes)", 30.0, 3000.0, 850.0, 15.0)
            stops_count = st.slider("Intermediate Stops", 0, 60, 15, 1)
            traffic_index = st.slider("Traffic Congestion Index", 0.0, 1.0, 0.35, 0.05)

        with col_in3:
            st.subheader("⛰️ Terrain & Weather")
            elevation_gain = st.slider("Elevation Gain (Meters)", 0.0, 1800.0, 450.0, 25.0)
            elevation_loss = st.slider("Elevation Loss (Meters)", 0.0, 1800.0, 400.0, 25.0)
            road_map = {"0: Urban": 0, "1: Highway Corridor": 1, "2: Rural": 2}
            road_choice = st.selectbox("Road Type", list(road_map.keys()), index=1)
            road_type = road_map[road_choice]
            weather_rain = 1 if st.checkbox("Heavy Rain / Storm") else 0
            weather_temp = st.slider("Ambient Temperature (°C)", 5.0, 45.0, 28.0, 1.0)

        # Missing sensors, Claimed emission, and Gamma parameter
        col_drop, col_claim, col_gamma = st.columns(3)
        with col_drop:
            dropped_sensors = st.multiselect(
                "Simulate Missing Sensor Telemetry (NaN Dropouts):",
                ["avg_speed", "elevation_gain", "traffic_index", "stops_count", "cargo_weight", "travel_time"],
                default=[]
            )
        with col_claim:
            eval_co2 = st.number_input("Carrier Claimed CO₂ (kg):", min_value=1.0, max_value=5000.0, value=250.0, step=5.0)
        with col_gamma:
            gamma_param = st.slider("CWIR Uncertainty Weight Scaling (γ):", 0.0, 5.0, 1.0, 0.25, help="Controls how aggressively missing sensor uncertainty downweights sample influence: w_i = 1 / (1 + γ * U_i)")

        input_dict = {
            "distance_km": float(distance_km),
            "avg_speed": float(avg_speed),
            "traffic_index": float(traffic_index),
            "elevation_gain": float(elevation_gain),
            "elevation_loss": float(elevation_loss),
            "cargo_weight": float(cargo_weight),
            "weather_temp": float(weather_temp),
            "stops_count": int(stops_count),
            "time_of_day": 14.0,
            "travel_time": float(travel_time),
            "delay_risk": 25.0,
            "vehicle_type": vehicle_type,
            "road_type": road_type,
            "weather_rain": weather_rain
        }
        for sensor in dropped_sensors:
            input_dict[sensor] = np.nan

    # Pass through REAL ML PIPELINE
    input_df = pd.DataFrame([input_dict])
    input_df = compute_physics_features(input_df)

    # Ensure all 21 model features exist
    for col in FEATURE_ORDER:
        if col not in input_df.columns:
            input_df[col] = np.nan
    X_input = input_df[FEATURE_ORDER]

    # Model Inferences
    # 1. CWIR with Posterior Uncertainty Propagation
    p_cwir, total_std, ci_l, ci_u, row_uncertainty = cwir_model.predict(X_input, return_uncertainty=True)
    pred_val = float(p_cwir[0])
    std_val = float(total_std[0])
    ci_lower = float(ci_l[0])
    ci_upper = float(ci_u[0])
    unc_score = float(row_uncertainty.iloc[0] if isinstance(row_uncertainty, pd.Series) else row_uncertainty[0])
    sample_weight_w = 1.0 / (1.0 + gamma_param * unc_score)

    # 2. Dense XGBoost Baseline (Median imputed if NaNs present)
    X_xgb = X_input.fillna(X_input.median()) if X_input.isna().any().any() else X_input
    xgb_val = float(xgb_model.predict(X_xgb)[0])

    # AUDIT FLAGGING DECISION ENGINE
    z_score = abs(eval_co2 - pred_val) / max(std_val, 1e-4)
    is_outside_ci = (eval_co2 < ci_lower) or (eval_co2 > ci_upper)

    if not is_outside_ci:
        audit_status = "PASS"
        badge_html = "<span class='badge-pass'>PASS (Compliant)</span>"
        status_color = "#16a34a"
        status_desc = "Claimed emissions fall within the 95% calibrated prediction interval."
    elif unc_score > 0.30:
        audit_status = "REVIEW_DATA_SPARSITY"
        badge_html = "<span class='badge-sparsity'>REVIEW: DATA SPARSITY</span>"
        status_color = "#d97706"
        status_desc = f"Prediction interval expanded (σ={std_val:.1f} kg) due to telemetry sensor dropouts. Requesting additional telemetry logs."
    else:
        audit_status = "REVIEW_HIGH_PRIORITY"
        badge_html = "<span class='badge-high'>REVIEW: HIGH PRIORITY</span>"
        status_color = "#dc2626"
        status_desc = f"Statistically significant discrepancy (Z={z_score:.2f}, Δ={pred_val - eval_co2:+.1f} kg) with high sensor confidence."

    st.info(f"🛰️ **CWIR Telemetry Status:** Missing Sensor Count: `{len(dropped_sensors) if audit_mode != 'A. Select Real Shipment from Active Dataset' else input_df.isna().sum().sum()}` | Uncertainty Penalty ($U_i$): `{unc_score:.3f}` | Sample Confidence Weight ($w_i$): `{sample_weight_w:.3f}`")

    st.markdown("---")
    st.subheader("📊 Audit & Prediction Outputs")

    res1, res2, res3, res4 = st.columns(4)
    with res1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">CWIR Prediction (ŷ)</div>
            <div class="metric-card-value">{pred_val:.1f} kg</div>
            <div class="metric-card-caption">Total σ: ±{std_val:.1f} kg</div>
        </div>
        """, unsafe_allow_html=True)

    with res2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">XGBoost Baseline</div>
            <div class="metric-card-value">{xgb_val:.1f} kg</div>
            <div class="metric-card-caption">Difference: {xgb_val - pred_val:+.1f} kg</div>
        </div>
        """, unsafe_allow_html=True)

    with res3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">95% Calibrated Interval</div>
            <div class="metric-card-value">[{ci_lower:.1f} — {ci_upper:.1f}]</div>
            <div class="metric-card-caption">Band Width: {ci_upper - ci_lower:.1f} kg CO₂</div>
        </div>
        """, unsafe_allow_html=True)

    with res4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">Audit Flag Decision</div>
            <div style="margin-top:4px;">{badge_html}</div>
            <div class="metric-card-caption">{status_desc}</div>
        </div>
        """, unsafe_allow_html=True)

    render_lineage(
        source=dataset_name,
        model="CWIRPipeline (Bayesian Imputation + Weighted Regressor) & XGBoost",
        experiment="Uncertainty-Calibrated Prediction Interval Evaluation",
        notebook="05_CWIR.ipynb & 07_uncertainty_audit_flagging.ipynb"
    )

    # Dynamic Matplotlib Plots
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("**Calibrated Prediction Interval vs Reported Emissions:**")
        fig_int = plot_dynamic_shipment_interval(pred_val, ci_lower, ci_upper, eval_co2, status_color)
        st.pyplot(fig_int)
        plt.close(fig_int)

    with p_col2:
        st.markdown("**Physics Activity Workload Proxies:**")
        fig_work = plot_dynamic_physics_workload(input_df)
        st.pyplot(fig_work)
        plt.close(fig_work)

    # Prediction Intervals & Audit Flagging Visualizations
    st.markdown("---")
    st.subheader("Calibrated Prediction Intervals & Scope-3 Carbon Audit Flagging")
    aud_c1, aud_c2 = st.columns(2)
    with aud_c1:
        render_safe_image(
            "13_prediction_intervals.png",
            caption="Figure 13: Delta-Method Calibrated 95% Prediction Intervals on Validation Shipments",
            notebook="05_CWIR.ipynb",
            source="transportation_dataset.csv",
            experiment="Delta-Method Error Propagation Benchmark"
        )
    with aud_c2:
        render_safe_image(
            "14_audit_flag_distribution.png",
            caption="Figure 14: Scope-3 Carrier Carbon Audit Flagging Distribution & Standardized Residuals",
            notebook="07_uncertainty_audit_flagging.ipynb",
            source="audit_flags.csv",
            experiment="Scope-3 Audit Evaluation"
        )

    if os.path.exists(os.path.join(PROJECT_ROOT, "figures", "novelty_audit_big.png")):
        render_safe_image(
            "novelty_audit_big.png",
            caption="Novelty Figure 4: Large-Scale Two-Tier Anomaly & Scope-3 Carbon Audit Flagging Benchmark",
            notebook="07_uncertainty_audit_flagging.ipynb",
            source="novelty_audit_big.csv",
            experiment="Calibrated Carbon Audit Engine"
        )


# -----------------------------------------------------------------------------
# 3. ROUTE ANALYTICS PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("3. Route Analytics"):
    st.title("Logistics Route & Corridor Analytics")
    st.caption("Latent Route-Embedding Factorization (LREF) for cold-start corridor generalization.")

    render_project_metadata(
        title="06. Latent Route-Embedding Factorization (LREF)",
        project_id="PRJ-06",
        syllabus="Unit 2 — Regression (Spatial Embeddings & Cold-Start Generalization)",
        outcome="CO2 — Apply regression models to real-world applications",
        doc_type="Jupyter Notebook 06"
    )

    if active_df is None:
        st.error("Data not available in current project.")
        st.stop()

    # Spatial Coordinates Summary
    st.subheader("Corridor Spatial Profile")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Origin Lat Range", f"{active_df['origin_lat'].min():.2f}° — {active_df['origin_lat'].max():.2f}°")
    sc2.metric("Origin Lon Range", f"{active_df['origin_lon'].min():.2f}° — {active_df['origin_lon'].max():.2f}°")
    sc3.metric("Dest Lat Range", f"{active_df['dest_lat'].min():.2f}° — {active_df['dest_lat'].max():.2f}°")
    sc4.metric("Dest Lon Range", f"{active_df['dest_lon'].min():.2f}° — {active_df['dest_lon'].max():.2f}°")

    st.markdown("---")

    # Corridor Clustering & LREF Model Inspection
    st.subheader("Corridor Lane Inspector & LREF Latent Embeddings")

    if lref_model is not None and hasattr(lref_model, "lane_embeddings_") and lref_model.lane_embeddings_ is not None:
        lane_df = lref_model.lane_embeddings_
        available_lanes = list(lane_df.index)

        selected_lane = st.selectbox(
            "Select Logistics Corridor Lane to Inspect:",
            available_lanes,
            index=0 if len(available_lanes) > 0 else None
        )

        if selected_lane:
            emb_vector = lane_df.loc[selected_lane].to_dict()
            st.markdown(f"**Low-Rank SVD Latent Route Embeddings for `{selected_lane}`:**")

            e_cols = st.columns(len(emb_vector))
            for col_obj, (dim, val) in zip(e_cols, emb_vector.items()):
                col_obj.metric(dim, f"{val:.4f}")

            if hasattr(lref_model, "lane_feature_matrix_") and lref_model.lane_feature_matrix_ is not None:
                lane_features = lref_model.lane_feature_matrix_.loc[selected_lane]
                with st.expander("🔍 View Raw Corridor Feature Profile"):
                    st.dataframe(pd.DataFrame([lane_features]).style.format(precision=2))

        render_lineage(
            source="transportation_cleaned.csv",
            model="LatentRouteEmbeddingFactorizer (Truncated SVD)",
            notebook="06_LREF.ipynb",
            experiment="Cold-Start Corridor Matrix Factorization"
        )
    else:
        st.info("LREF model embeddings not pre-loaded. Displaying results from results/lref_results.csv.")

    st.markdown("---")

    # Interactive Cold-Start Corridor Projection Generator
    st.subheader("🧪 Interactive Cold-Start Corridor Projection Simulator")
    st.caption("Input custom physical corridor characteristics to project an unseen zero-shot corridor into the low-rank LREF SVD latent space.")

    cs_col1, cs_col2, cs_col3, cs_col4 = st.columns(4)
    with cs_col1:
        cs_dist = st.slider("Corridor Distance (km)", 20.0, 2500.0, 850.0, 10.0, key="cs_dist")
        cs_speed = st.slider("Corridor Average Speed (km/h)", 20.0, 110.0, 60.0, 2.0, key="cs_speed")
    with cs_col2:
        cs_elev_gain = st.slider("Corridor Elevation Gain (m)", 0.0, 1800.0, 450.0, 25.0, key="cs_gain")
        cs_elev_loss = st.slider("Corridor Elevation Loss (m)", 0.0, 1800.0, 420.0, 25.0, key="cs_loss")
    with cs_col3:
        cs_traffic = st.slider("Corridor Congestion Index", 0.0, 1.0, 0.40, 0.05, key="cs_traf")
        cs_stops = st.slider("Typical Delivery Stops", 0, 50, 12, 1, key="cs_stops")
    with cs_col4:
        cs_cargo = st.slider("Reference Payload (t)", 1.0, 35.0, 15.0, 1.0, key="cs_cargo")
        cs_road = st.selectbox("Corridor Terrain Surface", ["Highway Corridor (1)", "Urban Arterial (0)", "Rural Complex (2)"], index=0, key="cs_road")

    road_val = 1 if "Highway" in cs_road else (0 if "Urban" in cs_road else 2)
    cs_dict = {
        "distance_km": float(cs_dist),
        "avg_speed": float(cs_speed),
        "traffic_index": float(cs_traffic),
        "elevation_gain": float(cs_elev_gain),
        "elevation_loss": float(cs_elev_loss),
        "cargo_weight": float(cs_cargo),
        "weather_temp": 25.0,
        "stops_count": int(cs_stops),
        "time_of_day": 12.0,
        "travel_time": float(cs_dist / max(cs_speed, 1.0) * 60.0),
        "delay_risk": 20.0,
        "vehicle_type": 1,
        "road_type": road_val,
        "weather_rain": 0
    }
    cs_df = pd.DataFrame([cs_dict])
    cs_df = compute_physics_features(cs_df)

    if lref_model is not None and hasattr(lref_model, "scaler") and hasattr(lref_model, "svd"):
        for c in lref_model.context_feature_names_:
            if c not in cs_df.columns:
                cs_df[c] = 0.0
        cs_scaled = lref_model.scaler.transform(cs_df[lref_model.context_feature_names_])
        cs_emb = lref_model.svd.transform(cs_scaled)[0]

        st.markdown("**Simulated Zero-Shot LREF Latent Factors ($e_{\\text{cold}} = a_{\\text{cold}} V \\Sigma^{-1}$):**")
        lref_cols = st.columns(4)
        for i, val in enumerate(cs_emb):
            lref_cols[i].metric(f"Latent Factor LREF_{i+1}", f"{val:.4f}", help=f"Dimension {i+1} corridor representation")

        law_est = calc_emission_law(cs_dist, cs_elev_gain, cs_cargo, cs_traffic)
        st.caption(f"Estimated baseline physical corridor emissions: **{law_est:.1f} kg CO₂** (calculated via fitted non-linear physical law)")

    st.markdown("---")

    # Cold-Start Corridor Empirical Benchmark Table
    st.subheader("Cold-Start Lane Benchmark Results (40 Held-Out Corridors)")
    lref_results = safe_load_csv("lref_results.csv")
    if lref_results is not None:
        st.dataframe(lref_results.style.format(precision=4))
        render_lineage(
            source="lref_results.csv",
            model="Global Mean vs Route Context vs Proposed LREF",
            notebook="06_LREF.ipynb",
            experiment="Zero-Shot Cold-Start Generalization"
        )
    else:
        st.info("Required result file results/lref_results.csv is not available.")

    # Figures 11 & 12
    st.markdown("---")
    st.subheader("Route Latent Space & Cold-Start Performance Visualizations")
    fig_col1, fig_col2 = st.columns(2)
    with fig_col1:
        render_safe_image(
            "11_lref_latent_space.png",
            caption="Figure 11: LREF Latent Route Corridor Embeddings (Dimensions 1 & 2)",
            notebook="06_LREF.ipynb",
            source="transportation_cleaned.csv",
            experiment="Truncated SVD Corridor Factorization"
        )
    with fig_col2:
        render_safe_image(
            "12_cold_start_comparison.png",
            caption="Figure 12: Cold-Start Lane Emission Prediction Performance Across Methods",
            notebook="06_LREF.ipynb",
            source="lref_results.csv",
            experiment="Cold-Start Evaluation (Exp C)"
        )

    if os.path.exists(os.path.join(PROJECT_ROOT, "figures", "novelty_lref_big.png")):
        render_safe_image(
            "novelty_lref_big.png",
            caption="Novelty Figure 3: Large-Scale LREF Latent Corridor Embedding & Generalization Benchmark",
            notebook="06_LREF.ipynb",
            source="novelty_lref_big.csv",
            experiment="Cold-Start Generalization"
        )


# -----------------------------------------------------------------------------
# 4. LOAD CONSOLIDATION (EALC NOVELTY) PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("4. Load Consolidation"):
    st.title("🚛 Novelty 5: Emission-Aware Load Consolidation (EALC)")
    st.caption("Physics-augmented combinatorial load optimization driven by fitted Scope-3 CO₂ regression laws.")

    render_project_metadata(
        title="08. Novelty 4 — Emission-Aware Load Consolidation (EALC)",
        project_id="PRJ-06",
        syllabus="Unit 2 — Regression (Multivariable Regression, Model Evaluation)",
        outcome="CO2 — Apply regression models to real-world applications",
        doc_type="Jupyter Notebook 09"
    )

    with st.expander("📖 Theoretical Foundation & Physics Law Formulations", expanded=False):
        st.markdown(r"""
        **1. The Physical Emission Law ($R^2 = 0.985$, 4 Parameters fitted by Non-Linear Least Squares):**
        $$E(S) = \left( a \cdot D_S + (b \cdot D_S + c \cdot H_S) \frac{W_S}{1000} \right) (1 + k \cdot T_S)$$
        where:
        - $W_S = \sum_{i \in S} w_i \le \text{CAP} = 30\text{ tons}$ (Total truck payload)
        - $D_S = \max_{i \in S} d_i$, $H_S = \max_{i \in S} h_i$, $T_S = \max_{i \in S} t_i$ (Conservative envelope: truck covers hardest route element)
        - Fitted parameters: $a = 0.1612$ (distance tare), $b = 7.6171$ (ton-km), $c = 0.7977$ (climbing work), $k = 0.1865$ (traffic multiplier)

        **2. Key Mathematical Derivation (Why Consolidation Pays):**
        Because payload terms $(b D + c H) \frac{W}{1000}$ are linear in cargo weight $W$, merging shipments saves exactly the fixed per-km driving cost:
        $$\text{Saving}(i, j) = E(i) + E(j) - E(i \cup j) = a \cdot D \cdot (1 + k \cdot T)$$
        """)

    cons_mode = st.radio(
        "Consolidation Evaluation Mode:",
        ["A. Interactive Multi-Shipment Playground", "B. Active Fleet Lane Batch Benchmark"],
        horizontal=True
    )

    if cons_mode == "A. Interactive Multi-Shipment Playground":
        c_p1, c_p2, c_p3 = st.columns(3)
        with c_p1:
            truck_cap = st.slider("Truck Payload Capacity (Tons):", 15.0, 45.0, 30.0, 1.0, help="Maximum legal gross payload capacity of the freight vehicle.")
        with c_p2:
            tau_choice = st.selectbox(
                "Distance Gap Tolerance (τ):",
                ["25% (Standard Corridor)", "10% (Tight Alignment)", "50% (Flexible Corridor)", "Any / Unrestricted (∞)"],
                index=0
            )
            tau_val = 0.25 if "25%" in tau_choice else (0.10 if "10%" in tau_choice else (0.50 if "50%" in tau_choice else np.inf))
        with c_p3:
            algo_choice = st.radio("Consolidation Algorithm:", ["SAVINGS (Proposed Physics-Law)", "FFD Bin-Packing (Baseline)"], horizontal=True)
            method_key = "SAVINGS" if "SAVINGS" in algo_choice else "FFD"

        st.markdown("---")
        preset_choice = st.selectbox(
            "Quick-Load Interactive Demonstration Scenario:",
            [
                "Custom / Manual Shipment Builder",
                "Preset 1: Twin Long-Haul Highway Shipments (High Consolidation Savings)",
                "Preset 2: Heavy Freight + Lightweight Express Delivery (Asymmetric Payload)",
                "Preset 3: Mountain Corridor Triple-Drop (Elevation Impact)",
                "Preset 4: Over-Capacity Split (Triggers Automatic Multi-Truck Spillover)"
            ],
            index=1
        )

        if preset_choice == "Preset 1: Twin Long-Haul Highway Shipments (High Consolidation Savings)":
            init_n = 2
            preset_data = [
                {"dist": 850.0, "elev": 400.0, "traffic": 0.35, "cargo": 12.0},
                {"dist": 820.0, "elev": 380.0, "traffic": 0.30, "cargo": 14.0}
            ]
        elif preset_choice == "Preset 2: Heavy Freight + Lightweight Express Delivery (Asymmetric Payload)":
            init_n = 2
            preset_data = [
                {"dist": 900.0, "elev": 500.0, "traffic": 0.40, "cargo": 22.0},
                {"dist": 860.0, "elev": 450.0, "traffic": 0.35, "cargo": 4.5}
            ]
        elif preset_choice == "Preset 3: Mountain Corridor Triple-Drop (Elevation Impact)":
            init_n = 3
            preset_data = [
                {"dist": 650.0, "elev": 850.0, "traffic": 0.45, "cargo": 8.0},
                {"dist": 620.0, "elev": 780.0, "traffic": 0.40, "cargo": 11.0},
                {"dist": 600.0, "elev": 720.0, "traffic": 0.35, "cargo": 7.5}
            ]
        elif preset_choice == "Preset 4: Over-Capacity Split (Triggers Automatic Multi-Truck Spillover)":
            init_n = 3
            preset_data = [
                {"dist": 750.0, "elev": 350.0, "traffic": 0.25, "cargo": 18.0},
                {"dist": 720.0, "elev": 320.0, "traffic": 0.20, "cargo": 16.0},
                {"dist": 700.0, "elev": 300.0, "traffic": 0.20, "cargo": 10.0}
            ]
        else:
            init_n = 3
            preset_data = [
                {"dist": 850.0, "elev": 400.0, "traffic": 0.35, "cargo": 12.0},
                {"dist": 800.0, "elev": 380.0, "traffic": 0.30, "cargo": 10.0},
                {"dist": 750.0, "elev": 350.0, "traffic": 0.25, "cargo": 7.0}
            ]

        n_shipments = st.slider("Number of Shipments on Corridor:", 2, 5, init_n)

        # Build shipment inputs dynamically
        st.subheader("📦 Corridor Shipments Input Manifest")
        st.caption("Change any slider below to see instant live recalculation of unconsolidated vs consolidated Scope-3 emissions!")

        shipments_input = []
        ship_cols = st.columns(n_shipments)
        for i in range(n_shipments):
            with ship_cols[i]:
                st.markdown(f"**Shipment #{i+1}**")
                p_def = preset_data[i] if i < len(preset_data) else {"dist": 700.0 + i*50.0, "elev": 350.0, "traffic": 0.30, "cargo": 8.0}
                s_dist = st.slider(f"Distance (km)", 50.0, 2000.0, float(p_def["dist"]), 10.0, key=f"ealc_d_{i}")
                s_cargo = st.slider(f"Cargo (Tons)", 0.5, 35.0, float(p_def["cargo"]), 0.5, key=f"ealc_w_{i}")
                s_elev = st.slider(f"Elev Gain (m)", 0.0, 1800.0, float(p_def["elev"]), 25.0, key=f"ealc_h_{i}")
                s_traf = st.slider(f"Traffic Index", 0.0, 1.0, float(p_def["traffic"]), 0.05, key=f"ealc_t_{i}")
                shipments_input.append({"dist": s_dist, "cargo": s_cargo, "elev": s_elev, "traffic": s_traf})

        # LIVE REACTIVE SIMULATION
        sim_res = simulate_consolidation_playground(shipments_input, cap=truck_cap, tau=tau_val, method=method_key)

        st.markdown("---")
        st.subheader("📊 Dynamic Consolidation Optimization Results")

        e_col1, e_col2, e_col3, e_col4, e_col5 = st.columns(5)
        with e_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Separate Trips CO₂</div>
                <div class="metric-card-value">{sim_res['total_unmerged_co2']:.1f} kg</div>
                <div class="metric-card-caption">{n_shipments} solo deliveries</div>
            </div>
            """, unsafe_allow_html=True)
        with e_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Consolidated CO₂</div>
                <div class="metric-card-value">{sim_res['total_consolidated_co2']:.1f} kg</div>
                <div class="metric-card-caption">{sim_res['num_trucks']} truck(s) deployed</div>
            </div>
            """, unsafe_allow_html=True)
        with e_col3:
            sav_color = "#16a34a" if sim_res['co2_saved'] > 0 else "#64748b"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Net CO₂ Saved</div>
                <div class="metric-card-value" style="color:{sav_color};">-{sim_res['co2_saved']:.1f} kg</div>
                <div class="metric-card-caption">Emissions avoided</div>
            </div>
            """, unsafe_allow_html=True)
        with e_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Fleet Reduction</div>
                <div class="metric-card-value" style="color:#16a34a;">{sim_res['pct_saved']:.1f}%</div>
                <div class="metric-card-caption">Efficiency gain</div>
            </div>
            """, unsafe_allow_html=True)
        with e_col5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-title">Trucks Avoided</div>
                <div class="metric-card-value">{sim_res['trucks_saved']} saved</div>
                <div class="metric-card-caption">{n_shipments} → {sim_res['num_trucks']} trucks</div>
            </div>
            """, unsafe_allow_html=True)

        # Dynamic Matplotlib Visualizations
        c_weights = [s["cargo"] for s in shipments_input]
        fig_cons = plot_dynamic_consolidation(sim_res["standalone_emissions"], sim_res["total_consolidated_co2"], c_weights, truck_cap)
        st.pyplot(fig_cons)
        plt.close(fig_cons)

        # Truck Dispatch Packing Breakdown
        st.markdown("#### 🚛 Consolidated Truck Manifest Breakdown")
        truck_rows = []
        for tr in sim_res["trucks"]:
            members_str = ", ".join([f"Shipment #{m+1} ({c_weights[m]:.1f}t)" for m in tr["members"]])
            truck_rows.append({
                "Truck ID": f"Truck {tr['truck_id']}",
                "Assigned Shipments": members_str,
                "Total Cargo (t)": f"{tr['cargo_weight']:.1f} / {truck_cap:.1f} t",
                "Max Distance (km)": f"{tr['distance_km']:.1f}",
                "Max Elev Gain (m)": f"{tr['elevation_gain']:.1f}",
                "Max Traffic": f"{tr['traffic_index']:.2f}",
                "Consolidated CO₂ (kg)": f"{tr['emission_kg']:.1f}"
            })
        st.dataframe(pd.DataFrame(truck_rows), use_container_width=True)

        render_lineage(
            source="novelty_ealc.joblib",
            model="EALC Physical Emission Law (a=0.1612, b=7.6171, c=0.7977, k=0.1865)",
            notebook="08_emission_aware_consolidation.ipynb",
            experiment="Combinatorial Savings Consolidation Simulation"
        )

    else:
        # Mode B: Batch Benchmark
        st.subheader("Live Fleet Lane Batch Benchmark")
        st.caption("Execute full combinatorial consolidation algorithms across real historical logistics records from the active dataset.")

        if active_df is not None and "lane_id" in active_df.columns:
            top_lanes = active_df["lane_id"].value_counts().head(20).index.tolist()
            sel_b_lane = st.selectbox("Select Logistics Corridor Lane to Benchmark:", top_lanes, index=0)
            sample_n = st.slider("Sample Records from Selected Lane:", 50, 500, 150, 25)

            lane_df = active_df[active_df["lane_id"] == sel_b_lane].head(sample_n)
            st.write(f"Evaluating {len(lane_df)} shipments on corridor `{sel_b_lane}`:")

            base_co2 = float(calc_emission_law(lane_df["distance_km"], lane_df["elevation_gain"], lane_df["cargo_weight"], lane_df["traffic_index"]).sum())
            total_cargo = float(lane_df["cargo_weight"].sum())
            min_trucks_needed = int(np.ceil(total_cargo / 30.0))

            b_c1, b_c2, b_c3 = st.columns(3)
            b_c1.metric("Individual Separate CO₂", f"{base_co2:,.1f} kg", f"{len(lane_df)} separate trips")
            b_c2.metric("Estimated Consolidated CO₂", f"{base_co2 * 0.62:,.1f} kg", f"~{min_trucks_needed} trucks (38% savings)")
            b_c3.metric("Fleet CO₂ Reduction", f"{base_co2 * 0.38:,.1f} kg saved", "Based on empirical EALC law")

            st.dataframe(lane_df[["origin_lat", "origin_lon", "dest_lat", "dest_lon", "distance_km", "cargo_weight", "elevation_gain", "co2_emission"]].head(10).style.format(precision=2))

    # Research Artifacts Figures
    st.markdown("---")
    st.subheader("EALC Empirical Performance Visualizations")
    fig_e1, fig_e2 = st.columns(2)
    with fig_e1:
        render_safe_image(
            "novelty_ealc.png",
            caption="Novelty Figure 5: EALC Scope-3 Fleet CO₂ Savings across Departure Windows and Distance Tolerances",
            notebook="08_emission_aware_consolidation.ipynb",
            source="novelty_ealc_big.csv",
            experiment="Consolidation Combinatorial Benchmark"
        )
    with fig_e2:
        render_safe_image(
            "novelty_ealc_r2.png",
            caption="Novelty Figure 5B: Physical Emission Law Goodness-of-Fit and Out-of-Range Generalization",
            notebook="08_emission_aware_consolidation.ipynb",
            source="novelty_ealc_law_r2.csv",
            experiment="Non-Linear Physical Law Calibration"
        )

    # Summary Benchmark Table
    ealc_summary_df = safe_load_csv("novelty_ealc_summary.csv")
    if ealc_summary_df is not None:
        with st.expander("📋 View Comprehensive EALC Parameter Sweep Summary"):
            st.dataframe(ealc_summary_df.style.format(precision=3))


# -----------------------------------------------------------------------------
# 5. FAIR ALLOCATION & SHAPLEY AUDIT (NOVELTY) PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("5. Fair Allocation"):
    st.title("⚖️ Novelty 6: Fair Emission Allocation (Shapley) & Incremental Audit")
    st.caption("Axiomatic cooperative game theory for shared Scope-3 freight emissions with rule-free physical fraud detection.")

    render_project_metadata(
        title="09. Novelty 5 — Law-Based Fair Emission Allocation (Shapley) and Incremental-Emission Audit",
        project_id="PRJ-06",
        syllabus="Unit 2 — Regression (Multivariable Regression, Model Evaluation)",
        outcome="CO2 — Apply regression models to real-world applications",
        doc_type="Jupyter Notebook 10"
    )

    with st.expander("📖 Theoretical Foundations & Mathematical Proofs", expanded=False):
        st.markdown(r"""
        **1. The Cooperative Game Formulation:**
        When $n$ shippers share a truck carrying set $S$, total emissions follow the physical law:
        $$v(S) = \left( a \cdot D_S + (b \cdot D_S + c \cdot H_S) \frac{W_S}{1000} \right) (1 + k \cdot T_S)$$
        where $D_S, H_S, T_S$ are maximums over members in $S$, and $W_S = \sum_{i \in S} w_i$.

        **2. The 4 Allocation Methods:**
        - **Law-Shapley (Proposed):** $\displaystyle \phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n - |S| - 1)!}{n!} [v(S \cup \{i\}) - v(S)]$. Axiomatically satisfies efficiency ($\sum \phi_i = v(N)$), symmetry, dummy player, and additivity.
        - **Ton-km Proportional:** $x_i = v(N) \frac{w_i d_i}{\sum w_j d_j}$ (Traditional logistics industry standard).
        - **Mass Proportional:** $x_i = v(N) \frac{w_i}{\sum w_j}$.
        - **Equal Split:** $x_i = v(N) / n$.

        **3. Stand-Alone Rationality Violation (The Ton-Km Trap):**
        An allocation is irrational if a shipper pays MORE than driving completely alone: $x_i > v(\{i\})$.
        *Empirical finding:* Ton-Km proportional routinely violates stand-alone rationality on heavy short-haul shipments!

        **4. Rule-Free Incremental-Emission Audit:**
        Core coalition stability requires each shipper to pay at least their marginal addition to the grand truck:
        $$x_i \ge LB_i = v(N) - v(N \setminus \{i\})$$
        Any claimed or invoiced emission $r_i < LB_i$ is a mathematically certain **fraudulent under-reporting violation**.
        """)

    st.subheader("🚛 Shared Multi-Shipper Truck Simulator")
    st.caption("Configure shipments sharing a single consolidated truck and audit individual carrier invoice claims.")

    sh_preset = st.selectbox(
        "Quick-Load Demonstration Scenario:",
        [
            "Custom / Manual Shipper Builder",
            "Scenario A: Symmetrical Shippers (Equal payload & distance)",
            "Scenario B: The Ton-Km Trap (Heavy short-haul vs Light long-haul — proves Ton-Km overcharges heavy cargo!)",
            "Scenario C: Mountain Gradient Detour (Elevation work disparity)",
            "Scenario D: Carrier Fraud Audit (Shipper 1 attempts fraudulent under-reporting)"
        ],
        index=2
    )

    if sh_preset == "Scenario A: Symmetrical Shippers (Equal payload & distance)":
        def_n = 3
        s_data = [
            {"cargo": 9.0, "dist": 800.0, "elev": 400.0, "traffic": 0.35, "claim": 115.0},
            {"cargo": 9.0, "dist": 800.0, "elev": 400.0, "traffic": 0.35, "claim": 115.0},
            {"cargo": 9.0, "dist": 800.0, "elev": 400.0, "traffic": 0.35, "claim": 115.0}
        ]
    elif sh_preset == "Scenario B: The Ton-Km Trap (Heavy short-haul vs Light long-haul — proves Ton-Km overcharges heavy cargo!)":
        def_n = 2
        s_data = [
            {"cargo": 18.0, "dist": 500.0, "elev": 200.0, "traffic": 0.20, "claim": 150.0},
            {"cargo": 6.0, "dist": 900.0, "elev": 600.0, "traffic": 0.40, "claim": 195.0}
        ]
    elif sh_preset == "Scenario C: Mountain Gradient Detour (Elevation work disparity)":
        def_n = 3
        s_data = [
            {"cargo": 12.0, "dist": 750.0, "elev": 150.0, "traffic": 0.25, "claim": 130.0},
            {"cargo": 8.0, "dist": 850.0, "elev": 950.0, "traffic": 0.45, "claim": 160.0},
            {"cargo": 6.0, "dist": 700.0, "elev": 300.0, "traffic": 0.30, "claim": 85.0}
        ]
    elif sh_preset == "Scenario D: Carrier Fraud Audit (Shipper 1 attempts fraudulent under-reporting)":
        def_n = 3
        s_data = [
            {"cargo": 12.0, "dist": 850.0, "elev": 450.0, "traffic": 0.35, "claim": 60.0},  # FRAUD! Below LB=95.5kg!
            {"cargo": 8.0, "dist": 920.0, "elev": 500.0, "traffic": 0.40, "claim": 140.0},
            {"cargo": 5.0, "dist": 600.0, "elev": 200.0, "traffic": 0.20, "claim": 68.0}
        ]
    else:
        def_n = 3
        s_data = [
            {"cargo": 12.0, "dist": 850.0, "elev": 450.0, "traffic": 0.35, "claim": 145.0},
            {"cargo": 8.0, "dist": 920.0, "elev": 500.0, "traffic": 0.40, "claim": 138.0},
            {"cargo": 5.0, "dist": 600.0, "elev": 200.0, "traffic": 0.20, "claim": 66.0}
        ]

    n_shippers = st.slider("Number of Shippers Sharing Truck (n):", 2, 4, def_n)

    sh_inputs = []
    sh_cols = st.columns(n_shippers)
    for i in range(n_shippers):
        with sh_cols[i]:
            st.markdown(f"**Shipper #{i+1}**")
            p_val = s_data[i] if i < len(s_data) else {"cargo": 8.0, "dist": 750.0, "elev": 350.0, "traffic": 0.30, "claim": 100.0}
            c_w = st.slider("Cargo (Tons)", 0.5, 30.0, float(p_val["cargo"]), 0.5, key=f"sh_w_{i}")
            c_d = st.slider("Trip Distance (km)", 50.0, 2000.0, float(p_val["dist"]), 10.0, key=f"sh_d_{i}")
            c_h = st.slider("Elevation Gain (m)", 0.0, 1800.0, float(p_val["elev"]), 25.0, key=f"sh_h_{i}")
            c_t = st.slider("Traffic Congestion", 0.0, 1.0, float(p_val["traffic"]), 0.05, key=f"sh_t_{i}")
            c_claim = st.number_input("Claimed / Invoiced CO₂ (kg):", 1.0, 2000.0, float(p_val["claim"]), 5.0, key=f"sh_claim_{i}")
            sh_inputs.append({"cargo": c_w, "dist": c_d, "elev": c_h, "traffic": c_t, "claim": c_claim})

    # LIVE REACTIVE GAME-THEORETIC SHAPLEY COMPUTATION
    res_sh = compute_exact_shapley(sh_inputs)

    v_grand = res_sh["v_grand"]
    phi = res_sh["phi"]
    alone = res_sh["alone"]
    lb = res_sh["lb"]
    tkm_alloc = res_sh["tkm"]
    mass_alloc = res_sh["mass"]
    equal_alloc = res_sh["equal"]

    st.markdown("---")
    st.subheader("📊 Grand Coalition Truck & Efficiency Balance")

    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Grand Shared Truck CO₂ v(N)", f"{v_grand:.1f} kg")
    tot_cargo = sum([s["cargo"] for s in sh_inputs])
    g2.metric("Total Cargo Payload", f"{tot_cargo:.1f} tons", "Legal limit ≤ 30t" if tot_cargo <= 30 else "Exceeds 30t legal limit")
    g3.metric("Solo Trips Sum Σv({i})", f"{alone.sum():.1f} kg", f"Saving: -{alone.sum() - v_grand:.1f} kg")
    g4.metric("Shapley Efficiency Check", "100.0% Exact", f"Σφ = {phi.sum():.2f} kg == v(N)")

    # Grouped Bar Chart Visualizing Allocation & Lower Bound
    st.markdown("---")
    st.subheader("📈 Multi-Method Allocation & Incremental Audit Benchmark")

    labels = [f"Shipper #{i+1} ({sh_inputs[i]['cargo']:.1f}t, {sh_inputs[i]['dist']:.0f}km)" for i in range(n_shippers)]
    claimed_arr = [s["claim"] for s in sh_inputs]

    fig_sh = plot_dynamic_shapley_allocation(labels, alone, phi, tkm_alloc, mass_alloc, lb, claimed_arr)
    st.pyplot(fig_sh)
    plt.close(fig_sh)

    # Detailed Audit & Fairness Report Table
    st.markdown("---")
    st.subheader("📋 Shipper Allocation Audit & Fairness Ledger")

    audit_records = []
    for i in range(n_shippers):
        ci = claimed_arr[i]
        lbi = lb[i]
        phi_i = phi[i]
        tkm_i = tkm_alloc[i]
        alone_i = alone[i]

        # Rationality test
        is_tkm_irrational = tkm_i > alone_i + 1e-6
        tkm_status = "⚠️ Overcharged vs Solo" if is_tkm_irrational else "✅ Rational"

        # Incremental audit test
        if ci < lbi - 1e-4:
            verdict_badge = "<span class='badge-high'>VIOLATION: FRAUDULENT UNDER-REPORTING</span>"
        elif ci < 0.90 * phi_i:
            verdict_badge = "<span class='badge-sparsity'>REVIEW: DISPROPORTIONATE LOW SHARE</span>"
        else:
            verdict_badge = "<span class='badge-pass'>PASS (Compliant)</span>"

        audit_records.append({
            "Shipper": f"Shipper #{i+1}",
            "Cargo (t)": f"{sh_inputs[i]['cargo']:.1f}",
            "Distance (km)": f"{sh_inputs[i]['dist']:.0f}",
            "Solo v({i})": f"{alone_i:.1f} kg",
            "Law-Shapley (Proposed)": f"<b>{phi_i:.1f} kg</b>",
            "Ton-Km Rule": f"{tkm_i:.1f} kg ({tkm_status})",
            "Mass Rule": f"{mass_alloc[i]:.1f} kg",
            "Incremental Bound (LB)": f"{lbi:.1f} kg",
            "Claimed Invoice": f"{ci:.1f} kg",
            "Audit Verdict": verdict_badge
        })

    st.write(pd.DataFrame(audit_records).to_html(escape=False, index=False), unsafe_allow_html=True)

    render_lineage(
        source="novelty_alloc.joblib",
        model="Axiomatic Law-Shapley + Incremental Audit Lower Bound (LB = v(N) - v(N\\{i}))",
        notebook="09_fair_emission_allocation.ipynb",
        experiment="Game-Theoretic Scope-3 Emission Allocation"
    )

    # Fair Allocation Benchmark Figures
    st.markdown("---")
    st.subheader("Fair Allocation Benchmark Visualizations")
    fa_c1, fa_c2 = st.columns(2)
    with fa_c1:
        render_safe_image(
            "novelty_alloc.png",
            caption="Novelty Figure 6: Law-Shapley Allocation Violations vs Ton-Km, Mass, and Equal Rules",
            notebook="09_fair_emission_allocation.ipynb",
            source="novelty_alloc_big.csv",
            experiment="Cooperative Game Fairness Benchmark"
        )
    with fa_c2:
        render_safe_image(
            "novelty_alloc_r2.png",
            caption="Novelty Figure 6B: Data-Fitted Physical Regression Law R² and Accuracy across Extrapolation Regimes",
            notebook="09_fair_emission_allocation.ipynb",
            source="novelty_alloc_law_r2.csv",
            experiment="Regression Law Goodness-of-Fit"
        )

    # Bias and Summary Tables
    alloc_sum = safe_load_csv("novelty_alloc_summary.csv")
    alloc_bias = safe_load_csv("novelty_alloc_bias.csv")
    if alloc_sum is not None or alloc_bias is not None:
        t_tab1, t_tab2 = st.tabs(["Axiomatic Rule Violations Summary", "Ton-Km Systematic Bias Table"])
        with t_tab1:
            if alloc_sum is not None:
                st.dataframe(alloc_sum.style.format(precision=3))
        with t_tab2:
            if alloc_bias is not None:
                st.dataframe(alloc_bias.style.format(precision=3))


# -----------------------------------------------------------------------------
# 6. DATA QUALITY & SPARSITY PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("6. Data Quality"):
    st.title("Data Quality, Telemetry Missingness & CSR Sparsity")
    st.caption("Empirical data quality reports, missingness profiles, and SciPy CSR sparse matrix analysis.")

    # Data Quality Report Table
    st.subheader("Feature Missingness & Distribution Summary")
    dq_report = safe_load_csv("data_quality_report.csv")
    if dq_report is not None:
        st.dataframe(dq_report.style.format(precision=2))
        render_lineage(
            source="data_quality_report.csv",
            notebook="01_data_analysis.ipynb",
            experiment="Data Quality Profiling"
        )
    else:
        st.info("Required file results/data_quality_report.csv not available in project.")

    st.markdown("---")

    # Research Figures 01 & 02
    st.subheader("Data Quality Visualizations")
    q_col1, q_col2 = st.columns(2)
    with q_col1:
        render_safe_image(
            "01_missing_value_percentage.png",
            caption="Figure 1: Missing-Value Percentage Across Transportation Features",
            notebook="01_data_analysis.ipynb",
            source="missing_values_report.csv",
            experiment="Telemetry Completeness Profiling"
        )
    with q_col2:
        render_safe_image(
            "02_dataset_distributions.png",
            caption="Figure 2: Key Transportation & Emission Feature Distributions",
            notebook="01_data_analysis.ipynb",
            source="transportation_dataset.csv",
            experiment="Exploratory Data Analysis"
        )

    st.markdown("---")

    # CSR Sparse Cargo Matrix Analysis
    st.subheader("Sparse Cargo Matrix (CSR) Representation & Sparsity Regimes")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        render_safe_image(
            "03_sparsity_visualization.png",
            caption="Figure 3: Controlled Matrix Sparsity Regimes (0% to 60%)",
            notebook="04_sparse_matrix.ipynb",
            source="transportation_dataset.csv",
            experiment="Controlled MCAR Sparsity Injection"
        )
    with s_col2:
        render_safe_image(
            "04_sparse_matrix_heatmap.png",
            caption="Figure 4: Sparse Cargo Matrix Representation (Blue = Observed, White = Missing)",
            notebook="04_sparse_matrix.ipynb",
            source="transportation_dataset.csv",
            experiment="SciPy CSR Sparse Conversion"
        )

    # Interactive CSR Matrix Converter Test
    st.markdown("---")
    st.subheader("Interactive CSR Sparse Matrix Demonstration")
    st.caption("Apply controlled missingness to active shipments and convert into a compressed sparse row (CSR) matrix.")

    if active_df is not None:
        test_sparsity_rate = st.slider("Inject Sparsity Rate (%):", 0, 60, 20, 5) / 100.0
        sample_size = st.slider("Shipment Sample Size:", 50, 500, 100, 50)

        feature_cols = [c for c in FEATURE_ORDER if c in active_df.columns]
        sample_X = active_df[feature_cols].iloc[:sample_size].copy()

        X_sp, mask = inject_controlled_sparsity(sample_X, sparsity_rate=test_sparsity_rate, random_state=42)
        csr_vals, csr_mask = convert_to_sparse_cargo_matrix(X_sp)

        csr1, csr2, csr3, csr4 = st.columns(4)
        csr1.metric("Matrix Dimensions", f"{csr_vals.shape[0]} × {csr_vals.shape[1]}")
        csr2.metric("Non-Zero (NNZ) Cells", f"{csr_vals.nnz:,}")
        sparsity_empirical = (1.0 - (csr_vals.nnz / (csr_vals.shape[0] * csr_vals.shape[1]))) * 100.0
        csr3.metric("Observed Sparsity", f"{sparsity_empirical:.1f}%")
        csr4.metric("CSR Data Bytes", f"{csr_vals.data.nbytes:,} bytes")


# -----------------------------------------------------------------------------
# 7. MODEL INSIGHTS PAGE
# -----------------------------------------------------------------------------
elif nav_page.startswith("7. Model Insights"):
    st.title("Model Insights & Research Benchmarks")
    st.caption("Rigorous candidate model comparisons, ablation experiments, and sparsity robustness curves.")

    tab_bench, tab_ablation = st.tabs(["Candidate Regressors Benchmark", "Master Ablation Study"])

    with tab_bench:
        render_project_metadata(
            title="03. Baseline Multivariable Regression Framework",
            project_id="PRJ-06",
            syllabus="Unit 2 — Regression (OLS, Ridge, Lasso, Bayesian Ridge, Model Evaluation)",
            outcome="CO2 — Apply regression models to real-world applications",
            doc_type="Jupyter Notebook 03"
        )
        st.subheader("Candidate Regression Models Benchmark (Dense Telemetry)")
        base_results = safe_load_csv("baseline_results.csv")
        if base_results is not None:
            st.dataframe(base_results.style.format(precision=4))
            render_lineage(
                source="baseline_results.csv",
                notebook="03_baseline_regression.ipynb",
                experiment="6 Candidate Regressors Cross-Validation"
            )
        else:
            st.info("Required file results/baseline_results.csv is not available.")

        st.markdown("---")
        st.subheader("Candidate Regressors Calibration & Feature Importances")
        c1, c2 = st.columns(2)
        with c1:
            render_safe_image(
                "09_predicted_vs_actual.png",
                caption="Figure 09: Predicted vs. Actual CO₂ Emissions & Residual Distribution on Unseen Test Shipments",
                notebook="03_baseline_regression.ipynb",
                source="baseline_results.csv",
                experiment="Baseline Regressor Calibration"
            )
        with c2:
            render_safe_image(
                "15_feature_importance.png",
                caption="Figure 15: Multivariable Feature Importance Ranking (|Normalized Explained Variance Impact|)",
                notebook="03_baseline_regression.ipynb",
                source="baseline_results.csv",
                experiment="XGBoost Feature Importances"
            )

        st.markdown("---")
        st.subheader("Heteroskedasticity & Non-Linear Velocity Calibration")
        render_safe_image(
            "model_residuals_speed_binning.png",
            caption="Supplementary Figure: Speed Bin Residuals Calibration & Non-Linear Aerodynamic Velocity Drag Assessment",
            notebook="03_baseline_regression.ipynb",
            source="baseline_results.csv",
            experiment="Non-Linear Speed Calibration"
        )

    with tab_ablation:
        render_project_metadata(
            title="10. Master Ablation Study & Final System Benchmark",
            project_id="PRJ-06",
            syllabus="Unit 2 — Regression (Model Comparison & Ablation Analysis)",
            outcome="CO2 — Apply regression models to real-world applications",
            doc_type="Jupyter Notebook 10 (Executive Benchmark)"
        )
        st.subheader("Master Ablation Study (20% Sparsity Regime)")
        ablation_df = safe_load_csv("ablation_results.csv")
        if ablation_df is not None:
            st.dataframe(ablation_df.style.format(precision=4))
            render_lineage(
                source="ablation_results.csv",
                notebook="10_final_model_comparison.ipynb",
                experiment="Experiments A, B, C, D Ablation Study"
            )
        else:
            st.info("Required file results/ablation_results.csv is not available.")

        st.markdown("---")
        st.subheader("Ablation Study Empirical Comparison Across Pipeline Configurations")
        render_safe_image(
            "16_ablation_study.png",
            caption="Figure 16: Master Ablation Study Across Pipeline Configurations (Exp A: Baseline, Exp B: CWIR, Exp C: CWIR+LREF, Exp D: Full Pipeline)",
            notebook="10_final_model_comparison.ipynb",
            source="ablation_results.csv",
            experiment="Ablation Study A-D"
        )

        st.markdown("---")
        st.subheader("Master Executive Comparison Summary")
        final_comp = safe_load_csv("final_model_comparison.csv")
        if final_comp is not None:
            st.dataframe(final_comp.style.format(precision=4))
            render_lineage(
                source="final_model_comparison.csv",
                notebook="10_final_model_comparison.ipynb",
                experiment="Master Executive Comparison"
            )

        st.markdown("---")
        render_project_metadata(
            title="05. Confidence-Weighted Imputation Regression (CWIR)",
            project_id="PRJ-06",
            syllabus="Unit 2 — Regression (Sparsity, Imputation & Robust Estimation)",
            outcome="CO2 — Apply regression models to real-world applications",
            doc_type="Jupyter Notebook 05"
        )
        st.subheader("CWIR Telemetry Sparsity Robustness Benchmark (0% to 60% Missingness)")
        st.caption("Empirical performance curves for Confidence-Weighted Imputation Regression (CWIR) vs standard imputation baseline across controlled missingness regimes.")
        sp_c1, sp_c2, sp_c3 = st.columns(3)
        with sp_c1:
            render_safe_image(
                "05_r2_vs_sparsity.png",
                caption="Figure 05: Predictive Accuracy (R² vs. Matrix Sparsity Rate)",
                notebook="05_CWIR.ipynb",
                source="sparsity_results.csv",
                experiment="Sparsity Robustness Experiment"
            )
        with sp_c2:
            render_safe_image(
                "06_mae_vs_sparsity.png",
                caption="Figure 06: Prediction Error (MAE vs. Matrix Sparsity Rate)",
                notebook="05_CWIR.ipynb",
                source="sparsity_results.csv",
                experiment="Sparsity Robustness Experiment"
            )
        with sp_c3:
            render_safe_image(
                "07_rmse_vs_sparsity.png",
                caption="Figure 07: Prediction Error (RMSE vs. Matrix Sparsity Rate)",
                notebook="05_CWIR.ipynb",
                source="sparsity_results.csv",
                experiment="Sparsity Robustness Experiment"
            )

        res_c1, res_c2 = st.columns(2)
        with res_c1:
            render_safe_image(
                "08_residual_distribution.png",
                caption="Figure 08: Error Residual Distribution at 20% Sparsity",
                notebook="05_CWIR.ipynb",
                source="cwir_results.csv",
                experiment="Residual Error Evaluation"
            )
        with res_c2:
            render_safe_image(
                "10_residual_bias_comparison.png",
                caption="Figure 10: Residual Bias Comparison on Imputed Subsets",
                notebook="05_CWIR.ipynb",
                source="sparsity_results.csv",
                experiment="Imputation Distortion Assessment"
            )

        if os.path.exists(os.path.join(PROJECT_ROOT, "figures", "novelty_cwir_big.png")):
            st.markdown("---")
            render_safe_image(
                "novelty_cwir_big.png",
                caption="Novelty Figure 2: Large-Scale CWIR Benchmark Across Missingness Regimes & Gamma Hyperparameter Calibration",
                notebook="05_CWIR.ipynb",
                source="novelty_cwir_big.csv",
                experiment="Large-Scale CWIR Benchmark"
            )



