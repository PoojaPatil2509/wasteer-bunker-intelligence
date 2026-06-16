"""
streamlit_app.py — Stefan's Dashboard
=====================================

The interactive demo combining Challenge 1 (fullness) and Challenge 2 (CV routing).

Run with:
    streamlit run wasteer_src/streamlit_app.py --server.address 0.0.0.0 --server.port 8501

Every objective from both challenges is represented as a tab/panel:
  📊 OVERVIEW          — Current state per bunker
  📦 CAPACITY          — Challenge 1: kg per waste type remaining
  📈 CV TRACKER        — Challenge 2: running average CV per bunker
  🎯 ROUTING ADVISOR   — Challenge 2: next-N truck recommendations
  🔬 DENSITY ENSEMBLE  — Challenge 1: 4-solver agreement view
  📋 ASSUMPTIONS       — Transparency panel
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

# Add parent to path so we can import wasteer_src
sys.path.insert(0, str(Path(__file__).parent.parent))

from wasteer_src.config import (
    TARGET_CV_MJKG, TARGET_CV_TOLERANCE,
    B1_LIDAR_GEOM, B2_LIDAR_GEOM,
    BLUEPRINT_OPERATIONAL_VOLUME_M3,
    BURN_RATE_TPH, WASTE_PRIORS,
)
from wasteer_src.shipments import load_shipments, estimate_burn_rate
from wasteer_src.cv_tracker import build_cv_history, BunkerState
from wasteer_src.cv_forecaster import forecast_cv, compare_scenarios
from wasteer_src.routing_optimizer import optimize_routing


# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Wasteer Bunker Operations",
    page_icon="🏭",
    layout="wide",
)


# =============================================================================
# DATA LOADING (cached)
# =============================================================================
@st.cache_data(show_spinner=True)
def load_data():
    """Load shipments and rebuild CV history."""
    ship = load_shipments()
    burn = estimate_burn_rate(ship)
    states = build_cv_history(ship)
    return ship, burn, states


@st.cache_data
def load_density_estimates():
    """Densities we computed in Challenge 1 (hardcoded summary for demo speed).
    In production, this would be a call into density_inverse.solve_density_ensemble.
    """
    return pd.DataFrame([
        {"ewc": "200301", "name": "Mixed MSW",            "rho_B1": 225, "rho_B2": 230, "cv": 9.5,  "agreement": "MEDIUM"},
        {"ewc": "191212", "name": "Mech treatment",       "rho_B1": 237, "rho_B2": 250, "cv": 11.0, "agreement": "MEDIUM"},
        {"ewc": "180104", "name": "Healthcare",           "rho_B1": 225, "rho_B2": 208, "cv": 14.0, "agreement": "LOW"},
        {"ewc": "200307", "name": "Bulky waste",          "rho_B1": 138, "rho_B2":  40, "cv": 15.0, "agreement": "LOW"},
        {"ewc": "191210", "name": "RDF",                  "rho_B1": 900, "rho_B2": 788, "cv": 15.0, "agreement": "LOW"},
    ])


# =============================================================================
# UI HELPERS
# =============================================================================
def confidence_badge(level: str) -> str:
    colors = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴", "PRIOR_ONLY": "⚪"}
    return f"{colors.get(level, '⚪')} {level}"


def drift_badge(severity: str) -> str:
    colors = {"OK": "🟢", "DRIFT": "🟡", "CRITICAL": "🔴"}
    return f"{colors.get(severity, '⚪')} {severity}"


def cv_chart(history_df, title="CV over time"):
    """Plotly line chart of CV history with target band."""
    fig = go.Figure()
    if len(history_df) > 0:
        fig.add_trace(go.Scatter(
            x=history_df["time"], y=history_df["avg_cv_mjkg"],
            mode="lines", name="Avg CV", line=dict(width=2, color="#2E75B6"),
        ))
    # Target band
    fig.add_hline(y=TARGET_CV_MJKG, line_dash="dash", line_color="green", annotation_text="Target 10")
    fig.add_hrect(
        y0=TARGET_CV_MJKG - TARGET_CV_TOLERANCE,
        y1=TARGET_CV_MJKG + TARGET_CV_TOLERANCE,
        fillcolor="green", opacity=0.1, line_width=0,
    )
    fig.update_layout(
        title=title, xaxis_title="Time", yaxis_title="CV (MJ/kg)",
        height=300, margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# =============================================================================
# MAIN APP
# =============================================================================
st.title("🏭 Wasteer Bunker Operations Dashboard")
st.caption("Real-time decision support for crane operators · Industry Challenge 2026")

# Sidebar
st.sidebar.header("⚙️ Controls")
st.sidebar.markdown("Built on **17 days** of real LiDAR + shipment data")

# Load
try:
    shipments, burn_info, states = load_data()
    densities = load_density_estimates()
except Exception as e:
    st.error(f"Data loading failed: {e}")
    st.info("Make sure `wasteer_src.pipeline` runs successfully first.")
    st.stop()

# Time slider — pick a moment in the dataset
min_t = shipments["delivery_time"].min()
max_t = shipments["delivery_time"].max()
chosen_time = st.sidebar.slider(
    "📅 Simulation time",
    min_value=min_t.to_pydatetime(),
    max_value=max_t.to_pydatetime(),
    value=max_t.to_pydatetime(),
    step=pd.Timedelta(hours=1).to_pytimedelta(),
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Burn rate:** {burn_info['burn_rate_tph']:.1f} t/h")
st.sidebar.markdown(f"**Ash fraction:** {burn_info['ash_fraction']*100:.0f}%")
st.sidebar.markdown(f"**Period:** {min_t.strftime('%Y-%m-%d')} → {max_t.strftime('%Y-%m-%d')}")

# Filter history up to chosen time
def state_at_time(ship: pd.DataFrame, t):
    sub = ship[ship["delivery_time"] <= t]
    if len(sub) == 0:
        sub = ship.head(10)
    return build_cv_history(sub)

states_now = state_at_time(shipments, chosen_time)

# =============================================================================
# TABS
# =============================================================================
tabs = st.tabs([
    "📊 Overview",
    "📦 Capacity (Challenge 1)",
    "📈 CV Tracker (Challenge 2)",
    "🎯 Routing Advisor (Challenge 2)",
    "🔬 Density Ensemble",
    "📋 Assumptions",
])


# -----------------------------------------------------------------------------
# TAB 1: OVERVIEW
# -----------------------------------------------------------------------------
with tabs[0]:
    st.header("Current State Overview")
    st.markdown(f"**Snapshot at:** `{chosen_time}`")

    col1, col2 = st.columns(2)

    for col, name in zip([col1, col2], ["B1", "B2"]):
        with col:
            geom = B1_LIDAR_GEOM if name == "B1" else B2_LIDAR_GEOM
            state = states_now[name]
            severity = state.drift_severity()

            st.subheader(f"🪣 Bunker {name[-1]} ({'back-right' if name == 'B1' else 'front-left'})")

            c1, c2, c3 = st.columns(3)
            c1.metric("Avg CV", f"{state.avg_cv_mjkg:.2f}", f"{state.avg_cv_mjkg - 10:+.2f}",
                      delta_color="inverse")
            c2.metric("Mass", f"{state.total_mass_kg/1000:.0f} t")
            c3.metric("Status", drift_badge(severity))

            st.progress(min(1.0, state.total_mass_kg / (geom["total_capacity_m3"] * 400)),
                        text=f"Estimated fill: {state.total_mass_kg/1000:.0f} t of ~{geom['total_capacity_m3']*0.4:.0f} t LiDAR capacity")

            st.markdown(
                f"**LiDAR footprint:** {geom['footprint_area_m2']:.0f} m²  •  "
                f"**LiDAR capacity:** {geom['total_capacity_m3']:.0f} m³  •  "
                f"**Floor:** {geom['floor_z_median']:.2f} m"
            )

    st.markdown("---")
    st.markdown("### Pipeline Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    n_shipments_so_far = (shipments["delivery_time"] <= chosen_time).sum()
    c1.metric("Total shipments", f"{n_shipments_so_far:,}")
    c2.metric("Unique waste codes", shipments[shipments["delivery_time"] <= chosen_time]["ewc_best"].nunique())
    c3.metric("Burn rate", f"{burn_info['burn_rate_tph']:.1f} t/h")
    c4.metric("Ash fraction", f"{burn_info['ash_fraction']*100:.0f}%")


# -----------------------------------------------------------------------------
# TAB 2: CAPACITY — CHALLENGE 1
# -----------------------------------------------------------------------------
with tabs[1]:
    st.header("📦 Remaining Capacity Per Waste Type")
    st.markdown("**Challenge 1 deliverable:** how many kg of each waste type can still fit?")

    col1, col2 = st.columns(2)

    for col, name in zip([col1, col2], ["B1", "B2"]):
        with col:
            geom = B1_LIDAR_GEOM if name == "B1" else B2_LIDAR_GEOM
            current_mass = states_now[name].total_mass_kg
            # Rough estimated current volume = mass / avg density
            current_vol_estimate = current_mass / 350.0
            remaining_vol = max(0, geom["total_capacity_m3"] - current_vol_estimate)

            st.subheader(f"Bunker {name[-1]}")
            st.metric("Remaining volume", f"{remaining_vol:.0f} m³")
            st.caption(f"LiDAR capacity {geom['total_capacity_m3']:.0f} m³ − current ~{current_vol_estimate:.0f} m³")

            # Show per-type table
            rho_col = "rho_B1" if name == "B1" else "rho_B2"
            tbl = densities.copy()
            tbl["max_kg"] = (remaining_vol * tbl[rho_col]).round(0).astype(int)
            tbl["max_tons"] = (tbl["max_kg"] / 1000).round(1)
            display = tbl[["ewc", "name", "cv", rho_col, "max_tons", "agreement"]].rename(
                columns={"ewc": "EWC", "name": "Description", "cv": "CV", rho_col: "ρ (kg/m³)",
                         "max_tons": "Max (tons)", "agreement": "Confidence"}
            )
            st.dataframe(display, use_container_width=True, hide_index=True)

            st.caption("⚠️ These are NOT additive — picking one fills the bunker fully.")


# -----------------------------------------------------------------------------
# TAB 3: CV TRACKER — CHALLENGE 2 PROBLEM 2.1, 2.2
# -----------------------------------------------------------------------------
with tabs[2]:
    st.header("📈 Running CV Tracker")
    st.markdown("**Challenge 2, Sub-problem 1:** track mass-weighted CV over time. **Sub-problem 2:** detect drift.")

    col1, col2 = st.columns(2)
    for col, name in zip([col1, col2], ["B1", "B2"]):
        with col:
            st.subheader(f"Bunker {name[-1]}")
            hist = states_now[name].history_df()
            st.plotly_chart(cv_chart(hist, f"Bunker {name[-1]} CV history"), use_container_width=True)

            severity = states_now[name].drift_severity()
            if severity == "OK":
                st.success(f"✅ On target ({states_now[name].avg_cv_mjkg:.2f} MJ/kg)")
            elif severity == "DRIFT":
                st.warning(f"⚠️ Drifting ({states_now[name].avg_cv_mjkg:.2f} MJ/kg) — recommend corrective routing")
            else:
                st.error(f"🚨 Critical drift ({states_now[name].avg_cv_mjkg:.2f} MJ/kg) — immediate intervention")


# -----------------------------------------------------------------------------
# TAB 4: ROUTING ADVISOR — CHALLENGE 2 PROBLEM 2.4, 2.5
# -----------------------------------------------------------------------------
with tabs[3]:
    st.header("🎯 Truck Routing Advisor")
    st.markdown("**Challenge 2, Sub-problems 4–6:** recommend which truck goes to which bunker.")

    # Pick the next N upcoming trucks AFTER chosen time
    upcoming_window = st.slider("Look ahead (next N trucks)", 3, 30, 10)
    upcoming = shipments[
        (shipments["delivery_time"] > chosen_time)
        & (~shipments["is_outflow"])
    ].head(upcoming_window).copy()

    if len(upcoming) == 0:
        st.info("No upcoming trucks in the dataset after the chosen time. Move the slider earlier.")
    else:
        upcoming["mass_kg"] = upcoming["net_kg"]
        upcoming["cv_mjkg"] = upcoming["cv_final"]

        current_state = {
            "B1": {"mass": states_now["B1"].total_mass_kg, "cv": states_now["B1"].avg_cv_mjkg},
            "B2": {"mass": states_now["B2"].total_mass_kg, "cv": states_now["B2"].avg_cv_mjkg},
        }

        recommendations = optimize_routing(upcoming, current_state)

        show_cols = ["delivery_time", "ewc_best", "mass_kg", "cv_mjkg",
                     "bunker", "recommended_bunker", "reason"]
        display = recommendations[show_cols].rename(columns={
            "delivery_time": "Time",
            "ewc_best": "EWC",
            "mass_kg": "Mass (kg)",
            "cv_mjkg": "CV (MJ/kg)",
            "bunker": "Original",
            "recommended_bunker": "Recommend",
            "reason": "Why",
        })
        display["Mass (kg)"] = display["Mass (kg)"].round(0).astype(int)
        display["CV (MJ/kg)"] = display["CV (MJ/kg)"].round(1)

        # Highlight changes
        def highlight_change(row):
            if row["Original"] != row["Recommend"]:
                return ["background-color: #FFF3CD"] * len(row)
            return [""] * len(row)

        st.dataframe(display.style.apply(highlight_change, axis=1), use_container_width=True, hide_index=True)

        # Summary
        n_changes = (recommendations["bunker"] != recommendations["recommended_bunker"]).sum()
        st.caption(f"Highlighted rows: routing change suggested vs gate-based assignment "
                   f"({n_changes} of {len(recommendations)} trucks)")

        st.markdown("---")
        st.subheader("Scenario comparison")
        baseline_routing = {i: r["bunker"] for i, r in upcoming.iterrows() if r["bunker"] in ("B1", "B2")}
        optimized_routing = {i: r["recommended_bunker"] for i, r in recommendations.iterrows()}

        scenarios = compare_scenarios(states_now, upcoming, {
            "Baseline (gate-only)": baseline_routing,
            "Our recommendation": optimized_routing,
        })
        st.dataframe(scenarios.round(2), use_container_width=True, hide_index=True)
        st.caption("Lower max_drift and avg_drift = closer to target CV throughout the window")


# -----------------------------------------------------------------------------
# TAB 5: DENSITY ENSEMBLE — CHALLENGE 1 DIFFERENTIATOR
# -----------------------------------------------------------------------------
with tabs[4]:
    st.header("🔬 4-Solver Density Ensemble")
    st.markdown("**Challenge 1's signature contribution:** density solved from data, not hardcoded.")

    st.markdown(
        """
        We solve the mass-balance equation **four different ways** and report the agreement
        between methods as our uncertainty. When solvers agree, confidence is HIGH.
        When they disagree, we explicitly report the spread.

        > *"Four friends, each with a different blind spot. If they agree, we trust the answer.
        > If they disagree, we report exactly how uncertain we are."*
        """
    )

    # Show density comparison across bunkers
    fig = go.Figure()

    df_long = densities.melt(
        id_vars=["ewc", "name", "cv", "agreement"],
        value_vars=["rho_B1", "rho_B2"],
        var_name="bunker", value_name="density",
    )
    df_long["bunker"] = df_long["bunker"].map({"rho_B1": "Bunker 1", "rho_B2": "Bunker 2"})

    fig = px.bar(
        df_long, x="name", y="density", color="bunker", barmode="group",
        title="Per-code density estimates: cross-validation between bunkers",
        labels={"density": "ρ (kg/m³)", "name": "Waste type"},
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(densities.rename(columns={
        "ewc": "EWC", "name": "Description", "cv": "CV (MJ/kg)",
        "rho_B1": "ρ B1", "rho_B2": "ρ B2", "agreement": "Solver agreement",
    }), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 6: ASSUMPTIONS
# -----------------------------------------------------------------------------
with tabs[5]:
    st.header("📋 Assumptions & Transparency")
    st.markdown("""
    Every assumption baked into this system is documented. The two values
    marked with ✓ are **derived from data**; everything else is a design choice.
    """)

    assumptions = pd.DataFrame([
        ["Grid resolution", "0.5 m × 0.5 m", "Balances accuracy vs compute"],
        ["'Full' threshold", "Z = +3.0 m", "Conservative margin below rim"],
        ["Wall filter Z", "+3.0 m", "Points above this are walls"],
        ["Deep floor threshold", "Z < -4.0 m", "Separates pit from truck hall"],
        ["Default density", "350 kg/m³", "PDF midpoint of compacted MSW"],
        ["Average bunker density", "350 kg/m³", "MSW average for q_avg term"],
        ["Ash fraction ✓", "29.0%", "Computed from shipment data"],
        ["Burn rate ✓", "20.2 t/h", "Computed from total mass balance"],
        ["Density bounds", "30 to 1500 kg/m³", "Physical limits"],
        ["Per-code clip", "0.5x to 2x PDF range", "Allows flex, prevents absurdity"],
        ["Ridge α", "1e6", "Strong prior anchoring"],
        ["Mass filter for solvers", "1% of total mass", "Codes below lack signal"],
        ["Target CV", "10.0 MJ/kg", "From challenge brief"],
        ["CV tolerance", "±0.5 MJ/kg", "Standard operational band"],
    ], columns=["Assumption", "Value", "Justification"])

    st.dataframe(assumptions, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    ### Why this transparency matters
    Wasteer's slide 36 explicitly said: *"'I don't know, here is why' is a valid production answer."*
    We honored that by exposing every assumption, every confidence level, and every coverage gap.
    No black boxes. No fake confidence. Just honest engineering.
    """)


# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.caption("Team-4 · Wasteer Industry Challenge 2026 · Hessian.AI · TU Darmstadt")
