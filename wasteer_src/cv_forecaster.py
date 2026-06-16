"""
cv_forecaster.py — Project bunker CV forward in time under different scenarios.

Use cases:
  1. Baseline: what happens if we route trucks as gate-assignment suggests?
  2. Optimized: what happens if we follow the recommendation?
  3. Counterfactual: what if we did nothing?
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from copy import deepcopy

from .config import TARGET_CV_MJKG, BURN_RATE_TPH
from .cv_tracker import BunkerState


def forecast_cv(
    initial_states: dict[str, BunkerState],
    upcoming: pd.DataFrame,
    routing: dict[int, str] | None = None,
    burn_rate_tph_per_bunker: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Simulate the next N truck events and return projected CV trajectory per bunker.

    Args:
        initial_states: current state per bunker
        upcoming: DataFrame with delivery_time, net_kg, cv_final, ewc_best, bunker
        routing: optional override {row_index: "B1" or "B2"}; if None, uses upcoming.bunker
        burn_rate_tph_per_bunker: {"B1": tph, "B2": tph}

    Returns:
        dict of DataFrames with time, mass, avg_cv per bunker over the forecast window
    """
    burn_rates = burn_rate_tph_per_bunker or {"B1": BURN_RATE_TPH/2, "B2": BURN_RATE_TPH/2}

    # Deep copy states so we don't mutate originals
    states = {name: BunkerState(
        name=name,
        total_mass_kg=s.total_mass_kg,
        avg_cv_mjkg=s.avg_cv_mjkg,
    ) for name, s in initial_states.items()}

    df = upcoming.sort_values("delivery_time").reset_index(drop=True)
    if len(df) == 0:
        return {n: pd.DataFrame() for n in states}

    prev_time = df["delivery_time"].iloc[0]

    for i, row in df.iterrows():
        t = row["delivery_time"]
        if pd.isna(t):
            continue

        dt_hours = (t - prev_time).total_seconds() / 3600
        if dt_hours > 0:
            for name, state in states.items():
                state.burn(t, burn_rates[name] * 1000 * dt_hours)
        prev_time = t

        # Routing decision
        target_bunker = routing.get(i) if routing else row.get("bunker")
        if target_bunker not in ("B1", "B2"):
            continue

        states[target_bunker].add_truck(
            t, row["net_kg"], row.get("cv_final", TARGET_CV_MJKG),
            ewc=str(row.get("ewc_best", "")),
        )

    return {name: state.history_df() for name, state in states.items()}


def compare_scenarios(
    initial_states: dict[str, BunkerState],
    upcoming: pd.DataFrame,
    routings: dict[str, dict],
) -> pd.DataFrame:
    """
    Compare multiple routing scenarios side by side.

    Returns a DataFrame with columns:
        scenario, bunker, end_mass_kg, end_cv_mjkg, max_drift, avg_drift
    """
    rows = []
    for scenario_name, routing in routings.items():
        forecasts = forecast_cv(initial_states, upcoming, routing)
        for bunker, hist in forecasts.items():
            if len(hist) == 0:
                continue
            cv_series = hist["avg_cv_mjkg"]
            rows.append({
                "scenario": scenario_name,
                "bunker": bunker,
                "end_mass_kg": float(hist["total_mass_kg"].iloc[-1]),
                "end_cv_mjkg": float(cv_series.iloc[-1]),
                "max_drift": float((cv_series - TARGET_CV_MJKG).abs().max()),
                "avg_drift": float((cv_series - TARGET_CV_MJKG).abs().mean()),
            })
    return pd.DataFrame(rows)
