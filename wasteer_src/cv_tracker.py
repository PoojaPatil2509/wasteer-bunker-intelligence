"""
cv_tracker.py — Running mass-weighted Calorific Value tracker per bunker.

The bunker's average CV is the mass-weighted mean of all waste it contains:
    avg_CV = Σ (mᵢ × CVᵢ) / Σ mᵢ

When a new truck adds mass m with CV c:
    new_total_mass = old_total_mass + m
    new_avg_CV = (old_total_mass × old_avg_CV + m × c) / new_total_mass

When the incinerator burns mass m (well-mixed assumption):
    total_mass decreases by m
    avg_CV stays the same (assuming uniform mix)
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from .config import TARGET_CV_MJKG, TARGET_CV_TOLERANCE, BURN_RATE_TPH


@dataclass
class BunkerState:
    """Live state of one bunker: mass, CV, history."""
    name: str
    total_mass_kg: float = 0.0
    avg_cv_mjkg: float = TARGET_CV_MJKG
    history: list[dict] = field(default_factory=list)
    initial_mass_kg: float = 0.0
    initial_cv_mjkg: float = TARGET_CV_MJKG

    def add_truck(self, time, mass_kg: float, cv_mjkg: float, ewc: str = ""):
        """Process an incoming truck delivery."""
        if mass_kg <= 0 or pd.isna(cv_mjkg):
            return
        new_total = self.total_mass_kg + mass_kg
        new_cv = (self.total_mass_kg * self.avg_cv_mjkg + mass_kg * cv_mjkg) / new_total
        self.total_mass_kg = new_total
        self.avg_cv_mjkg = new_cv
        self.history.append({
            "time": time,
            "event": "add",
            "ewc": ewc,
            "mass_kg": mass_kg,
            "truck_cv": cv_mjkg,
            "total_mass_kg": self.total_mass_kg,
            "avg_cv_mjkg": self.avg_cv_mjkg,
        })

    def burn(self, time, mass_kg: float):
        """Process incinerator outflow (well-mixed assumption: CV unchanged)."""
        if mass_kg <= 0:
            return
        actual = min(mass_kg, self.total_mass_kg)
        self.total_mass_kg -= actual
        self.history.append({
            "time": time,
            "event": "burn",
            "ewc": "",
            "mass_kg": -actual,
            "truck_cv": None,
            "total_mass_kg": self.total_mass_kg,
            "avg_cv_mjkg": self.avg_cv_mjkg,
        })

    def drift_severity(self) -> str:
        """How far is CV from target?"""
        gap = abs(self.avg_cv_mjkg - TARGET_CV_MJKG)
        if gap <= TARGET_CV_TOLERANCE:
            return "OK"
        if gap <= 2 * TARGET_CV_TOLERANCE:
            return "DRIFT"
        return "CRITICAL"

    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)


def build_cv_history(
    shipments: pd.DataFrame,
    initial_mass_per_bunker: dict[str, float] | None = None,
    initial_cv: float = TARGET_CV_MJKG,
    burn_rate_tph_per_bunker: dict[str, float] | None = None,
) -> dict[str, BunkerState]:
    """
    Replay the entire shipment log to reconstruct CV history per bunker.

    Args:
        shipments: cleaned shipments df with bunker, delivery_time, net_kg, cv_final
        initial_mass_per_bunker: starting mass per bunker (default: 100 tons each)
        initial_cv: starting CV (default: 10 MJ/kg as the brief specifies)
        burn_rate_tph_per_bunker: per-bunker burn rate (default: split 50/50)

    Returns:
        dict mapping "B1"/"B2" to BunkerState with full history
    """
    initial_mass = initial_mass_per_bunker or {"B1": 100_000, "B2": 100_000}
    burn_rates = burn_rate_tph_per_bunker or {"B1": BURN_RATE_TPH / 2, "B2": BURN_RATE_TPH / 2}

    states = {
        name: BunkerState(name=name, total_mass_kg=initial_mass[name],
                          avg_cv_mjkg=initial_cv, initial_mass_kg=initial_mass[name],
                          initial_cv_mjkg=initial_cv)
        for name in ["B1", "B2"]
    }

    # Sort by delivery time
    df = shipments.sort_values("delivery_time").reset_index(drop=True)

    # Track elapsed time for burn-rate integration
    prev_time = df["delivery_time"].iloc[0]

    for _, row in df.iterrows():
        t = row["delivery_time"]
        if pd.isna(t):
            continue

        # Apply burn since last event (continuous incineration)
        dt_hours = (t - prev_time).total_seconds() / 3600
        if dt_hours > 0:
            for name, state in states.items():
                state.burn(t, burn_rates[name] * 1000 * dt_hours)
        prev_time = t

        # Process the truck event
        bunker = row.get("bunker")
        if bunker in ("B1", "B2"):
            if row["is_outflow"]:
                # Ash haul-out: subtract from bunker (rare; usually general OUT)
                states[bunker].burn(t, abs(row["net_kg"]))
            else:
                states[bunker].add_truck(
                    t, row["net_kg"], row.get("cv_final", initial_cv),
                    ewc=str(row.get("ewc_best", "")),
                )

    return states
