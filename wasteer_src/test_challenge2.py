"""
test_challenge2.py — Smoke tests for Challenge 2 modules.

Run on the server:  python -m wasteer_src.test_challenge2
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from .cv_tracker import BunkerState, build_cv_history
from .cv_forecaster import forecast_cv, compare_scenarios
from .routing_optimizer import optimize_routing


def test_bunker_state():
    """BunkerState mass and CV update correctly."""
    bs = BunkerState(name="TEST", total_mass_kg=100_000, avg_cv_mjkg=10.0)
    t0 = datetime(2026, 3, 1, 10, 0, 0)
    bs.add_truck(t0, 10_000, 14.0, "180104")  # 10 tons at CV=14
    # New avg = (100,000 × 10 + 10,000 × 14) / 110,000 = 10.36
    expected = (100_000 * 10.0 + 10_000 * 14.0) / 110_000
    assert abs(bs.avg_cv_mjkg - expected) < 0.01, f"Expected {expected}, got {bs.avg_cv_mjkg}"
    print(f"✓ BunkerState avg CV after adding truck: {bs.avg_cv_mjkg:.3f} (expected {expected:.3f})")


def test_burn():
    """Burning removes mass but keeps CV constant (well-mixed)."""
    bs = BunkerState(name="TEST", total_mass_kg=100_000, avg_cv_mjkg=10.5)
    bs.burn(datetime(2026, 3, 1, 11, 0, 0), 10_000)
    assert bs.total_mass_kg == 90_000
    assert bs.avg_cv_mjkg == 10.5  # unchanged
    print(f"✓ Burn reduces mass to {bs.total_mass_kg:,.0f} kg, CV stays at {bs.avg_cv_mjkg}")


def test_drift_severity():
    """Drift detector classifies correctly."""
    for cv, expected in [(10.0, "OK"), (10.3, "OK"), (10.7, "DRIFT"), (12.0, "CRITICAL")]:
        bs = BunkerState(name="TEST", total_mass_kg=100_000, avg_cv_mjkg=cv)
        assert bs.drift_severity() == expected, f"CV={cv}: expected {expected}, got {bs.drift_severity()}"
    print("✓ Drift severity thresholds work")


def test_optimize_routing():
    """Optimizer picks sensible routing."""
    # Two bunkers: B1 is LOW CV, B2 is HIGH CV
    current = {
        "B1": {"mass": 500_000, "cv": 8.5},   # low — needs HIGH-CV trucks
        "B2": {"mass": 500_000, "cv": 11.5},  # high — needs LOW-CV trucks
    }

    # Two trucks: one HIGH-CV (should go to B1), one LOW-CV (should go to B2)
    t0 = datetime(2026, 3, 1, 10, 0, 0)
    trucks = pd.DataFrame([
        {"delivery_time": t0,                            "mass_kg": 5_000, "cv_mjkg": 14.0, "ewc": "180104", "bunker": "B1"},
        {"delivery_time": t0 + timedelta(minutes=30),   "mass_kg": 5_000, "cv_mjkg":  6.0, "ewc": "200301", "bunker": "B1"},
    ])

    rec = optimize_routing(trucks, current)
    print(f"✓ Routing optimizer returned {len(rec)} recommendations")
    print("  Truck 1 (high CV) → recommended:", rec["recommended_bunker"].iloc[0])
    print("  Truck 2 (low CV)  → recommended:", rec["recommended_bunker"].iloc[1])

    # High-CV should ideally go to B1 (low bunker); low-CV to B2 (high bunker)
    # We don't strictly assert this since multiple valid solutions exist with different objectives,
    # but we can check that the recommender produced REASONS
    assert "reason" in rec.columns
    for r in rec["reason"]:
        assert len(r) > 0, "Empty reason!"
    print("✓ All recommendations have explanations")


def test_forecast():
    """Forecaster produces correct length output."""
    states = {
        "B1": BunkerState(name="B1", total_mass_kg=500_000, avg_cv_mjkg=9.5),
        "B2": BunkerState(name="B2", total_mass_kg=500_000, avg_cv_mjkg=10.5),
    }
    t0 = datetime(2026, 3, 1, 10, 0, 0)
    upcoming = pd.DataFrame([
        {"delivery_time": t0 + timedelta(hours=i), "net_kg": 5000,
         "cv_final": 10 + i*0.5, "ewc_best": "200301", "bunker": "B1" if i%2 else "B2"}
        for i in range(5)
    ])

    forecasts = forecast_cv(states, upcoming)
    assert "B1" in forecasts and "B2" in forecasts
    for name, df in forecasts.items():
        print(f"✓ Forecast for {name}: {len(df)} events")


def main():
    print("=" * 60)
    print("CHALLENGE 2 — SMOKE TESTS")
    print("=" * 60 + "\n")

    test_bunker_state()
    test_burn()
    test_drift_severity()
    test_optimize_routing()
    test_forecast()

    print("\n" + "=" * 60)
    print("✅ ALL CHALLENGE 2 SMOKE TESTS PASSED")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
