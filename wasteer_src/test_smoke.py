"""
test_smoke.py — Verify modules import and basic logic works WITHOUT real data.

Run on the server:  python -m wasteer_src.test_smoke
"""
import numpy as np
import pandas as pd

from .config import (
    BUNKER_1, BUNKER_2, B1_LIDAR_GEOM, B2_LIDAR_GEOM,
    WASTE_PRIORS, GRID_RES, X_MIN, X_MAX, Y_MIN, Y_MAX,
)
from .geometry import bbox_to_mask, get_grid_shape, compute_surface_map
from .density_inverse import (
    solve_nnls, solve_bounded, solve_ridge, solve_prior_only,
    compression_factor,
)
from .capacity import remaining_mass_per_waste_type


def test_grid_dimensions():
    """Grid should match config bounds."""
    nx, ny = get_grid_shape()
    expected_nx = int(np.ceil((X_MAX - X_MIN) / GRID_RES))
    expected_ny = int(np.ceil((Y_MAX - Y_MIN) / GRID_RES))
    assert nx == expected_nx, f"nx mismatch: {nx} vs {expected_nx}"
    assert ny == expected_ny, f"ny mismatch: {ny} vs {expected_ny}"
    print(f"✓ grid dimensions: {nx} × {ny}")


def test_bunker_masks():
    """Masks should be non-empty and not overlap."""
    m1 = bbox_to_mask(BUNKER_1)
    m2 = bbox_to_mask(BUNKER_2)
    assert m1.sum() > 0, "Bunker 1 mask is empty"
    assert m2.sum() > 0, "Bunker 2 mask is empty"
    assert (m1 & m2).sum() == 0, "Bunker masks overlap"
    print(f"✓ bunker masks: B1 has {m1.sum()} cells, B2 has {m2.sum()} cells, no overlap")


def test_surface_map_synthetic():
    """Surface map should work on a synthetic point cloud."""
    # Synthetic: 1000 points scattered in the analysis region
    rng = np.random.default_rng(42)
    n = 1000
    pts = np.column_stack([
        rng.uniform(X_MIN, X_MAX, n),
        rng.uniform(Y_MIN, Y_MAX, n),
        rng.uniform(-8, 2, n),  # waste heights
    ])
    surface = compute_surface_map(pts)
    assert surface.shape == get_grid_shape()
    assert (~np.isnan(surface)).sum() > 0, "Surface map is all NaN"
    print(f"✓ surface map computed on synthetic data: {(~np.isnan(surface)).sum()} cells filled")


def test_density_solvers():
    """Density solvers should run without crashing."""
    codes = list(WASTE_PRIORS.keys())[:5]
    # Synthetic A, b system
    n_intervals = 10
    n_codes = len(codes)
    rng = np.random.default_rng(0)
    A = np.abs(rng.normal(1000, 200, (n_intervals, n_codes)))  # positive masses
    true_q = np.array([1.0 / ((p[1]+p[2])/2) for p in WASTE_PRIORS.values()][:n_codes])
    b = A @ true_q + rng.normal(0, 0.5, n_intervals)

    q_nnls = solve_nnls(A, b)
    q_bounded = solve_bounded(A, b, codes)
    q_ridge = solve_ridge(A, b, codes)
    q_prior = solve_prior_only(codes)

    rho_nnls = [1/max(q, 1e-9) for q in q_nnls]
    rho_bounded = [1/q for q in q_bounded]
    rho_ridge = [1/q for q in q_ridge]
    rho_prior = [1/q for q in q_prior]

    print(f"✓ density solvers all returned values")
    print(f"  NNLS:    {[f'{r:.0f}' for r in rho_nnls]}")
    print(f"  Bounded: {[f'{r:.0f}' for r in rho_bounded]}")
    print(f"  Ridge:   {[f'{r:.0f}' for r in rho_ridge]}")
    print(f"  Prior:   {[f'{r:.0f}' for r in rho_prior]}")


def test_compression_factor():
    """Compression should monotonically increase with age."""
    ages = [0, 12, 24, 48, 168]
    factors = [compression_factor(a) for a in ages]
    assert all(factors[i] <= factors[i+1] for i in range(len(factors)-1)), \
        "compression not monotonic"
    print(f"✓ compression factors (0h → 7d): {[f'{f:.2f}' for f in factors]}")


def test_remaining_mass_per_type():
    """Per-type kg report should be valid."""
    # Synthetic density frame
    codes = list(WASTE_PRIORS.keys())[:5]
    df = pd.DataFrame({
        "ewc_code": codes,
        "rho_median": [350, 300, 100, 400, 80],
        "rho_std": [50, 40, 20, 60, 15],
        "rho_agreement": ["HIGH"]*5,
    })
    result = remaining_mass_per_waste_type(1000.0, df)
    assert "max_kg_if_only_this_code" in result.columns
    assert (result["max_kg_if_only_this_code"] > 0).all()
    print(f"✓ remaining mass per type computed: {len(result)} codes")
    print(result[["ewc_code", "max_kg_low", "max_kg_if_only_this_code", "max_kg_high"]].to_string(index=False))


def main():
    print("\n" + "=" * 60)
    print("WASTEER PIPELINE — SMOKE TESTS")
    print("=" * 60 + "\n")
    test_grid_dimensions()
    test_bunker_masks()
    test_surface_map_synthetic()
    test_density_solvers()
    test_compression_factor()
    test_remaining_mass_per_type()
    print("\n" + "=" * 60)
    print("✅ ALL SMOKE TESTS PASSED")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
