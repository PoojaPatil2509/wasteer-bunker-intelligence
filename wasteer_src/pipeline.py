"""
pipeline.py — End-to-end Challenge 1 pipeline.

Run this as a script for a full demo:
    python -m wasteer_src.pipeline

Or import individual functions for fine-grained control.

Patched (v2):
  - Reference scan = highest-coverage scan from recent days (not just latest)
  - Cleaner reporting of which scan was used per bunker
"""
import pickle
from pathlib import Path
import pandas as pd

from .config import LIDAR_ROOT, OUTPUT_DIR
from .lidar_io import list_all_scans, safe_load_scan, parse_scan_timestamp
from .geometry import (
    build_floor_map, build_bunker_masks, compute_all_bunker_volumes,
)
from .shipments import (
    load_shipments, cumulative_inflow_by_ewc, estimate_burn_rate,
)
from .density_inverse import solve_density_ensemble
from .capacity import full_capacity_report, format_report_text


CACHE_DIR = OUTPUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Build (cache-friendly)
# =============================================================================
def build_floor_map_cached(force_rebuild: bool = False, n_samples: int = 100):
    """Build the floor map once and cache; rebuild if forced."""
    cache_path = CACHE_DIR / "floor_map.pkl"
    if cache_path.exists() and not force_rebuild:
        print(f"Loading cached floor map from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"Building floor map from scans ({n_samples} samples)...")
    scan_paths = list_all_scans(LIDAR_ROOT)
    floor_map = build_floor_map(scan_paths, n_samples=n_samples)
    with open(cache_path, "wb") as f:
        pickle.dump(floor_map, f)
    print(f"Cached to {cache_path}")
    return floor_map


# =============================================================================
# Per-scan volume time series
# =============================================================================
def build_volume_time_series(
    floor_map,
    bunker_masks: dict,
    n_scans: int = 50,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Compute volume for many scans across the dataset.
    Returns dict {bunker_name: DataFrame[time, vol_estimated_m3, ...]}
    """
    scan_paths = list_all_scans(LIDAR_ROOT)
    step = max(1, len(scan_paths) // n_scans)
    sampled = scan_paths[::step][:n_scans]

    rows = {name: [] for name in bunker_masks.keys()}

    for i, path in enumerate(sampled):
        pts = safe_load_scan(path)
        if pts is None:
            continue
        ts = parse_scan_timestamp(path)
        vols = compute_all_bunker_volumes(pts, floor_map, bunker_masks)
        for name, v in vols.items():
            rows[name].append({"time": ts, **v})

        if verbose and (i + 1) % 10 == 0:
            print(f"  Volume series: {i+1}/{len(sampled)} scans")

    return {name: pd.DataFrame(rs).sort_values("time").reset_index(drop=True)
            for name, rs in rows.items()}


# =============================================================================
# Reference scan selection
# =============================================================================
def pick_reference_scan(df: pd.DataFrame, recent_n: int = 10) -> dict:
    """
    From the last `recent_n` scans, pick the one with the HIGHEST coverage.
    This gives the most trustworthy "current state" snapshot, instead of
    blindly using the last scan (which might happen to be poorly observed).
    """
    if len(df) == 0:
        raise ValueError("Empty volume series — cannot pick reference scan")

    recent = df.tail(recent_n)
    best_idx = recent["coverage"].idxmax()
    return recent.loc[best_idx].to_dict()


# =============================================================================
# Main pipeline
# =============================================================================
def run_challenge_1(
    n_floor_samples: int = 100,
    n_volume_samples: int = 50,
    force_rebuild_floor: bool = False,
) -> dict:
    """
    Complete Challenge 1 pipeline. Returns a dict with all intermediate and
    final products.
    """
    print("\n" + "=" * 70)
    print("STEP 1/5: Load shipments & estimate burn rate")
    print("=" * 70)
    ship = load_shipments()
    print(f"  Loaded {len(ship)} shipment records")
    burn = estimate_burn_rate(ship)
    print(f"  Period: {burn['period_start']} → {burn['period_end']}")
    print(f"  Burn rate: {burn['burn_rate_tph']:.1f} t/h, ash fraction {burn['ash_fraction']*100:.1f}%")

    print("\n" + "=" * 70)
    print("STEP 2/5: Build floor map (cached)")
    print("=" * 70)
    floor_map = build_floor_map_cached(force_rebuild=force_rebuild_floor, n_samples=n_floor_samples)
    bunker_masks = build_bunker_masks(floor_map)
    for name, m in bunker_masks.items():
        print(f"  {name}: {m.sum()} cells")

    print("\n" + "=" * 70)
    print("STEP 3/5: Compute volume time series")
    print("=" * 70)
    volume_series = build_volume_time_series(floor_map, bunker_masks, n_scans=n_volume_samples)
    for name, df in volume_series.items():
        avg_cov = df["coverage"].mean()
        print(f"  {name}: {len(df)} time points, "
              f"vol range {df['vol_estimated_m3'].min():.0f} → {df['vol_estimated_m3'].max():.0f} m³, "
              f"avg coverage {avg_cov*100:.0f}%")

    print("\n" + "=" * 70)
    print("STEP 4/5: Solve density inverse problem (ensemble)")
    print("=" * 70)
    waste_codes = sorted(ship[~ship["is_outflow"]]["ewc_best"].dropna().unique().tolist())
    print(f"  Total waste codes in data: {len(waste_codes)}")

    densities = {}
    for name in ["B1", "B2"]:
        print(f"\n  --- Solving for {name} ---")
        vs = volume_series[name]
        dens = solve_density_ensemble(vs, ship, waste_codes, bunker_filter=name)
        densities[name] = dens
        print(f"\n  {name} ensemble densities (median ± spread):")
        for _, row in dens.iterrows():
            std_str = f"{row['rho_std']:5.0f}" if pd.notna(row['rho_std']) else "  n/a"
            rho_str = f"{row['rho_median']:6.0f}" if pd.notna(row['rho_median']) else "   n/a"
            print(f"    {row['ewc_code']}:  ρ = {rho_str} ± {std_str} kg/m³  "
                  f"({row['rho_agreement']:<11}, {row['plausibility']})")

    print("\n" + "=" * 70)
    print("STEP 5/5: Generate final capacity report")
    print("=" * 70)

    # Pick the HIGHEST-COVERAGE recent scan per bunker (not just the last)
    latest_volumes = {
        name: pick_reference_scan(df)
        for name, df in volume_series.items()
    }
    print(f"\n  Reference scans selected (best coverage in recent window):")
    for name, v in latest_volumes.items():
        print(f"    {name}: {v['time']}  (coverage {v['coverage']*100:.0f}%, "
              f"vol = {v['vol_estimated_m3']:.0f} m³)")

    # Use each bunker's OWN density estimates for its capacity report
    from .capacity import remaining_volume_per_bunker, remaining_mass_per_waste_type
    remaining = remaining_volume_per_bunker(latest_volumes)
    report = {}
    for name, vol_info in remaining.items():
        per_type = remaining_mass_per_waste_type(
            vol_info["lidar_remaining_m3"],
            densities[name],  # ← bunker-specific density
            confidence=vol_info["confidence"],
        )
        report[name] = {**vol_info, "per_waste_type_kg": per_type}

    return {
        "shipments": ship,
        "burn_rate": burn,
        "floor_map": floor_map,
        "bunker_masks": bunker_masks,
        "volume_series": volume_series,
        "densities": densities,
        "latest_volumes": latest_volumes,
        "report": report,
    }


def main():
    out = run_challenge_1()
    print(format_report_text(out["report"]))


if __name__ == "__main__":
    main()