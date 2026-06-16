"""
geometry.py — Bunker geometry extraction and per-scan volume estimation.

Pipeline:
  1. Aggregate floor map from multiple scans (min Z per cell)
  2. Build bunker masks from floor depth + bounding boxes
  3. Per-scan: compute surface map → waste depth → volume per bunker
  4. Report uncertainty based on coverage
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import griddata

from .config import (
    GRID_RES, X_MIN, X_MAX, Y_MIN, Y_MAX,
    MAX_WASTE_Z, DEEP_FLOOR_THRESHOLD, FULL_Z,
    BUNKER_1, BUNKER_2,
)
from .lidar_io import safe_load_scan


# =============================================================================
# Grid helpers
# =============================================================================
def get_grid_shape():
    """Return (nx, ny) grid dimensions based on config bounds."""
    nx = int(np.ceil((X_MAX - X_MIN) / GRID_RES))
    ny = int(np.ceil((Y_MAX - Y_MIN) / GRID_RES))
    return nx, ny


def bbox_to_mask(bbox: dict) -> np.ndarray:
    """Convert a bounding box dict to a boolean grid mask."""
    nx, ny = get_grid_shape()
    mask = np.zeros((nx, ny), dtype=bool)
    ix_min = max(0, int((bbox["x_min"] - X_MIN) / GRID_RES))
    ix_max = min(nx, int((bbox["x_max"] - X_MIN) / GRID_RES))
    iy_min = max(0, int((bbox["y_min"] - Y_MIN) / GRID_RES))
    iy_max = min(ny, int((bbox["y_max"] - Y_MIN) / GRID_RES))
    mask[ix_min:ix_max, iy_min:iy_max] = True
    return mask


# =============================================================================
# Floor map construction (one-time)
# =============================================================================
def build_floor_map(scan_paths: list[Path], n_samples: int = 100, verbose: bool = True) -> np.ndarray:
    """
    Aggregate the minimum Z observed in each (X,Y) cell across many scans.
    That minimum IS the bunker floor — waste only accumulates upward.
    """
    nx, ny = get_grid_shape()
    floor_map = np.full((nx, ny), np.inf)

    # Evenly sample scans across the dataset
    step = max(1, len(scan_paths) // n_samples)
    sampled = scan_paths[::step][:n_samples]

    for i, path in enumerate(sampled):
        pts = safe_load_scan(path)
        if pts is None:
            continue

        # Filter to analysis region
        mask = (
            (pts[:, 0] >= X_MIN) & (pts[:, 0] < X_MAX) &
            (pts[:, 1] >= Y_MIN) & (pts[:, 1] < Y_MAX)
        )
        pts = pts[mask]
        if len(pts) == 0:
            continue

        ix = ((pts[:, 0] - X_MIN) / GRID_RES).astype(int).clip(0, nx - 1)
        iy = ((pts[:, 1] - Y_MIN) / GRID_RES).astype(int).clip(0, ny - 1)
        np.minimum.at(floor_map, (ix, iy), pts[:, 2])

        if verbose and (i + 1) % 20 == 0:
            print(f"  Floor map: processed {i+1}/{len(sampled)} scans")

    floor_map = np.where(np.isinf(floor_map), np.nan, floor_map)
    return floor_map


# =============================================================================
# Bunker masks
# =============================================================================
def build_bunker_masks(floor_map: np.ndarray) -> dict[str, np.ndarray]:
    """
    Build per-bunker masks by intersecting bounding boxes with
    cells that have valid, deep floor data.
    """
    b1_grid = bbox_to_mask(BUNKER_1)
    b2_grid = bbox_to_mask(BUNKER_2)
    valid_floor = ~np.isnan(floor_map) & (floor_map < DEEP_FLOOR_THRESHOLD)

    return {
        "B1": b1_grid & valid_floor,
        "B2": b2_grid & valid_floor,
    }


# =============================================================================
# Per-scan surface map and volume
# =============================================================================
def compute_surface_map(points: np.ndarray, max_waste_z: float = MAX_WASTE_Z) -> np.ndarray:
    """
    Bin a point cloud into max-Z per cell, ignoring points above max_waste_z (walls).
    """
    nx, ny = get_grid_shape()
    surface = np.full((nx, ny), -np.inf)

    mask = (
        (points[:, 0] >= X_MIN) & (points[:, 0] < X_MAX) &
        (points[:, 1] >= Y_MIN) & (points[:, 1] < Y_MAX) &
        (points[:, 2] <= max_waste_z)  # exclude walls
    )
    pts = points[mask]
    ix = ((pts[:, 0] - X_MIN) / GRID_RES).astype(int).clip(0, nx - 1)
    iy = ((pts[:, 1] - Y_MIN) / GRID_RES).astype(int).clip(0, ny - 1)
    np.maximum.at(surface, (ix, iy), pts[:, 2])

    return np.where(np.isinf(surface), np.nan, surface)


def fill_missing_surface(surface_map: np.ndarray, bunker_mask: np.ndarray):
    """Interpolate NaN cells inside the bunker mask from nearest valid neighbors."""
    filled = surface_map.copy()
    observed = ~np.isnan(surface_map) & bunker_mask
    missing = np.isnan(surface_map) & bunker_mask

    if observed.sum() < 3 or missing.sum() == 0:
        return filled

    obs_coords = np.column_stack(np.where(observed))
    obs_values = surface_map[observed]
    missing_coords = np.column_stack(np.where(missing))

    interpolated = griddata(obs_coords, obs_values, missing_coords, method="nearest")
    for (i, j), v in zip(missing_coords, interpolated):
        filled[i, j] = v
    return filled


def compute_bunker_volume(
    points: np.ndarray,
    floor_map: np.ndarray,
    bunker_mask: np.ndarray,
    full_z: float = FULL_Z,
) -> dict:
    """
    Compute waste volume in a bunker for a single scan, with uncertainty.

    Returns:
        dict with keys:
            vol_observed_m3: conservative volume from directly observed cells
            vol_estimated_m3: best estimate with interpolation
            uncertainty_m3: spread between observed and estimated
            mean_height_m: mean waste depth above floor
            max_height_m: max waste depth
            coverage: fraction of bunker cells directly observed
            confidence: HIGH / MEDIUM / LOW
    """
    surface_raw = compute_surface_map(points)
    surface_filled = fill_missing_surface(surface_raw, bunker_mask)
    cell_area = GRID_RES ** 2

    # Observed-only (conservative)
    obs_mask = bunker_mask & ~np.isnan(surface_raw) & ~np.isnan(floor_map)
    obs_heights = np.clip(surface_raw[obs_mask] - floor_map[obs_mask], 0, full_z + 9)
    vol_observed = float(obs_heights.sum() * cell_area)

    # Interpolated (best estimate)
    interp_mask = bunker_mask & ~np.isnan(surface_filled) & ~np.isnan(floor_map)
    interp_heights = np.clip(surface_filled[interp_mask] - floor_map[interp_mask], 0, full_z + 9)
    vol_estimated = float(interp_heights.sum() * cell_area)

    coverage = float(obs_mask.sum() / max(1, bunker_mask.sum()))
    uncertainty = vol_estimated - vol_observed

    if coverage > 0.7:
        confidence = "HIGH"
    elif coverage > 0.5:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    return {
        "vol_observed_m3": vol_observed,
        "vol_estimated_m3": vol_estimated,
        "uncertainty_m3": float(uncertainty),
        "mean_height_m": float(interp_heights.mean()) if len(interp_heights) > 0 else 0.0,
        "max_height_m": float(interp_heights.max()) if len(interp_heights) > 0 else 0.0,
        "coverage": coverage,
        "confidence": confidence,
    }


def compute_all_bunker_volumes(
    points: np.ndarray,
    floor_map: np.ndarray,
    bunker_masks: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Compute volume for every bunker in one call."""
    return {
        name: compute_bunker_volume(points, floor_map, mask)
        for name, mask in bunker_masks.items()
    }
