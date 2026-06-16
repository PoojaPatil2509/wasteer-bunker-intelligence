"""
density_inverse.py — The core differentiator: solve for per-waste-type density
from data using multiple methods, then ensemble them.

THE INVERSE PROBLEM:
  Between two LiDAR scans at times t1 and t2:
    ΔV_bunker = Σ_i (m_in_i / ρ_i) - (m_burned / ρ_avg)

  Where:
    m_in_i      = mass of waste code i added between t1 and t2 (known from shipments)
    ρ_i         = density of waste code i (UNKNOWN, what we solve for)
    m_burned    = mass removed by incinerator between t1 and t2 (proxied from outflow)
    ρ_avg       = average bunker density (UNKNOWN, related to ρ_i)
    ΔV_bunker   = change in observed waste volume (known from LiDAR)

ENSEMBLE: We solve this 4 different ways and combine:
  1. NNLS (non-negative least squares) — no priors
  2. Bounded least squares — densities clamped to literature ranges
  3. Ridge regression — regularized toward prior midpoints
  4. Prior-only baseline

The MEDIAN of the ensemble is our best estimate.
The MAD-based SPREAD is our uncertainty band (robust to outliers).

Patched (v2):
  - Filter waste codes by mass contribution before solving (drops noise)
  - Clip solver outputs to physical bounds (30–1500 kg/m³)
  - Use Median Absolute Deviation instead of std (robust to outliers)
  - Codes with too little data get tagged PRIOR_ONLY and use PDF priors
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls, lsq_linear

from .config import WASTE_PRIORS, DEFAULT_DENSITY_KG_M3, BURN_RATE_TPH


# Physical bounds on density (any waste type, anywhere)
RHO_MIN_KG_M3 = 30.0    # very light packaging
RHO_MAX_KG_M3 = 1500.0  # heavy C&D mix


# =============================================================================
# Mass-balance equation builder
# =============================================================================
def build_inverse_system(
    volume_series: pd.DataFrame,
    shipments_df: pd.DataFrame,
    waste_codes: list[str],
    bunker_filter: str | None = None,
    avg_density_kg_m3: float = 350.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Set up the linear system A @ q = b where:
      q_i = 1/ρ_i (reciprocal density)
      A[k, i] = mass of code i added between scan k and k+1
      b[k]    = ΔV_k + (m_burned_k / ρ_avg)

    We solve for q, then invert: ρ_i = 1/q_i.
    """
    if bunker_filter is not None:
        ship = shipments_df[shipments_df["bunker"] == bunker_filter].copy()
    else:
        ship = shipments_df[~shipments_df["is_outflow"]].copy()

    out_df = shipments_df[shipments_df["is_outflow"]].copy()

    vol = volume_series.sort_values("time").reset_index(drop=True)
    if len(vol) < 2:
        raise ValueError("Need at least 2 volume samples for the inverse problem")

    n_intervals = len(vol) - 1
    n_codes = len(waste_codes)
    A = np.zeros((n_intervals, n_codes))
    b = np.zeros(n_intervals)
    q_avg = 1.0 / avg_density_kg_m3

    for k in range(n_intervals):
        t0 = vol["time"].iloc[k]
        t1 = vol["time"].iloc[k + 1]
        dV = vol["vol_estimated_m3"].iloc[k + 1] - vol["vol_estimated_m3"].iloc[k]

        mask = (ship["delivery_time"] > t0) & (ship["delivery_time"] <= t1)
        sub = ship[mask]
        for i, code in enumerate(waste_codes):
            A[k, i] = sub.loc[sub["ewc_best"] == code, "net_kg"].sum()

        out_mask = (out_df["delivery_time"] > t0) & (out_df["delivery_time"] <= t1)
        m_out = out_df.loc[out_mask, "abs_kg"].sum()
        dt_hours = (t1 - t0).total_seconds() / 3600
        if m_out > 0:
            m_burned = m_out / 0.29  # ash fraction
        else:
            m_burned = BURN_RATE_TPH * 1000 * dt_hours

        b[k] = dV + m_burned * q_avg

    return A, b, waste_codes


# =============================================================================
# Individual solvers
# =============================================================================
def solve_nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Non-negative least squares. Returns q (= 1/ρ)."""
    q, _ = nnls(A, b)
    return q


def solve_bounded(A: np.ndarray, b: np.ndarray, waste_codes: list[str]) -> np.ndarray:
    """Bounded least squares with per-code prior ranges."""
    n = len(waste_codes)
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    for i, code in enumerate(waste_codes):
        if code in WASTE_PRIORS:
            _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
            lb[i] = 1.0 / rho_hi
            ub[i] = 1.0 / rho_lo
        else:
            lb[i] = 1.0 / RHO_MAX_KG_M3
            ub[i] = 1.0 / RHO_MIN_KG_M3

    result = lsq_linear(A, b, bounds=(lb, ub), method="trf")
    return result.x


def solve_ridge(A: np.ndarray, b: np.ndarray, waste_codes: list[str],
                alpha: float = 1e6) -> np.ndarray:
    """Ridge regression toward PDF prior midpoints."""
    n = len(waste_codes)
    q_prior = np.zeros(n)
    for i, code in enumerate(waste_codes):
        if code in WASTE_PRIORS:
            _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
            q_prior[i] = 1.0 / ((rho_lo + rho_hi) / 2)
        else:
            q_prior[i] = 1.0 / DEFAULT_DENSITY_KG_M3

    AtA = A.T @ A
    Atb = A.T @ b
    q = np.linalg.solve(AtA + alpha * np.eye(n), Atb + alpha * q_prior)
    return np.clip(q, 1.0 / RHO_MAX_KG_M3, 1.0 / RHO_MIN_KG_M3)


def solve_prior_only(waste_codes: list[str]) -> np.ndarray:
    """PDF prior midpoints. Baseline used when data is too thin."""
    n = len(waste_codes)
    q = np.zeros(n)
    for i, code in enumerate(waste_codes):
        if code in WASTE_PRIORS:
            _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
            q[i] = 1.0 / ((rho_lo + rho_hi) / 2)
        else:
            q[i] = 1.0 / DEFAULT_DENSITY_KG_M3
    return q


# =============================================================================
# Robust ensemble statistics
# =============================================================================
def _robust_median(row, solver_cols):
    vals = [row[c] for c in solver_cols if pd.notna(row[c])]
    return np.median(vals) if vals else np.nan


def _robust_spread(row, solver_cols):
    """Median Absolute Deviation × 1.4826 (robust to one bad solver)."""
    vals = [row[c] for c in solver_cols if pd.notna(row[c])]
    if len(vals) < 2:
        return 0.0
    med = np.median(vals)
    mad = np.median([abs(v - med) for v in vals])
    return 1.4826 * mad


def _agreement(row):
    if pd.isna(row["rho_median"]) or row["rho_median"] <= 0:
        return "PRIOR_ONLY"
    rel = row["rho_std"] / max(row["rho_median"], 1)
    if rel < 0.15:
        return "HIGH"
    if rel < 0.30:
        return "MEDIUM"
    return "LOW"


def _plausibility(row):
    code = row["ewc_code"]
    if code not in WASTE_PRIORS:
        return "no_prior"
    _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
    rho = row["rho_median"]
    if pd.isna(rho):
        return "no_estimate"
    if rho_lo * 0.5 <= rho <= rho_hi * 1.5:
        return "plausible"
    return "implausible"


# =============================================================================
# THE ENSEMBLE — main entry point
# =============================================================================
def solve_density_ensemble(
    volume_series: pd.DataFrame,
    shipments_df: pd.DataFrame,
    waste_codes: list[str],
    bunker_filter: str | None = None,
    min_mass_fraction: float = 0.01,
) -> pd.DataFrame:
    """
    Run multiple solvers and combine via robust statistics.

    Codes with too little mass contribution (< min_mass_fraction of total)
    are tagged PRIOR_ONLY and use PDF priors. Solving for them with so
    little data signal would produce noise.
    """
    # === FILTER: keep only codes that contribute meaningful mass ===
    if bunker_filter is not None:
        ship_sub = shipments_df[
            (shipments_df["bunker"] == bunker_filter)
            & (~shipments_df["is_outflow"])
        ]
    else:
        ship_sub = shipments_df[~shipments_df["is_outflow"]]

    total_mass = ship_sub["net_kg"].sum()
    if total_mass <= 0:
        significant_codes = []
    else:
        mass_per_code = ship_sub.groupby("ewc_best")["net_kg"].sum()
        significant_codes = mass_per_code[
            mass_per_code / total_mass >= min_mass_fraction
        ].index.tolist()
        # Keep only those that are in the input waste_codes list
        significant_codes = [c for c in significant_codes if c in waste_codes]

    low_data_codes = [c for c in waste_codes if c not in significant_codes]

    print(f"    Significant codes (≥{min_mass_fraction*100:.0f}% mass each): {len(significant_codes)}")
    print(f"    Low-data codes (using priors only):                {len(low_data_codes)}")

    # === SOLVE INVERSE PROBLEM ONLY FOR SIGNIFICANT CODES ===
    Q_MIN = 1.0 / RHO_MAX_KG_M3
    Q_MAX = 1.0 / RHO_MIN_KG_M3

    has_data = bool(significant_codes)
    if has_data:
        try:
            A, b, codes = build_inverse_system(
                volume_series, shipments_df, significant_codes, bunker_filter,
            )
        except Exception as e:
            print(f"    ⚠️  Could not build inverse system ({e})")
            codes = significant_codes
            has_data = False

    results: dict = {}

    def per_code_clip(q_vec, codes):
        """Clip each q_i to within 0.5x–2x of its PDF prior range."""
        out = q_vec.copy()
        for i, code in enumerate(codes):
            if code in WASTE_PRIORS:
                _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
                # Allow some flexibility around the prior (50%–200%)
                q_hi = 1.0 / (rho_lo * 0.5)
                q_lo = 1.0 / (rho_hi * 2.0)
                out[i] = np.clip(q_vec[i], q_lo, q_hi)
            else:
                out[i] = np.clip(q_vec[i], Q_MIN, Q_MAX)
        return out

    if has_data:
        codes_list = significant_codes
        results["ewc_code"] = codes_list

        try:
            q = per_code_clip(solve_nnls(A, b), codes_list)
            results["rho_nnls"] = [1.0 / qi for qi in q]
        except Exception:
            results["rho_nnls"] = [np.nan] * len(codes_list)

        try:
            q = per_code_clip(solve_bounded(A, b, codes_list), codes_list)
            results["rho_bounded"] = [1.0 / qi for qi in q]
        except Exception:
            results["rho_bounded"] = [np.nan] * len(codes_list)

        try:
            q = per_code_clip(solve_ridge(A, b, codes_list), codes_list)
            results["rho_ridge"] = [1.0 / qi for qi in q]
        except Exception:
            results["rho_ridge"] = [np.nan] * len(codes_list)

        q_prior = solve_prior_only(codes_list)
        results["rho_prior"] = [1.0 / qi for qi in q_prior]

        df = pd.DataFrame(results)

        solver_cols = [c for c in df.columns if c.startswith("rho_")]
        df["rho_median"] = df.apply(lambda r: _robust_median(r, solver_cols), axis=1)
        df["rho_std"]    = df.apply(lambda r: _robust_spread(r, solver_cols), axis=1)
        df["rho_agreement"] = df.apply(_agreement, axis=1)
        df["plausibility"]  = df.apply(_plausibility, axis=1)
    else:
        df = pd.DataFrame(columns=[
            "ewc_code", "rho_nnls", "rho_bounded", "rho_ridge",
            "rho_prior", "rho_median", "rho_std", "rho_agreement", "plausibility",
        ])

    # === APPEND LOW-DATA CODES WITH PRIORS ===
    prior_rows = []
    for code in low_data_codes:
        if code in WASTE_PRIORS:
            _, rho_lo, rho_hi, _ = WASTE_PRIORS[code]
            rho_mid = (rho_lo + rho_hi) / 2
            prior_rows.append({
                "ewc_code": code,
                "rho_nnls": np.nan, "rho_bounded": np.nan, "rho_ridge": np.nan,
                "rho_prior": rho_mid,
                "rho_median": rho_mid,
                "rho_std": (rho_hi - rho_lo) / 2,
                "rho_agreement": "PRIOR_ONLY",
                "plausibility": "prior",
            })
        else:
            prior_rows.append({
                "ewc_code": code,
                "rho_nnls": np.nan, "rho_bounded": np.nan, "rho_ridge": np.nan,
                "rho_prior": DEFAULT_DENSITY_KG_M3,
                "rho_median": DEFAULT_DENSITY_KG_M3,
                "rho_std": 100.0,
                "rho_agreement": "PRIOR_ONLY",
                "plausibility": "no_prior",
            })
    if prior_rows:
        df = pd.concat([df, pd.DataFrame(prior_rows)], ignore_index=True)

    return df


# =============================================================================
# Compression model (density increases over time)
# =============================================================================
def compression_factor(age_hours: float, tau_hours: float = 48.0, max_boost: float = 1.3) -> float:
    """
    Density compression with age:
      ρ(t) = ρ_fresh * (1 + (max_boost-1) * (1 - exp(-t/tau)))

    Fresh waste compresses up to `max_boost` × initial density asymptotically
    with time constant `tau_hours`. Default: 30% boost over ~48 hours.
    """
    return 1.0 + (max_boost - 1.0) * (1.0 - np.exp(-age_hours / tau_hours))