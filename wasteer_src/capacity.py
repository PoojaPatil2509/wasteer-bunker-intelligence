"""
capacity.py — Final remaining-capacity calculation per bunker, per waste type.

This is the FINAL ANSWER to Challenge 1's Problem 1:
  "How many kg of each waste type can still fit?"

It combines:
  - Per-scan volume from geometry.py (with uncertainty)
  - Per-waste-type density from density_inverse.py (ensemble result)
  - Blueprint constants for honest reporting of LiDAR's limited visibility

Patched (v2):
  - Clip rho_std to never exceed rho_median (prevents absurd kg bounds)
  - Robust formatting of the per-type table
"""
import numpy as np
import pandas as pd

from .config import (
    B1_LIDAR_GEOM, B2_LIDAR_GEOM,
    BLUEPRINT_OPERATIONAL_VOLUME_M3,
    LIDAR_FOOTPRINT_COVERAGE, LIDAR_DEPTH_COVERAGE,
    WASTE_PRIORS, DEFAULT_DENSITY_KG_M3,
)


def remaining_volume_per_bunker(volumes: dict[str, dict]) -> dict[str, dict]:
    """
    For each bunker, compute remaining volume.
    Includes both LiDAR-observed reality and blueprint-anchored ceiling.
    """
    geoms = {"B1": B1_LIDAR_GEOM, "B2": B2_LIDAR_GEOM}
    out = {}
    for name, vol in volumes.items():
        lidar_capacity = geoms[name]["total_capacity_m3"]
        # Blueprint-anchored capacity: share proportional to footprint
        blueprint_share = (geoms[name]["footprint_area_m2"]
                           / (B1_LIDAR_GEOM["footprint_area_m2"] + B2_LIDAR_GEOM["footprint_area_m2"]))
        blueprint_capacity = BLUEPRINT_OPERATIONAL_VOLUME_M3 * blueprint_share

        remaining_lidar = lidar_capacity - vol["vol_estimated_m3"]
        remaining_blueprint = blueprint_capacity - vol["vol_estimated_m3"]

        out[name] = {
            "current_vol_m3": vol["vol_estimated_m3"],
            "uncertainty_m3": vol["uncertainty_m3"],
            "lidar_capacity_m3": lidar_capacity,
            "lidar_remaining_m3": max(0.0, remaining_lidar),
            "blueprint_capacity_m3": blueprint_capacity,
            "blueprint_remaining_m3": max(0.0, remaining_blueprint),
            "fill_pct_lidar": 100 * vol["vol_estimated_m3"] / lidar_capacity,
            "fill_pct_blueprint": 100 * vol["vol_estimated_m3"] / blueprint_capacity,
            "confidence": vol["confidence"],
            "coverage": vol["coverage"],
        }
    return out


def remaining_mass_per_waste_type(
    volume_remaining_m3: float,
    densities_df: pd.DataFrame,
    confidence: str = "MEDIUM",
) -> pd.DataFrame:
    """
    Given remaining volume and density per waste type, compute:
        max_kg = volume × density   (if filled with ONLY this code)

    Uses CLIPPED std to prevent absurd low/high bounds. The total remaining is
    bounded — you can't fill the whole bunker with each code at once. We
    report this as a "trade-off frontier."
    """
    df = densities_df[["ewc_code", "rho_median", "rho_std", "rho_agreement"]].copy()

    # CLIP std to never exceed median (physical sanity).
    # Without this, a broken std of 500M would make kg_high meaningless.
    rho_std_clipped = df["rho_std"].clip(upper=df["rho_median"])

    df["max_kg_if_only_this_code"] = (volume_remaining_m3 * df["rho_median"]).round(0)
    df["max_kg_low"]  = (volume_remaining_m3 * (df["rho_median"] - rho_std_clipped).clip(lower=10)).round(0)
    df["max_kg_high"] = (volume_remaining_m3 * (df["rho_median"] + rho_std_clipped)).round(0)
    df["overall_confidence"] = confidence

    # Add CV for downstream use in Challenge 2
    df["cv_mjkg"] = df["ewc_code"].map({k: v[0] for k, v in WASTE_PRIORS.items()})

    return df.sort_values("max_kg_if_only_this_code", ascending=False).reset_index(drop=True)


def full_capacity_report(
    volumes: dict[str, dict],
    densities_df: pd.DataFrame,
) -> dict:
    """
    Generate the full Challenge-1 answer:
        For each bunker:
            - Current volume + uncertainty
            - Remaining volume (LiDAR-observed + blueprint-anchored)
            - Per-waste-type remaining kg
            - Confidence level
    """
    remaining = remaining_volume_per_bunker(volumes)
    full_report = {}
    for name, vol_info in remaining.items():
        per_type = remaining_mass_per_waste_type(
            vol_info["lidar_remaining_m3"],
            densities_df,
            confidence=vol_info["confidence"],
        )
        full_report[name] = {
            **vol_info,
            "per_waste_type_kg": per_type,
        }
    return full_report


# =============================================================================
# Pretty printing helpers
# =============================================================================
def _fmt_kg(x) -> str:
    """Format a kg value with thousands-separator, or em-dash if missing."""
    if pd.isna(x):
        return f"{'—':>13}"
    return f"{int(x):>13,}"


def _fmt_cv(x) -> str:
    """Format a CV value, em-dash if missing."""
    return f"{x:>10.1f}" if pd.notna(x) else f"{'—':>10}"


def format_report_text(report: dict) -> str:
    """Pretty-print the full report as a readable text block."""
    lines = ["", "=" * 88, "CHALLENGE 1 — REMAINING CAPACITY REPORT", "=" * 88]

    for name, info in report.items():
        lines.append(f"\n--- {name} ---")
        lines.append(f"  Current volume:      {info['current_vol_m3']:7.1f} m³  ±{info['uncertainty_m3']/2:.0f}")
        lines.append(f"  LiDAR capacity:      {info['lidar_capacity_m3']:7.1f} m³")
        lines.append(f"  LiDAR fill %:        {info['fill_pct_lidar']:7.1f}%")
        lines.append(f"  LiDAR remaining:     {info['lidar_remaining_m3']:7.1f} m³")
        lines.append(f"  Blueprint capacity:  {info['blueprint_capacity_m3']:7.1f} m³  (structural max from drawings)")
        lines.append(f"  Blueprint remaining: {info['blueprint_remaining_m3']:7.1f} m³")
        lines.append(f"  Confidence: {info['confidence']}  (LiDAR coverage: {info['coverage']*100:.0f}%)")
        lines.append("")
        lines.append("  REMAINING MASS PER WASTE TYPE (if filled with ONLY that code):")
        lines.append(f"  {'EWC':<8}{'kg_low':>13}{'kg_best':>13}{'kg_high':>13}  {'CV(MJ/kg)':>10}  {'agreement':>14}")
        lines.append(f"  {'-'*8}{'-'*13}{'-'*13}{'-'*13}  {'-'*10}  {'-'*14}")

        per = info["per_waste_type_kg"]
        for _, row in per.iterrows():
            lines.append(
                f"  {row['ewc_code']:<8}"
                f"{_fmt_kg(row['max_kg_low'])}"
                f"{_fmt_kg(row['max_kg_if_only_this_code'])}"
                f"{_fmt_kg(row['max_kg_high'])}  "
                f"{_fmt_cv(row['cv_mjkg'])}  "
                f"{row['rho_agreement']:>14}"
            )

    lines.append("")
    lines.append("=" * 88)
    lines.append("Note: LiDAR sees only ~70% of bunker footprint and ~42% of structural depth.")
    lines.append("Blueprint capacity is the structural ceiling from engineering drawings.")
    lines.append("We use the LiDAR-anchored estimate (conservative) with uncertainty bands.")
    lines.append("Codes tagged PRIOR_ONLY have insufficient data — values from waste_code_properties.pdf.")
    lines.append("=" * 88)
    return "\n".join(lines)