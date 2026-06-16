"""
shipments.py — Load shipment JSON files, extract core fields, build time series.

Based on the data exploration in Data_Analysis_Shipments_Pooja.ipynb:
  - JSON files split per day in shipments_raw/YYYYMMDD/shipments.json
  - 66 columns per record; we extract ~25 we actually need
  - Negative net_kg = ash haul-out (combustion outflow)
  - Gate number → bunker assignment (hypothesis)
  - 11% of rows have measured CV from ML model; rest need PDF priors
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np

from .config import (
    SHIPMENT_ROOT, GATE_TO_BUNKER, WASTE_PRIORS, DEFAULT_DENSITY_KG_M3,
)


# Mapping from raw JSON column → friendly name
COLUMN_MAP = {
    "shipment__uid":                                 "shipment_id",
    "shipment__license_plate":                       "truck",
    "shipment__entry_timestamp":                     "entry_time",
    "shipment__exit_timestamp":                      "exit_time",
    "shipment__shipment_datetime":                   "shipment_time",
    "shipment__created_at":                          "created_at",
    "shipment__entry_weight":                        "gross_kg",
    "shipment__exit_weight":                         "tare_kg",
    "shipment__weight":                              "net_kg",
    "shipment__gate_number":                         "gate",
    "waste_code__code":                              "ewc_declared",
    "waste_code__name":                              "ewc_declared_name",
    "shipment_composition__likely_ewc_code":         "ewc_likely",
    "shipment_composition__likely_ewc_description":  "ewc_likely_desc",
    "shipment_composition__calorific_value":         "cv",
    "shipment_composition__calorific_value_min":     "cv_min",
    "shipment_composition__calorific_value_max":     "cv_max",
    "shipment_composition__biogenic_content_percentage": "biogenic_pct",
    "shipment_composition__moisture_level":          "moisture",
    "shipment_composition__dust_load_level":         "dust",
    "shipment_composition__sulfur_dioxide_risk":     "so2_risk",
    "shipment_composition__hydrochloric_acid_risk":  "hcl_risk",
}


def load_raw_shipments(root: Path = SHIPMENT_ROOT) -> pd.DataFrame:
    """Load every shipments.json under SHIPMENT_ROOT and concatenate."""
    json_files = [
        p for p in sorted(root.rglob("*.json"))
        if not p.name.startswith("._") and "__MACOSX" not in str(p)
    ]
    all_records = []
    for jf in json_files:
        with open(jf) as f:
            all_records.extend(json.load(f))
    return pd.json_normalize(all_records, sep="__")


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Parse all timestamp columns to naive Berlin local time."""
    for raw_col, _ in COLUMN_MAP.items():
        if "timestamp" in raw_col or "datetime" in raw_col or "created_at" in raw_col:
            if raw_col in df.columns:
                parsed = pd.to_datetime(df[raw_col], errors="coerce", utc=True)
                df[raw_col] = parsed.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
    return df


def coalesce_time(df: pd.DataFrame) -> pd.Series:
    """Best timestamp: shipment_datetime > entry > created_at."""
    priority = [
        "shipment__shipment_datetime",
        "shipment__entry_timestamp",
        "shipment__created_at",
    ]
    out = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for col in priority:
        if col in df.columns:
            out = out.fillna(df[col])
    return out


def normalize_shipments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply COLUMN_MAP renaming and add derived columns.
    Returns a clean dataframe ready for downstream use.
    """
    df = parse_timestamps(df)
    df["delivery_time"] = coalesce_time(df)

    # Rename to friendly names
    cols_present = {raw: clean for raw, clean in COLUMN_MAP.items() if raw in df.columns}
    core = df[list(cols_present.keys()) + ["delivery_time"]].rename(columns=cols_present)

    # Derived columns
    core["ewc_best"]    = core["ewc_likely"].fillna(core["ewc_declared"])
    core["is_outflow"]  = core["net_kg"] < 0
    core["abs_kg"]      = core["net_kg"].abs()
    core["cv_band"]     = core["cv_max"] - core["cv_min"]
    core["tipping_min"] = (core["exit_time"] - core["entry_time"]).dt.total_seconds() / 60
    core["date"]        = core["delivery_time"].dt.date

    # Bunker assignment
    def assign_bunker(row):
        if row["is_outflow"]:
            return "OUT"
        g = row["gate"]
        if pd.notna(g):
            return GATE_TO_BUNKER.get(g, "UNK")
        return "UNK"
    core["bunker"] = core.apply(assign_bunker, axis=1)

    # CV imputation from in-data medians per code
    cv_lookup = (core[core["cv"].notna()]
                 .groupby("ewc_best")
                 .agg(cv_median=("cv", "median")))
    core["cv_imputed"] = core["cv"].fillna(core["ewc_best"].map(cv_lookup["cv_median"]))

    # Fallback: PDF priors
    pdf_cv = {k: v[0] for k, v in WASTE_PRIORS.items()}
    core["cv_final"] = core["cv_imputed"].fillna(core["ewc_best"].map(pdf_cv))

    return core.sort_values("delivery_time").reset_index(drop=True)


def load_shipments() -> pd.DataFrame:
    """One-call pipeline: raw load → normalize → ready dataframe."""
    raw = load_raw_shipments()
    return normalize_shipments(raw)


# =============================================================================
# Time series construction
# =============================================================================
def cumulative_inflow_by_ewc(df: pd.DataFrame, bunker: str | None = None) -> pd.DataFrame:
    """
    Build cumulative inflow time series per waste code.
    If bunker is given, filter to that bunker only.
    """
    inflow = df[~df["is_outflow"]].copy()
    if bunker is not None:
        inflow = inflow[inflow["bunker"] == bunker]
    inflow = inflow.sort_values("delivery_time").reset_index(drop=True)
    inflow["cum_kg_total"] = inflow["net_kg"].cumsum()
    inflow["cum_kg_by_ewc"] = inflow.groupby("ewc_best")["net_kg"].cumsum()
    return inflow


def cumulative_outflow(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative ash haul-out (combustion outflow proxy)."""
    out = df[df["is_outflow"]].copy().sort_values("delivery_time").reset_index(drop=True)
    out["cum_out_kg"] = out["abs_kg"].cumsum()
    return out


def estimate_burn_rate(df: pd.DataFrame) -> dict:
    """
    Estimate average burn rate from total-period mass balance.
    Returns tons/hour and ash-fraction.
    """
    period_start = df["delivery_time"].min()
    period_end   = df["delivery_time"].max()
    period_hours = (period_end - period_start).total_seconds() / 3600

    total_in  = df.loc[~df["is_outflow"], "net_kg"].sum() / 1000
    total_out = df.loc[ df["is_outflow"], "abs_kg"].sum() / 1000

    return {
        "period_start": period_start,
        "period_end": period_end,
        "period_hours": period_hours,
        "total_in_t": total_in,
        "total_out_t": total_out,
        "mass_to_flue_gas_t": total_in - total_out,
        "ash_fraction": total_out / total_in if total_in > 0 else np.nan,
        "burn_rate_tph": total_in / period_hours if period_hours > 0 else np.nan,
    }
