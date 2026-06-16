"""
config.py — All constants and configuration for the Wasteer challenge solution.

Everything in this file is a numbered constant grounded in either:
  - LiDAR data analysis (Cells 13-24 of the LiDAR notebook)
  - Engineering blueprints (Bunker-1.png, Bunker-2.png)
  - PDF priors (waste_code_properties.pdf)
  - Shipment data analysis (Cells 14-16 of the Shipments notebook)

Modify constants here and the rest of the pipeline picks them up automatically.
"""
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================
DATA_ROOT = Path.home() / "workspace" / "data"
LIDAR_ROOT = DATA_ROOT / "lidar_raw"
SHIPMENT_ROOT = DATA_ROOT / "shipments_raw"
PDF_PATH = DATA_ROOT / "waste_code_properties.pdf"
OUTPUT_DIR = Path.home() / "workspace" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# LiDAR grid configuration
# =============================================================================
GRID_RES = 0.5          # 0.5m × 0.5m cells
X_MIN, X_MAX = 0, 40    # analysis bounds in meters
Y_MIN, Y_MAX = -33, -7

# Wall-filtering threshold: surface points above this are walls/rim, not waste
MAX_WASTE_Z = 3.0       # in LiDAR coordinates
DEEP_FLOOR_THRESHOLD = -4.0  # cells with floor below this are real bunker

# =============================================================================
# Bunker footprints (in LiDAR coordinates) — derived from floor-profile analysis
# =============================================================================
BUNKER_1 = {"x_min": 24, "x_max": 40, "y_min": -19, "y_max":  -7}  # back-right
BUNKER_2 = {"x_min": 1,  "x_max": 24, "y_min": -32, "y_max": -20}  # front-left

# Operational "full" elevation in LiDAR coords
FULL_Z = 3.0

# =============================================================================
# Bunker geometry — LIDAR-DERIVED (what we can actually observe)
# =============================================================================
B1_LIDAR_GEOM = {
    "footprint_area_m2": 181.25,
    "floor_z_median": -8.80,
    "max_depth_m": 11.81,
    "avg_max_depth_m": 11.39,
    "total_capacity_m3": 2064.8,
}
B2_LIDAR_GEOM = {
    "footprint_area_m2": 149.25,
    "floor_z_median": -8.81,
    "max_depth_m": 11.81,
    "avg_max_depth_m": 11.39,
    "total_capacity_m3": 1700.1,
}
TOTAL_LIDAR_CAPACITY_M3 = 3764.9

# =============================================================================
# Bunker geometry — BLUEPRINT-DERIVED (true structural reality)
# =============================================================================
BLUEPRINT = {
    "bunker_width_m": 15.0,        # X direction (col 8 → 11)
    "bunker_length_m": 31.5,       # Y direction (row L → D)
    "footprint_area_m2": 472.5,
    "elev_floor_m": -11.00,        # true bunker pit floor
    "elev_ground_m": 0.00,         # tipping deck reference
    "elev_burner_m": 14.00,        # typical max practical fill
    "elev_operator_m": 17.50,      # absolute max fill (below operator booth)
    "elev_rim_m": 21.00,           # top of bunker walls (structural max)
    "elev_crane_rail_m": 31.84,
}
# Coordinate offset: blueprint Z = LiDAR Z - LIDAR_TO_BLUEPRINT_OFFSET
# Derived from: blueprint floor (-11.00) vs LiDAR floor (-8.81) = 2.19m offset
LIDAR_TO_BLUEPRINT_OFFSET = 2.19

# Operational capacities from blueprint (single pit assumption)
BLUEPRINT_PIT_VOLUME_M3 = 472.5 * 11.0                    # 5,198 m³ (below ground)
BLUEPRINT_OPERATIONAL_VOLUME_M3 = 472.5 * 25.0             # 11,813 m³ (to +14m, typical max)
BLUEPRINT_MAX_OPERATIONAL_VOLUME_M3 = 472.5 * 28.5         # 13,466 m³ (to +17.5m)
BLUEPRINT_STRUCTURAL_VOLUME_M3 = 472.5 * 32.0              # 15,120 m³ (to +21m, theoretical)

# =============================================================================
# Coverage/Visibility — LiDAR vs Blueprint
# =============================================================================
LIDAR_FOOTPRINT_COVERAGE = 330.5 / 472.5                   # ≈ 70% of bunker visible
LIDAR_DEPTH_COVERAGE = 13.5 / 32.0                         # ≈ 42% of vertical reachable

# =============================================================================
# Operations — burn rate and ash fraction (from shipments mass balance)
# =============================================================================
BURN_RATE_TPH = 20.2                # tons per hour furnace throughput
BURN_RATE_TPH_RANGE = (15.0, 25.0)  # plausible bounds for inverse problem
ASH_FRACTION = 0.29                 # ~29% of input mass becomes bottom ash
ASH_FRACTION_RANGE = (0.20, 0.30)

# =============================================================================
# Gate → Bunker assignment (HYPOTHESIS — to confirm with Wasteer)
# =============================================================================
GATE_TO_BUNKER = {
    1.0: "B1",
    2.0: "B1",
    3.0: "B2",
}

# =============================================================================
# Waste code priors (CV in MJ/kg, density in kg/m³)
# Source: waste_code_properties.pdf with calibration from measured CV in data
# =============================================================================
WASTE_PRIORS = {
    # ewc:    (cv,   rho_lo, rho_hi, description)
    "191212": (11.0,  200,    400, "Mechanical treatment residues"),
    "200301": ( 9.5,  300,    450, "Mixed MSW, compacted"),
    "180104": (14.0,   80,    150, "Healthcare, loose"),
    "191210": (15.0,  150,    600, "RDF — wide range loose vs baled"),
    "200307": (15.0,   50,    100, "Bulky waste, high void"),
    "170904": (13.0,  320,   1200, "Construction & demolition mix"),
    "150106": (16.0,   30,     80, "Packaging, very light"),
    "170604": (18.0,   10,     50, "Insulation, extreme low"),
    "190801": (15.0,  400,    800, "Screenings (wet)"),
}

# Default density for codes without a prior (mid-range MSW)
DEFAULT_DENSITY_KG_M3 = 350.0

# Target calorific value for Challenge 2
TARGET_CV_MJKG = 10.0
TARGET_CV_TOLERANCE = 0.5  # acceptable band ±0.5 MJ/kg
