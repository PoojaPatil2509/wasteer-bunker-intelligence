"""
config_additions.py — Append these constants to your existing config.py.

These are already in the config.py I gave you earlier, but verify they are present
before running Challenge 2.
"""

# Target calorific value for Challenge 2
TARGET_CV_MJKG = 10.0
TARGET_CV_TOLERANCE = 0.5  # acceptable band ±0.5 MJ/kg

# CV scoring thresholds
CV_DRIFT_THRESHOLD = 0.5    # |CV - 10| > 0.5 = DRIFT
CV_CRITICAL_THRESHOLD = 1.0  # |CV - 10| > 1.0 = CRITICAL

# Routing optimizer
ROUTING_LOOKAHEAD_TRUCKS = 10  # default forecast window
