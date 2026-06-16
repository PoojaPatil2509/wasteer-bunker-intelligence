"""
wasteer_src — Wasteer hackathon Challenge 1 & 2 solution.
 
Modules:
    config            — All constants (paths, geometry, priors, CV target)
    lidar_io          — VTK loader with multipart unwrapping
    geometry          — Floor map, bunker masks, per-scan volume
    shipments         — JSON loader, time series, burn-rate estimator
    density_inverse   — Ensemble inverse-problem solver (the differentiator)
    capacity          — Final per-bunker, per-waste-type remaining-kg report
    pipeline          — End-to-end Challenge 1 orchestrator
    cv_tracker        — Running mass-weighted CV per bunker (Challenge 2)
    cv_forecaster     — What-if scenario projection (Challenge 2)
    routing_optimizer — cvxpy QP for truck-to-bunker routing (Challenge 2)
    streamlit_app     — Interactive demo dashboard
"""
__version__ = "0.2.0"  # bumped for Challenge 2

