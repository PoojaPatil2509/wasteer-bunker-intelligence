"""
routing_optimizer.py — Decide which truck goes to which bunker.

THE OPTIMIZATION:
    For N incoming trucks and 2 bunkers, find binary routing x[i, b] ∈ {0, 1}
    that minimizes the squared deviation from target CV across both bunkers,
    subject to capacity constraints.

    minimize:  Σ_b (CV_b_final − 10)²
    s.t.:      Σ_b x[i, b] = 1            (each truck goes somewhere)
               Σ_i x[i, b] · mass[i] ≤ remaining_capacity[b]
               x[i, b] ∈ {0, 1}

    We relax to continuous [0,1] (fractional routing — represents probability
    weight) for tractable QP, then round to discrete.

THE TRADE-OFF:
    A truck of high-CV waste (e.g., RDF) pulls a low-CV bunker UP toward target.
    A truck of low-CV waste (e.g., wet MSW) pulls a high-CV bunker DOWN toward target.
    The optimizer balances these moves across the next N trucks.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

from .config import TARGET_CV_MJKG


def optimize_routing(
    upcoming_trucks: pd.DataFrame,
    current_state: dict,
    remaining_capacity_kg: dict[str, float] | None = None,
    target_cv: float = TARGET_CV_MJKG,
) -> pd.DataFrame:
    """
    Recommend a bunker per truck for the next N deliveries.

    Args:
        upcoming_trucks: DataFrame with columns mass_kg, cv_mjkg, ewc, delivery_time
        current_state: {"B1": {"mass": float, "cv": float}, "B2": {...}}
        remaining_capacity_kg: {"B1": float, "B2": float} optional; if None unlimited
        target_cv: CV target (10 MJ/kg)

    Returns:
        DataFrame with recommendation + explanation per truck.
    """
    n = len(upcoming_trucks)
    if n == 0:
        return pd.DataFrame()

    masses = upcoming_trucks["mass_kg"].fillna(0).values
    cvs = upcoming_trucks["cv_mjkg"].fillna(target_cv).values

    if not HAS_CVXPY or n < 2:
        # Fallback: simple greedy routing
        return _greedy_routing(upcoming_trucks, current_state, remaining_capacity_kg, target_cv)

    # Decision variables: x[i, b] ∈ [0, 1] for each truck → each bunker
    # 0 = B1, 1 = B2
    x = cp.Variable((n, 2), nonneg=True)

    # Initial state
    m1, c1 = current_state["B1"]["mass"], current_state["B1"]["cv"]
    m2, c2 = current_state["B2"]["mass"], current_state["B2"]["cv"]

    # Expected final state (linear in x)
    final_mass_1 = m1 + cp.sum(cp.multiply(x[:, 0], masses))
    final_mass_2 = m2 + cp.sum(cp.multiply(x[:, 1], masses))
    final_total_cv_1 = m1 * c1 + cp.sum(cp.multiply(x[:, 0], masses * cvs))
    final_total_cv_2 = m2 * c2 + cp.sum(cp.multiply(x[:, 1], masses * cvs))

    # Mass-weighted final CVs: avg_CV = total_CV_mass / total_mass
    # cvxpy can't divide variables directly; we approximate via:
    # Penalize (final_total_cv_b − target_cv × final_mass_b)²
    # This is equivalent up to a positive scaling and works as a convex QP.
    err_1 = final_total_cv_1 - target_cv * final_mass_1
    err_2 = final_total_cv_2 - target_cv * final_mass_2

    # Normalize by expected mass to make errors comparable
    obj = cp.Minimize(cp.square(err_1) / max(m1, 1) + cp.square(err_2) / max(m2, 1))

    # Constraints
    constraints = [
        cp.sum(x, axis=1) == 1,    # each truck goes to exactly one (in expectation)
        x >= 0,
        x <= 1,
    ]

    # Capacity constraints
    if remaining_capacity_kg is not None:
        cap1 = remaining_capacity_kg.get("B1", float("inf"))
        cap2 = remaining_capacity_kg.get("B2", float("inf"))
        if np.isfinite(cap1):
            constraints.append(cp.sum(cp.multiply(x[:, 0], masses)) <= cap1)
        if np.isfinite(cap2):
            constraints.append(cp.sum(cp.multiply(x[:, 1], masses)) <= cap2)

    prob = cp.Problem(obj, constraints)
    try:
        prob.solve(solver=cp.OSQP, verbose=False)
    except Exception:
        try:
            prob.solve(verbose=False)  # let cvxpy pick a solver
        except Exception:
            return _greedy_routing(upcoming_trucks, current_state, remaining_capacity_kg, target_cv)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return _greedy_routing(upcoming_trucks, current_state, remaining_capacity_kg, target_cv)

    # Round to discrete: each truck → whichever bunker has higher weight
    sol = x.value
    decisions = np.argmax(sol, axis=1)
    confidences = np.abs(sol[:, 0] - sol[:, 1])  # 0..1, higher = more decisive

    out = upcoming_trucks.copy().reset_index(drop=True)
    out["recommended_bunker"] = ["B1" if d == 0 else "B2" for d in decisions]
    out["routing_confidence"] = np.round(confidences, 3)
    out["reason"] = [_make_reason(masses[i], cvs[i], decisions[i], c1, c2, target_cv)
                     for i in range(n)]
    return out


def _greedy_routing(upcoming, current, capacity, target_cv):
    """
    Fallback: route each truck to the bunker that benefits most from it.
    """
    cap = dict(capacity or {"B1": float("inf"), "B2": float("inf")})
    state = {k: {"mass": v["mass"], "cv": v["cv"]} for k, v in current.items()}

    rows = []
    for _, t in upcoming.iterrows():
        m = t["mass_kg"]
        c = t.get("cv_mjkg", target_cv)
        if pd.isna(c):
            c = target_cv

        # Try both bunkers; pick the one that brings avg CV closer to target
        best_b, best_err, best_reason = "B1", float("inf"), ""
        for b in ["B1", "B2"]:
            if cap[b] < m:
                continue
            new_mass = state[b]["mass"] + m
            new_cv = (state[b]["mass"] * state[b]["cv"] + m * c) / new_mass
            err = abs(new_cv - target_cv)
            if err < best_err:
                best_err, best_b = err, b
                best_reason = _make_reason(m, c, 0 if b == "B1" else 1,
                                            state["B1"]["cv"], state["B2"]["cv"], target_cv)

        # Apply
        state[best_b]["mass"] = state[best_b]["mass"] + m
        state[best_b]["cv"] = (state[best_b]["mass"] * state[best_b]["cv"] + m * c) / (state[best_b]["mass"] + m + 1e-9)
        cap[best_b] -= m

        rows.append({**t.to_dict(),
                     "recommended_bunker": best_b,
                     "routing_confidence": 1.0,
                     "reason": best_reason})
    return pd.DataFrame(rows)


def _make_reason(mass_kg, cv, bunker_idx, cv_b1, cv_b2, target):
    """Produce a human-readable explanation."""
    bunker = "B1" if bunker_idx == 0 else "B2"
    cv_b = cv_b1 if bunker_idx == 0 else cv_b2
    gap_before = cv_b - target

    if abs(gap_before) < 0.2:
        return f"{bunker} is already on target; routing here is a safe neutral choice."
    elif gap_before < 0 and cv > target:
        return f"{bunker} is LOW ({cv_b:.1f}); this high-CV waste ({cv:.1f}) will pull it UP toward 10."
    elif gap_before > 0 and cv < target:
        return f"{bunker} is HIGH ({cv_b:.1f}); this low-CV waste ({cv:.1f}) will pull it DOWN toward 10."
    elif gap_before < 0 and cv < target:
        return f"{bunker} is LOW ({cv_b:.1f}); this low-CV waste would worsen it but other bunker is worse."
    else:
        return f"Best available choice given capacity constraints."
