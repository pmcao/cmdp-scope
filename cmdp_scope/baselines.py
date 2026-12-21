"""Standard heuristic baselines for remote telescope scheduling."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .physics import moon_illum
from .solver import CMDPSolver


def action_index(solver: CMDPSolver, tier_name: str, tau_min: int) -> int:
    for ai, (ti, tau) in enumerate(solver.actions):
        if solver.cfg.tiers[ti].name == tier_name and tau == tau_min:
            return ai
    raise ValueError(f"Action ({tier_name}, {tau_min}) not in solver action set")


def eval_reactive(
    solver: CMDPSolver,
    tier_name: str,
    tau_min: int,
    v_tgt: Optional[float] = None,
) -> Tuple[float, float]:
    """Fixed reactive policy: observe on every clear night with (tier_name, tau_min)."""
    ai = action_index(solver, tier_name, tau_min)
    return solver.eval_policy_exact(lambda t, s, w: ai, v_tgt=v_tgt)


def eval_moon_gated(
    solver: CMDPSolver,
    tier_name: str,
    tau_min: int,
    f_max: float = 0.20,
    v_tgt: Optional[float] = None,
) -> Tuple[float, float]:
    """Observe only when lunar illumination fraction f_t <= f_max."""
    ai = action_index(solver, tier_name, tau_min)
    h = solver.cfg.horizon
    return solver.eval_policy_exact(lambda t, s, w: ai if moon_illum(t, h) <= f_max else 0, v_tgt=v_tgt)


def eval_discount_greedy(
    solver: CMDPSolver,
    min_p_det: float = 0.25,
    v_tgt: Optional[float] = None,
) -> Tuple[float, float]:
    """Myopically choose the action minimizing cost/p_det among p_det >= min_p_det."""
    c_tab, p_tab = solver._cost_pdet_tables(v_tgt=v_tgt)
    chosen = []
    for t in range(solver.cfg.horizon):
        best_a = 0
        best_ratio = float("inf")
        for ai in range(1, len(solver.actions)):
            if p_tab[t, ai] >= min_p_det:
                r = c_tab[t, ai] / p_tab[t, ai]
                if r < best_ratio:
                    best_ratio = r
                    best_a = ai
        chosen.append(best_a)
    return solver.eval_policy_exact(lambda t, s, w: chosen[t], v_tgt=v_tgt)


def benchmark_all(solver: CMDPSolver, target_p: float = 0.90, v_tgt: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """Run CMDP alongside standard baselines at v_tgt."""
    sol = solver.solve(target_p=target_p, v_tgt=v_tgt)
    out = {
        "cmdp_randomized": {"p_succ": sol.p_succ_rand, "e_cost": sol.e_cost_rand, "feasible": float(sol.feasible)},
        "cmdp_det_high": {"p_succ": sol.high.p_succ, "e_cost": sol.high.e_cost, "lam": sol.high.lam},
        "moon_gated_L30_0.2": dict(zip(("p_succ", "e_cost"), eval_moon_gated(solver, "L", 30, 0.20, v_tgt=v_tgt))),
        "discount_greedy": dict(zip(("p_succ", "e_cost"), eval_discount_greedy(solver, 0.25, v_tgt=v_tgt))),
        "reactive_L30": dict(zip(("p_succ", "e_cost"), eval_reactive(solver, "L", 30, v_tgt=v_tgt))),
        "reactive_L45": dict(zip(("p_succ", "e_cost"), eval_reactive(solver, "L", 45, v_tgt=v_tgt))),
        "reactive_M60": dict(zip(("p_succ", "e_cost"), eval_reactive(solver, "M", 60, v_tgt=v_tgt))),
    }
    return out
