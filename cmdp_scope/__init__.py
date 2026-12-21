"""Public API exports for cmdp-scope."""

from .baselines import benchmark_all, eval_discount_greedy, eval_moon_gated, eval_reactive
from .physics import DEFAULT_TAUS_MIN, DEFAULT_TIERS, SchedulerConfig, TelescopeTier, action_cost, hg_vmag, moon_illum, p_det_night, snr_ccd
from .solver import CMDPSolution, CMDPSolver, DPResult

__version__ = "0.1.0"
__all__ = [
    "CMDPSolver",
    "CMDPSolution",
    "DPResult",
    "DEFAULT_TIERS",
    "DEFAULT_TAUS_MIN",
    "SchedulerConfig",
    "TelescopeTier",
    "action_cost",
    "benchmark_all",
    "eval_discount_greedy",
    "eval_moon_gated",
    "eval_reactive",
    "hg_vmag",
    "moon_illum",
    "p_det_night",
    "snr_ccd",
]
