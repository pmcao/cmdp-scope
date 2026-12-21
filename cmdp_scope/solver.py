"""Exact finite-horizon Lagrangian DP and bisection CMDP solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .physics import SchedulerConfig, action_cost, p_det_night


@dataclass
class DPResult:
    lam: float
    p_succ: float
    e_cost: float
    pi: np.ndarray
    value: np.ndarray
    p_table: np.ndarray
    c_table: np.ndarray


@dataclass
class CMDPSolution:
    target_p: float
    feasible: bool
    alpha_high: float
    p_succ_rand: float
    e_cost_rand: float
    low: Optional[DPResult]
    high: DPResult


class CMDPSolver:
    """Exact CMDP solver for minimum-cost MPC two-night minor-planet discovery."""

    def __init__(self, config: Optional[SchedulerConfig] = None) -> None:
        self.cfg = config or SchedulerConfig()
        self.actions = self.cfg.actions
        self.w_trans = self.cfg.weather_matrix

    def _cost_pdet_tables(self, v_tgt: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        t_len = self.cfg.horizon
        n_act = len(self.actions)
        c_tab = np.zeros((t_len, n_act), dtype=np.float64)
        p_tab = np.zeros((t_len, n_act), dtype=np.float64)
        for t in range(t_len):
            for ai, (ti, tau) in enumerate(self.actions):
                c_tab[t, ai] = action_cost(self.cfg, ti, tau, t)
                p_tab[t, ai] = p_det_night(self.cfg, ti, tau, t, v_tgt=v_tgt)
        return c_tab, p_tab

    def solve_dp(self, lam: float, v_tgt: Optional[float] = None) -> DPResult:
        """Solve unconstrained Lagrangian DP: min E[Cost] + lam * P(fail)."""
        cfg = self.cfg
        n_s = cfg.l_max + 1
        h = cfg.horizon
        c_tab, p_tab = self._cost_pdet_tables(v_tgt=v_tgt)
        w_tr = self.w_trans

        val = np.zeros((h + 1, n_s, 2), dtype=np.float64)
        p_succ = np.zeros((h + 1, n_s, 2), dtype=np.float64)
        e_cost = np.zeros((h + 1, n_s, 2), dtype=np.float64)
        pi = np.zeros((h, n_s, 2), dtype=np.int32)
        val[h, :, :] = lam

        for t in range(h - 1, -1, -1):
            costs = c_tab[t]
            pdets = p_tab[t]
            for w in (0, 1):
                pw0, pw1 = w_tr[w, 0], w_tr[w, 1]
                v_next = pw0 * val[t + 1, :, 0] + pw1 * val[t + 1, :, 1]
                p_next = pw0 * p_succ[t + 1, :, 0] + pw1 * p_succ[t + 1, :, 1]
                c_next = pw0 * e_cost[t + 1, :, 0] + pw1 * e_cost[t + 1, :, 1]
                for s in range(n_s):
                    s_fail = 0 if (s == 0 or s == cfg.l_max) else (s + 1)
                    if w == 0:
                        val[t, s, w] = v_next[s_fail]
                        p_succ[t, s, w] = p_next[s_fail]
                        e_cost[t, s, w] = c_next[s_fail]
                        pi[t, s, w] = 0
                        continue
                    v_ok = v_next[1] if s == 0 else 0.0
                    p_ok = p_next[1] if s == 0 else 1.0
                    c_ok = c_next[1] if s == 0 else 0.0
                    q = costs + pdets * v_ok + (1.0 - pdets) * v_next[s_fail]
                    best = int(np.argmin(q))
                    pi[t, s, w] = best
                    val[t, s, w] = q[best]
                    pd = pdets[best]
                    p_succ[t, s, w] = pd * p_ok + (1.0 - pd) * p_next[s_fail]
                    e_cost[t, s, w] = costs[best] + pd * c_ok + (1.0 - pd) * c_next[s_fail]

        p0 = (1.0 - cfg.p_clr) * p_succ[0, 0, 0] + cfg.p_clr * p_succ[0, 0, 1]
        c0 = (1.0 - cfg.p_clr) * e_cost[0, 0, 0] + cfg.p_clr * e_cost[0, 0, 1]
        return DPResult(float(lam), float(p0), float(c0), pi, val, p_succ, e_cost)

    def solve(
        self,
        target_p: float = 0.90,
        v_tgt: Optional[float] = None,
        lam_hi: float = 20000.0,
        tol: float = 1e-4,
        max_iter: int = 50,
    ) -> CMDPSolution:
        """Exact two-vertex randomized CMDP solution via Lagrangian bisection."""
        if not (0.0 < target_p <= 1.0):
            raise ValueError(f"target_p must lie in (0, 1], got {target_p}")
        hi = self.solve_dp(lam_hi, v_tgt=v_tgt)
        if hi.p_succ < target_p:
            return CMDPSolution(target_p, False, 1.0, hi.p_succ, hi.e_cost, None, hi)
        lo = self.solve_dp(0.0, v_tgt=v_tgt)
        lam_l, lam_h = 0.0, lam_hi
        for _ in range(max_iter):
            if lam_h - lam_l <= tol:
                break
            mid = 0.5 * (lam_l + lam_h)
            rm = self.solve_dp(mid, v_tgt=v_tgt)
            if rm.p_succ >= target_p:
                lam_h, hi = mid, rm
            else:
                lam_l, lo = mid, rm
        dp = hi.p_succ - lo.p_succ
        if dp > 1e-12:
            alpha = (target_p - lo.p_succ) / dp
            alpha = min(1.0, max(0.0, float(alpha)))
            c_rand = (1.0 - alpha) * lo.e_cost + alpha * hi.e_cost
        else:
            alpha = 1.0
            c_rand = hi.e_cost
        return CMDPSolution(target_p, True, alpha, float(target_p), float(c_rand), lo, hi)

    def eval_policy_exact(
        self,
        policy_fn: Callable[[int, int, int], int],
        v_tgt: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Exact DP evaluation of any Markovian policy (t, s, w) -> action_idx."""
        cfg = self.cfg
        n_s = cfg.l_max + 1
        h = cfg.horizon
        c_tab, p_tab = self._cost_pdet_tables(v_tgt=v_tgt)
        w_tr = self.w_trans
        p_succ = np.zeros((h + 1, n_s, 2), dtype=np.float64)
        e_cost = np.zeros((h + 1, n_s, 2), dtype=np.float64)
        for t in range(h - 1, -1, -1):
            for w in (0, 1):
                pw0, pw1 = w_tr[w, 0], w_tr[w, 1]
                p_next = pw0 * p_succ[t + 1, :, 0] + pw1 * p_succ[t + 1, :, 1]
                c_next = pw0 * e_cost[t + 1, :, 0] + pw1 * e_cost[t + 1, :, 1]
                for s in range(n_s):
                    a_idx = 0 if w == 0 else int(policy_fn(t, s, w))
                    c = c_tab[t, a_idx]
                    pd = p_tab[t, a_idx]
                    s_fail = 0 if (s == 0 or s == cfg.l_max) else (s + 1)
                    p_ok = p_next[1] if s == 0 else 1.0
                    c_ok = c_next[1] if s == 0 else 0.0
                    p_succ[t, s, w] = pd * p_ok + (1.0 - pd) * p_next[s_fail]
                    e_cost[t, s, w] = c + pd * c_ok + (1.0 - pd) * c_next[s_fail]
        p0 = (1.0 - cfg.p_clr) * p_succ[0, 0, 0] + cfg.p_clr * p_succ[0, 0, 1]
        c0 = (1.0 - cfg.p_clr) * e_cost[0, 0, 0] + cfg.p_clr * e_cost[0, 0, 1]
        return float(p0), float(c0)

    def mc_validate(
        self,
        pi: np.ndarray,
        n_episodes: int = 20000,
        seed: int = 42,
        v_tgt: Optional[float] = None,
    ) -> Dict[str, float]:
        """Independent Monte Carlo rollout check of a deterministic policy."""
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        c_tab, p_tab = self._cost_pdet_tables(v_tgt=v_tgt)
        w_tr = self.w_trans
        costs = np.zeros(n_episodes, dtype=np.float64)
        succ = np.zeros(n_episodes, dtype=np.float64)
        nights = np.zeros(n_episodes, dtype=np.int32)
        for ep in range(n_episodes):
            s = 0
            w = 1 if rng.random() < cfg.p_clr else 0
            for t in range(cfg.horizon):
                a = 0 if w == 0 else int(pi[t, s, w])
                if a > 0:
                    nights[ep] += 1
                    costs[ep] += c_tab[t, a]
                    det = rng.random() < p_tab[t, a]
                else:
                    det = False
                if det:
                    if s == 0:
                        s = 1
                    else:
                        succ[ep] = 1.0
                        break
                else:
                    s = 0 if (s == 0 or s == cfg.l_max) else (s + 1)
                w = 1 if rng.random() < w_tr[w, 1] else 0
        return {
            "n_episodes": n_episodes,
            "p_succ_mean": float(succ.mean()),
            "p_succ_se": float(succ.std(ddof=1) / np.sqrt(n_episodes)),
            "cost_mean": float(costs.mean()),
            "cost_se": float(costs.std(ddof=1) / np.sqrt(n_episodes)),
            "cost_p90": float(np.percentile(costs, 90)),
            "nights_mean": float(nights.mean()),
        }

    def check_monotonicity(self, res: DPResult, atol: float = 1e-9) -> int:
        """Verify Proposition 1: 0 <= J(t,1,w) <= ... <= J(t,L_max,w) <= J(t,0,w)."""
        violations = 0
        val = res.value
        for t in range(self.cfg.horizon):
            for w in (0, 1):
                for s in range(1, self.cfg.l_max):
                    if val[t, s, w] > val[t, s + 1, w] + atol:
                        violations += 1
                if val[t, self.cfg.l_max, w] > val[t, 0, w] + atol:
                    violations += 1
        return violations

    def format_policy(self, pi: np.ndarray, weather: int = 1) -> str:
        """Return compact human-readable nightly policy schedule (clear nights)."""
        lines = ["t  illum  k=0     " + "  ".join(f"ell={s:<2d}" for s in range(1, self.cfg.l_max + 1))]
        for t in range(self.cfg.horizon):
            from .physics import moon_illum
            f = moon_illum(t, self.cfg.horizon)
            acts = []
            for s in range(self.cfg.l_max + 1):
                ti, tau = self.actions[int(pi[t, s, weather])]
                acts.append("  --  " if ti == 0 else f"{self.cfg.tiers[ti].name}-{tau:02d}m ")
            lines.append(f"{t:2d}  {f:4.2f}  " + "  ".join(acts))
        return "\n".join(lines)
