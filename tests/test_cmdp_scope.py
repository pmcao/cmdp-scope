"""Automated verification tests matching Paper 12 (IEEE CDC) exact numbers."""

from __future__ import annotations

import pathlib
import sys
import unittest

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))

from cmdp_scope import CMDPSolver, SchedulerConfig, benchmark_all, eval_reactive, hg_vmag


class TestCMDPScope(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = SchedulerConfig()
        self.solver = CMDPSolver(self.cfg)

    def test_baseline_exact_90pct(self) -> None:
        sol = self.solver.solve(target_p=0.90)
        self.assertTrue(sol.feasible)
        self.assertAlmostEqual(sol.p_succ_rand, 0.90, places=4)
        self.assertAlmostEqual(sol.e_cost_rand, 177.83, delta=0.05)
        self.assertAlmostEqual(sol.high.p_succ, 0.9136, delta=0.001)
        self.assertAlmostEqual(sol.high.e_cost, 180.81, delta=0.05)
        self.assertEqual(self.solver.check_monotonicity(sol.high), 0)

    def test_baseline_95pct(self) -> None:
        sol = self.solver.solve(target_p=0.95)
        self.assertTrue(sol.feasible)
        self.assertAlmostEqual(sol.e_cost_rand, 189.60, delta=0.05)

    def test_mc_matches_dp(self) -> None:
        sol = self.solver.solve(target_p=0.90)
        mc = self.solver.mc_validate(sol.high.pi, n_episodes=10000, seed=42)
        self.assertAlmostEqual(mc["p_succ_mean"], sol.high.p_succ, delta=3.5 * mc["p_succ_se"])
        self.assertAlmostEqual(mc["cost_mean"], sol.high.e_cost, delta=3.5 * mc["cost_se"])

    def test_baselines_dominated(self) -> None:
        res = benchmark_all(self.solver, target_p=0.90)
        c_opt = res["cmdp_randomized"]["e_cost"]
        self.assertLess(c_opt, res["moon_gated_L30_0.2"]["e_cost"])
        self.assertLess(c_opt, res["discount_greedy"]["e_cost"])
        self.assertLess(c_opt, res["reactive_L30"]["e_cost"])
        self.assertLess(c_opt, res["reactive_L45"]["e_cost"])
        self.assertLess(c_opt, res["reactive_M60"]["e_cost"])

    def test_hg_vmag_and_custom_tier(self) -> None:
        v = hg_vmag(27.65, 2.19 / 389.17, r_au=1.0, alpha_deg=60.0)
        self.assertAlmostEqual(v, 18.55, delta=0.05)
        p_l30, _ = eval_reactive(self.solver, "L", 30, v_tgt=v)
        self.assertGreater(p_l30, 0.99)

    def test_infeasible_weather_raises(self) -> None:
        with self.assertRaises(ValueError):
            SchedulerConfig(p_clr=0.72, p_11=0.50)


if __name__ == "__main__":
    unittest.main()
