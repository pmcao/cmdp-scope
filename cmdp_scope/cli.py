"""Command-line interface for cmdp-scope."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .baselines import benchmark_all, eval_reactive
from .physics import SchedulerConfig, hg_vmag
from .solver import CMDPSolver


def _cmd_solve(args: argparse.Namespace) -> int:
    cfg = SchedulerConfig(
        horizon=args.horizon,
        l_max=args.l_max,
        v_tgt=args.v_mag,
        p_clr=args.p_clr,
        p_11=args.p_11,
        gamma_moon=args.gamma,
    )
    solver = CMDPSolver(cfg)
    sol = solver.solve(target_p=args.p_succ)
    violations = solver.check_monotonicity(sol.high)
    summary = {
        "v_mag": args.v_mag,
        "target_p_succ": args.p_succ,
        "feasible": sol.feasible,
        "e_cost_rand_usd": round(sol.e_cost_rand, 2),
        "alpha_high": round(sol.alpha_high, 4),
        "det_high_p_succ": round(sol.high.p_succ, 4),
        "det_high_cost_usd": round(sol.high.e_cost, 2),
        "det_high_lam": round(sol.high.lam, 4),
        "monotonicity_violations": violations,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Target V={args.v_mag:.2f}, P_succ>={args.p_succ*100:.2f}%, p_clr={args.p_clr:.2f}, gamma={args.gamma:.2f}, L_max={args.l_max}")
        print(f"  Exact randomized CMDP: P_succ={sol.p_succ_rand*100:.2f}%, E[Cost]=${sol.e_cost_rand:.2f} (alpha+={sol.alpha_high:.4f})")
        print(f"  Deterministic vertex+: P_succ={sol.high.p_succ*100:.2f}%, E[Cost]=${sol.high.e_cost:.2f} (lambda+={sol.high.lam:.4f})")
        print(f"  Proposition 1 monotonicity violations: {violations}")
        if args.show_policy:
            print("\nClear-night optimal policy (vertex+):")
            print(solver.format_policy(sol.high.pi, weather=1))
    return 0


def _cmd_portfolio(args: argparse.Namespace) -> int:
    cfg = SchedulerConfig(p_clr=args.p_clr, gamma_moon=args.gamma, l_max=args.l_max)
    solver = CMDPSolver(cfg)
    path = Path(args.csv)
    rows = []
    tot_cmdp = 0.0
    tot_l30 = 0.0
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if args.sentry_only and int(r.get("in_sentry", 0)) != 1:
                continue
            des = r.get("des", r.get("name", "?"))
            if "v_mag" in r and r["v_mag"]:
                v_est = float(r["v_mag"])
            else:
                v_est = hg_vmag(float(r["H_mag"]), float(r["dist_au"]), alpha_deg=args.phase_deg)
            if v_est > args.v_max:
                continue
            sol = solver.solve(target_p=args.p_succ, v_tgt=v_est)
            if not sol.feasible:
                continue
            _, c_l30 = eval_reactive(solver, "L", 30, v_tgt=v_est)
            tot_cmdp += sol.e_cost_rand
            tot_l30 += c_l30
            rows.append((des, v_est, sol.e_cost_rand, c_l30))
    sav = 100.0 * (tot_l30 - tot_cmdp) / tot_l30 if tot_l30 > 0 else 0.0
    print(f"Feasible targets: {len(rows)} | CMDP=${tot_cmdp:.2f} vs fixed L-30m=${tot_l30:.2f} (save {sav:.1f}%)")
    for des, v, c, c30 in rows[:10]:
        print(f"  {des:12s}  V_est={v:5.2f}  CMDP=${c:6.2f}  L-30m=${c30:6.2f}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = SchedulerConfig(v_tgt=args.v_mag, p_clr=args.p_clr, gamma_moon=args.gamma, l_max=args.l_max)
    solver = CMDPSolver(cfg)
    print(json.dumps(benchmark_all(solver, target_p=args.p_succ), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cmdp-scope", description="Exact CMDP commercial remote telescope scheduler")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("solve", help="Solve exact CMDP for a single target magnitude")
    ps.add_argument("--v-mag", type=float, default=22.0)
    ps.add_argument("--p-succ", type=float, default=0.90)
    ps.add_argument("--p-clr", type=float, default=0.72)
    ps.add_argument("--p-11", type=float, default=0.80)
    ps.add_argument("--gamma", type=float, default=0.50)
    ps.add_argument("--l-max", type=int, default=5)
    ps.add_argument("--horizon", type=int, default=28)
    ps.add_argument("--show-policy", action="store_true")
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=_cmd_solve)

    pp = sub.add_parser("portfolio", help="Optimize cost across a CSV catalog of targets (e.g., JPL CAD x Sentry)")
    pp.add_argument("--csv", required=True)
    pp.add_argument("--p-succ", type=float, default=0.90)
    pp.add_argument("--p-clr", type=float, default=0.72)
    pp.add_argument("--gamma", type=float, default=0.50)
    pp.add_argument("--l-max", type=int, default=5)
    pp.add_argument("--phase-deg", type=float, default=60.0)
    pp.add_argument("--v-max", type=float, default=22.8)
    pp.add_argument("--sentry-only", action="store_true")
    pp.set_defaults(func=_cmd_portfolio)

    pb = sub.add_parser("bench", help="Compare CMDP against standard heuristic baselines")
    pb.add_argument("--v-mag", type=float, default=22.0)
    pb.add_argument("--p-succ", type=float, default=0.90)
    pb.add_argument("--p-clr", type=float, default=0.72)
    pb.add_argument("--gamma", type=float, default=0.50)
    pb.add_argument("--l-max", type=int, default=5)
    pb.set_defaults(func=_cmd_bench)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
