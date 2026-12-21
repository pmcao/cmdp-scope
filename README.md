# `cmdp-scope` — Exact CMDP Optimal Control for Remote Telescope Scheduling

Companion open-source software package for:
> **P. M. Cao**, *"Minimum-Cost Stochastic Optimal Control for Minor-Planet Discovery Using Commercial Remote Telescopes,"* submitted to IEEE CDC (2026).

`cmdp-scope` solves the finite-horizon constrained Markov decision process (CMDP) for meeting the Minor Planet Center (MPC) two-night linkage rule at **minimum expected commercial telescope rental cost** under Markov cloud cover, lunar sky brightening, moon-phase pricing discounts, and shift-and-stack CCD physics.

## Installation

Only `numpy` is required for the core solver and CLI:

```bash
pip install git+https://github.com/pmcao/cmdp-scope.git
```

## Quickstart (CLI)

```bash
# Single target at V = 22.0, 90% discovery reliability + clear-night policy map
cmdp-scope solve --v-mag 22.0 --p-succ 0.90 --show-policy

# Compare against moon-gated, discount-greedy, and fixed reactive baselines
cmdp-scope bench --v-mag 22.0 --p-succ 0.90

# Optimize an entire planetary-defense catalog (e.g., JPL CAD x Sentry CSV)
cmdp-scope portfolio --csv examples/priority_neo_cmdp_queue.csv --sentry-only
```

## Quickstart (Python API)

```python
from cmdp_scope import CMDPSolver, SchedulerConfig, TelescopeTier

# Customize aperture tiers, pricing, weather, and MPC link window
cfg = SchedulerConfig(
    v_tgt=22.0,
    p_clr=0.72,
    p_11=0.80,
    gamma_moon=0.50,
    l_max=5,
    tiers=(
        TelescopeTier("idle", 0.00, 0.0),
        TelescopeTier("S", 0.15, 25.0),
        TelescopeTier("M", 0.43, 55.0),
        TelescopeTier("L", 0.61, 105.0),
    ),
)
solver = CMDPSolver(cfg)
sol = solver.solve(target_p=0.90)
print(f"Exact 90.0% optimal cost: ${sol.e_cost_rand:.2f} (alpha+={sol.alpha_high:.4f})")
print(solver.format_policy(sol.high.pi))
```

## Key Verified Results (`V = 22.0`, `p_clr = 0.72`, `gamma = 0.50`, `L_max = 5`)

| Policy | $P_{\rm succ}$ | $\mathbb{E}[\text{Cost}]$ | Savings |
|---|---:|---:|---:|
| **Exact CMDP (randomized)** | **90.00%** | **$177.83** | — |
| CMDP deterministic vertex ($\lambda^+=218.52$) | 91.36% | $180.81 | — |
| Moon-gated (`L-30m`, $f\le 0.20$) | 95.60% | $202.05 | 12.0% |
| Discount-greedy | 99.44% | $225.96 | 21.3% |
| Fixed reactive `L-30m` | 98.21% | $264.30 | 32.7% |

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT License — see [`LICENSE`](LICENSE).
