# Phase 2: fixing the objective (Oct 24, 2026)

All runs: 5 % mismatch, no noise, 300 Adam steps (batch 32, lr 0.05, clip 10), evaluated on the fixed set `wall_avoid_v1` (64 hardware instances × 32 start poses = 2048 rollouts). Seeds change the initial parameters, the training batches and the training hardware draws; the evaluation set is identical for every run.

## Tier 1: primary loss and its main ablations

| arm | seeds | collisions / 2048 (per seed) | collision rate mean ± std | speed (m/s) | min clearance (m) | quiet \|ω\| (rad/s) | cruise fraction | near-wall fraction |
|---|---|---|---|---|---|---|---|---|
| barrier (primary), random init | 5 | 0, 0, 0, 0, 0 | 0.00 ± 0.00 % | 0.198 | 0.106 | 0.069 | 0.91 | 0.15 |
| barrier, warm start (gain 2) | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.199 | 0.141 | 0.022 | 0.99 | 0.06 |
| no barrier | 3 | 12, 101, 54 | 2.72 ± 2.17 % | 0.200 | 0.044 | 0.075 | 0.97 | 0.36 |
| no barrier, no gate | 3 | 0, 27, 121 | 2.41 ± 3.10 % | 0.195 | 0.027 | 0.171 | 0.84 | 0.37 |
| legacy loss, 300 steps | 3 | 0, 0, 1 | 0.02 ± 0.03 % | 0.151 | 0.098 | 0.178 | 0.01 | 0.22 |
| hand reflex in circuit, gain 6 | 1 | 0 | 0.00 ± 0.00 % | 0.200 | 0.183 | 0.049 | 1.00 | 0.00 |
| hand reflex in circuit, gain 2 | 1 | 0 | 0.00 ± 0.00 % | 0.200 | 0.088 | 0.025 | 1.00 | 0.21 |
| hand reflex, digital, gain 2 | 1 | 0 | 0.00 ± 0.00 % | 0.200 | 0.099 | 0.013 | 1.00 | 0.30 |

![tier 1](phase2_tier1.png)

## Tier 2: further ablations

| arm | seeds | collisions / 2048 (per seed) | collision rate mean ± std | speed (m/s) | min clearance (m) | quiet \|ω\| (rad/s) | cruise fraction | near-wall fraction |
|---|---|---|---|---|---|---|---|---|
| barrier, ungated turn | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.192 | 0.117 | 0.203 | 0.77 | 0.14 |
| barrier, no turn term | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.200 | 0.445 | 3.539 | 1.00 | 0.00 |
| barrier, w_cruise 30 | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.193 | 0.123 | 0.102 | 0.76 | 0.10 |
| barrier, gated cruise | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.184 | 0.127 | 0.060 | 0.62 | 0.14 |
| no barrier, margin 0.10 | 3 | 0, 1, 0 | 0.02 ± 0.03 % | 0.199 | 0.092 | 0.131 | 0.95 | 0.24 |
| spec clone, gain 2 | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.197 | 0.096 | 0.162 | 0.92 | 0.14 |
| spec clone, gain 4 | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.196 | 0.156 | 0.234 | 0.87 | 0.05 |

![tier 2](phase2_tier2.png)

## Acceptance test (reference: `hand_g6__rstd0.05__noise0.0__s0`)

| seed run | collisions | paired Δ (pp) | upper 95 % (pp) | speed | quiet \|ω\| | pass |
|---|---|---|---|---|---|---|
| B_random__s0 | 0 | +0.00 | +0.00 | 0.197 | 0.084 | yes |
| B_random__s1 | 0 | +0.00 | +0.00 | 0.197 | 0.121 | yes |
| B_random__s2 | 0 | +0.00 | +0.00 | 0.199 | 0.060 | yes |
| B_random__s3 | 0 | +0.00 | +0.00 | 0.198 | 0.037 | yes |
| B_random__s4 | 0 | +0.00 | +0.00 | 0.198 | 0.044 | yes |

**5 of 5 seeds pass** (goal: at least 4 of 5).

## Validation grid (val set 16 × 16, 150 steps, 2 seeds): sensitivity to the new constants

| variant | collisions (per seed) | speed | min clearance | quiet \|ω\| |
|---|---|---|---|---|
| blen0.02 | 0, 0 / 256 | 0.197 | 0.091 | 0.077 |
| blen0.05 | 0, 0 / 256 | 0.196 | 0.099 | 0.133 |
| default | 0, 0 / 256 | 0.197 | 0.098 | 0.128 |
| gate0.01 | 0, 0 / 256 | 0.197 | 0.093 | 0.093 |
| gate0.05 | 0, 0 / 256 | 0.196 | 0.089 | 0.096 |
| steps600 | 0, 0 / 256 | 0.196 | 0.093 | 0.032 |
| wturn0.3 | 0, 0 / 256 | 0.197 | 0.088 | 0.108 |
| wturn3 | 0, 0 / 256 | 0.195 | 0.089 | 0.045 |

## Confirmation under transient noise (train and eval at mismatch 0.05, noise 0.05)

| arm | seeds | collisions / 2048 (per seed) | collision rate mean ± std | speed (m/s) | min clearance (m) | quiet \|ω\| (rad/s) | cruise fraction | near-wall fraction |
|---|---|---|---|---|---|---|---|---|
| B_random_noise | 3 | 0, 0, 0 | 0.00 ± 0.00 % | 0.198 | 0.109 | 0.099 | 0.90 | 0.13 |

## Hand-reflex gain selection (validation set, eval only)

| gain | mismatch | collisions / 256 | min clearance | quiet \|ω\| |
|---|---|---|---|---|
| 2 | 0.05 | 0 | 0.084 | 0.026 |
| 3 | 0.05 | 0 | 0.119 | 0.031 |
| 4 | 0.05 | 0 | 0.143 | 0.037 |
| 6 | 0.05 | 0 | 0.176 | 0.049 |
| 8 | 0.05 | 0 | 0.198 | 0.058 |
| 2 | 0.3 | 20 | 0.071 | 0.024 |
| 3 | 0.3 | 8 | 0.106 | 0.031 |
| 4 | 0.3 | 4 | 0.130 | 0.038 |
| 6 | 0.3 | 0 | 0.163 | 0.049 |
| 8 | 0.3 | 0 | 0.186 | 0.058 |

Rule (pre-registered): the smallest gain with the fewest collisions at mismatch 0.3 is the Phase 3 hand baseline; gain 2 (the Oct 20 baseline) is kept as the historical row.
