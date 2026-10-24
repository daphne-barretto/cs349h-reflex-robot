# Phase 4: few-bit programming of the parameters (Oct 24, 2026)

DAC model: a signed b-bit converter over the parameter range [−10, 10] (two's complement, step 20 / 2^b, includes 0). Evaluation on `wall_avoid_v1` (2048 rollouts). `bits = 0` is the unrounded analog circuit. Trained rows: mean over seeds with per-seed collision counts.

| circuit | mismatch | bits | n | collisions per seed | collision rate (%) | speed (m/s) | min clearance (m) | quiet \|ω\| |
|---|---|---|---|---|---|---|---|---|
| hand reflex in circuit, gain 6, rounded | 0.05 | 0 | 1 | 0 | 0.00 | 0.200 | 0.183 | 0.049 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 2 | 1 | 0 | 0.00 | 0.200 | 0.168 | 0.043 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 3 | 1 | 0 | 0.00 | 0.200 | 0.168 | 0.043 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 4 | 1 | 0 | 0.00 | 0.200 | 0.187 | 0.050 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 5 | 1 | 0 | 0.00 | 0.200 | 0.187 | 0.050 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 6 | 1 | 0 | 0.00 | 0.200 | 0.183 | 0.048 |
| hand reflex in circuit, gain 6, rounded | 0.05 | 8 | 1 | 0 | 0.00 | 0.200 | 0.184 | 0.049 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 0 | 1 | 0 | 0.00 | 0.201 | 0.181 | 0.053 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 2 | 1 | 0 | 0.00 | 0.201 | 0.166 | 0.046 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 3 | 1 | 0 | 0.00 | 0.201 | 0.166 | 0.046 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 4 | 1 | 0 | 0.00 | 0.201 | 0.185 | 0.055 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 5 | 1 | 0 | 0.00 | 0.201 | 0.185 | 0.055 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 6 | 1 | 0 | 0.00 | 0.201 | 0.180 | 0.053 |
| hand reflex in circuit, gain 6, rounded | 0.3 | 8 | 1 | 0 | 0.00 | 0.201 | 0.182 | 0.053 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 0 | 1 | 0 | 0.00 | 0.200 | 0.088 | 0.025 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 2 | 1 | 2048 | 100.00 | 0.200 | -1.200 | 0.000 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 3 | 1 | 0 | 0.00 | 0.200 | 0.107 | 0.028 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 4 | 1 | 0 | 0.00 | 0.200 | 0.107 | 0.028 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 5 | 1 | 0 | 0.00 | 0.200 | 0.082 | 0.024 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 6 | 1 | 0 | 0.00 | 0.200 | 0.082 | 0.024 |
| hand reflex in circuit, gain 2, rounded | 0.05 | 8 | 1 | 0 | 0.00 | 0.200 | 0.089 | 0.025 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 0 | 1 | 33 | 1.61 | 0.201 | 0.086 | 0.027 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 2 | 1 | 2048 | 100.00 | 0.200 | -1.200 | 0.000 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 3 | 1 | 13 | 0.63 | 0.201 | 0.105 | 0.030 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 4 | 1 | 13 | 0.63 | 0.201 | 0.105 | 0.030 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 5 | 1 | 42 | 2.05 | 0.201 | 0.080 | 0.026 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 6 | 1 | 42 | 2.05 | 0.201 | 0.080 | 0.026 |
| hand reflex in circuit, gain 2, rounded | 0.3 | 8 | 1 | 31 | 1.51 | 0.201 | 0.087 | 0.027 |
| trained analog, rounded post hoc | 0.05 | 0 | 5 | 0, 0, 0, 0, 0 | 0.00 | 0.198 | 0.106 | 0.069 |
| trained analog, rounded post hoc | 0.05 | 2 | 5 | 2048, 2048, 2048, 2048, 2048 | 100.00 | 0.200 | -1.200 | 0.000 |
| trained analog, rounded post hoc | 0.05 | 3 | 5 | 50, 0, 0, 0, 50 | 0.98 | 0.203 | 0.070 | 0.024 |
| trained analog, rounded post hoc | 0.05 | 4 | 5 | 0, 0, 0, 0, 0 | 0.00 | 0.180 | 0.124 | 0.218 |
| trained analog, rounded post hoc | 0.05 | 5 | 5 | 0, 1, 0, 0, 0 | 0.01 | 0.198 | 0.091 | 0.039 |
| trained analog, rounded post hoc | 0.05 | 6 | 5 | 0, 0, 0, 0, 0 | 0.00 | 0.197 | 0.110 | 0.053 |
| trained analog, rounded post hoc | 0.05 | 8 | 5 | 0, 0, 0, 0, 0 | 0.00 | 0.197 | 0.101 | 0.033 |
| trained analog, rounded post hoc | 0.3 | 0 | 5 | 12, 21, 74, 28, 15 | 1.46 | 0.198 | 0.107 | 0.097 |
| trained analog, rounded post hoc | 0.3 | 2 | 5 | 2048, 2048, 2048, 2048, 2048 | 100.00 | 0.200 | -1.200 | 0.000 |
| trained analog, rounded post hoc | 0.3 | 3 | 5 | 424, 13, 64, 13, 424 | 9.16 | 0.203 | 0.067 | 0.024 |
| trained analog, rounded post hoc | 0.3 | 4 | 5 | 12, 86, 40, 86, 12 | 2.30 | 0.184 | 0.115 | 0.183 |
| trained analog, rounded post hoc | 0.3 | 5 | 5 | 6, 136, 243, 35, 12 | 4.22 | 0.199 | 0.090 | 0.085 |
| trained analog, rounded post hoc | 0.3 | 6 | 5 | 19, 38, 56, 16, 12 | 1.38 | 0.197 | 0.109 | 0.068 |
| trained analog, rounded post hoc | 0.3 | 8 | 5 | 15, 35, 80, 28, 16 | 1.70 | 0.197 | 0.100 | 0.059 |
| Shem b-bit, soft Gumbel, random init | 0.05 | 2 | 3 | 0, 0, 3 | 0.05 | 0.162 | 0.123 | 0.038 |
| Shem b-bit, soft Gumbel, random init | 0.05 | 3 | 3 | 0, 0, 0 | 0.00 | 0.173 | 0.088 | 0.016 |
| Shem b-bit, soft Gumbel, random init | 0.05 | 4 | 3 | 280, 84, 84 | 7.29 | 0.182 | 0.031 | 0.018 |
| Shem b-bit, soft Gumbel, random init | 0.05 | 6 | 3 | 0, 0, 0 | 0.00 | 0.183 | 0.365 | 1.179 |
| Shem b-bit, soft Gumbel, random init | 0.3 | 2 | 3 | 20, 2, 134 | 2.54 | 0.166 | 0.123 | 0.075 |
| Shem b-bit, soft Gumbel, random init | 0.3 | 3 | 3 | 19, 45, 53 | 1.90 | 0.174 | 0.085 | 0.019 |
| Shem b-bit, soft Gumbel, random init | 0.3 | 4 | 3 | 515, 361, 361 | 20.14 | 0.184 | 0.030 | 0.016 |
| Shem b-bit, soft Gumbel, random init | 0.3 | 6 | 3 | 51, 143, 32 | 3.68 | 0.185 | 0.344 | 1.184 |
| Shem b-bit, straight-through last third, random init | 0.05 | 2 | 3 | 0, 0, 3 | 0.05 | 0.157 | 0.121 | 0.025 |
| Shem b-bit, straight-through last third, random init | 0.05 | 3 | 3 | 0, 0, 0 | 0.00 | 0.173 | 0.088 | 0.016 |
| Shem b-bit, straight-through last third, random init | 0.05 | 4 | 3 | 2, 84, 84 | 2.77 | 0.181 | 0.035 | 0.018 |
| Shem b-bit, straight-through last third, random init | 0.05 | 6 | 3 | 71, 126, 0 | 3.21 | 0.175 | 0.299 | 0.796 |
| Shem b-bit, straight-through last third, random init | 0.3 | 2 | 3 | 17, 2, 134 | 2.49 | 0.162 | 0.121 | 0.107 |
| Shem b-bit, straight-through last third, random init | 0.3 | 3 | 3 | 19, 45, 53 | 1.90 | 0.174 | 0.085 | 0.019 |
| Shem b-bit, straight-through last third, random init | 0.3 | 4 | 3 | 225, 361, 361 | 15.42 | 0.183 | 0.035 | 0.015 |
| Shem b-bit, straight-through last third, random init | 0.3 | 6 | 3 | 256, 276, 53 | 9.52 | 0.176 | 0.278 | 0.789 |
| Shem b-bit, warm start from analog + straight-through | 0.05 | 2 | 3 | 0, 0, 0 | 0.00 | 0.193 | 0.206 | 0.072 |
| Shem b-bit, warm start from analog + straight-through | 0.05 | 3 | 3 | 0, 0, 0 | 0.00 | 0.196 | 0.140 | 0.037 |
| Shem b-bit, warm start from analog + straight-through | 0.05 | 4 | 3 | 0, 0, 0 | 0.00 | 0.201 | 0.102 | 0.040 |
| Shem b-bit, warm start from analog + straight-through | 0.05 | 6 | 3 | 0, 0, 0 | 0.00 | 0.198 | 0.106 | 0.047 |
| Shem b-bit, warm start from analog + straight-through | 0.3 | 2 | 3 | 0, 0, 3 | 0.05 | 0.194 | 0.201 | 0.075 |
| Shem b-bit, warm start from analog + straight-through | 0.3 | 3 | 3 | 0, 13, 2 | 0.24 | 0.196 | 0.137 | 0.040 |
| Shem b-bit, warm start from analog + straight-through | 0.3 | 4 | 3 | 101, 13, 20 | 2.18 | 0.201 | 0.098 | 0.041 |
| Shem b-bit, warm start from analog + straight-through | 0.3 | 6 | 3 | 15, 31, 57 | 1.68 | 0.198 | 0.104 | 0.068 |

![few-bit](phase4_fewbit.png)
