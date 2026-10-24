# Phase 3: robustness to mismatch and noise (Oct 24, 2026)

Evaluation set `wall_avoid_v1`: 64 mismatched hardware instances × 32 start poses (2048 rollouts) per run; rows with ideal hardware and no noise have 32 distinct rollouts. (c) and (d) use 3 training seeds; error bars are the std over seeds, or the 95 % cluster interval for the single hand runs. The dotted (c) rows are the clearance-matched follow-up (loss margin raised from 0.05 m), noise 0 only.

| controller | mismatch | noise | n runs | collision rate (%) mean ± std | speed (m/s) | min clearance (m) | quiet \|ω\| (rad/s) |
|---|---|---|---|---|---|---|---|
| (a) hand reflex, digital, gain 6 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.4 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.5 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.05 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.1 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.2 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.3 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.4 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.5 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (a) hand reflex, digital, gain 6 | 0.3 | 0.5 | 1 | 0.00 ± 0.00 | 0.200 | 0.190 | 0.039 |
| (b) hand reflex in circuit, gain 6 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.183 | 0.048 |
| (b) hand reflex in circuit, gain 6 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.183 | 0.049 |
| (b) hand reflex in circuit, gain 6 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.184 | 0.050 |
| (b) hand reflex in circuit, gain 6 | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.201 | 0.183 | 0.051 |
| (b) hand reflex in circuit, gain 6 | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.201 | 0.181 | 0.053 |
| (b) hand reflex in circuit, gain 6 | 0.4 | 0 | 1 | 0.15 ± 0.00 | 0.201 | 0.176 | 0.055 |
| (b) hand reflex in circuit, gain 6 | 0.5 | 0 | 1 | 6.98 ± 0.00 | 0.205 | 0.115 | 0.055 |
| (b) hand reflex in circuit, gain 6 | 0 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.183 | 0.065 |
| (b) hand reflex in circuit, gain 6 | 0.05 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.183 | 0.065 |
| (b) hand reflex in circuit, gain 6 | 0.1 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.184 | 0.066 |
| (b) hand reflex in circuit, gain 6 | 0.2 | 0.05 | 1 | 0.00 ± 0.00 | 0.201 | 0.183 | 0.068 |
| (b) hand reflex in circuit, gain 6 | 0.3 | 0.05 | 1 | 0.00 ± 0.00 | 0.201 | 0.181 | 0.070 |
| (b) hand reflex in circuit, gain 6 | 0.4 | 0.05 | 1 | 0.10 ± 0.00 | 0.201 | 0.176 | 0.071 |
| (b) hand reflex in circuit, gain 6 | 0.5 | 0.05 | 1 | 6.98 ± 0.00 | 0.205 | 0.117 | 0.071 |
| (b) hand reflex in circuit, gain 6 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.200 | 0.183 | 0.152 |
| (b) hand reflex in circuit, gain 6 | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.201 | 0.181 | 0.156 |
| (b) hand reflex in circuit, gain 6 | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.200 | 0.178 | 0.340 |
| (b) hand reflex in circuit, gain 6 | 0.3 | 0.5 | 1 | 0.10 ± 0.00 | 0.201 | 0.176 | 0.343 |
| (b') hand reflex in circuit, gain 2 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.087 | 0.024 |
| (b') hand reflex in circuit, gain 2 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.088 | 0.025 |
| (b') hand reflex in circuit, gain 2 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.200 | 0.088 | 0.026 |
| (b') hand reflex in circuit, gain 2 | 0.2 | 0 | 1 | 0.20 ± 0.00 | 0.200 | 0.088 | 0.027 |
| (b') hand reflex in circuit, gain 2 | 0.3 | 0 | 1 | 1.61 ± 0.00 | 0.201 | 0.086 | 0.027 |
| (b') hand reflex in circuit, gain 2 | 0.4 | 0 | 1 | 7.27 ± 0.00 | 0.201 | 0.081 | 0.027 |
| (b') hand reflex in circuit, gain 2 | 0.5 | 0 | 1 | 14.79 ± 0.00 | 0.202 | 0.062 | 0.025 |
| (b') hand reflex in circuit, gain 2 | 0 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.087 | 0.049 |
| (b') hand reflex in circuit, gain 2 | 0.05 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.088 | 0.049 |
| (b') hand reflex in circuit, gain 2 | 0.1 | 0.05 | 1 | 0.00 ± 0.00 | 0.200 | 0.088 | 0.049 |
| (b') hand reflex in circuit, gain 2 | 0.2 | 0.05 | 1 | 0.24 ± 0.00 | 0.200 | 0.088 | 0.050 |
| (b') hand reflex in circuit, gain 2 | 0.3 | 0.05 | 1 | 1.51 ± 0.00 | 0.201 | 0.086 | 0.050 |
| (b') hand reflex in circuit, gain 2 | 0.4 | 0.05 | 1 | 7.52 ± 0.00 | 0.201 | 0.081 | 0.050 |
| (b') hand reflex in circuit, gain 2 | 0.5 | 0.05 | 1 | 14.99 ± 0.00 | 0.202 | 0.062 | 0.048 |
| (b') hand reflex in circuit, gain 2 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.200 | 0.087 | 0.143 |
| (b') hand reflex in circuit, gain 2 | 0.3 | 0.2 | 1 | 1.76 ± 0.00 | 0.201 | 0.086 | 0.143 |
| (b') hand reflex in circuit, gain 2 | 0 | 0.5 | 1 | 0.05 ± 0.00 | 0.200 | 0.086 | 0.332 |
| (b') hand reflex in circuit, gain 2 | 0.3 | 0.5 | 1 | 2.30 ± 0.00 | 0.201 | 0.085 | 0.331 |
| (c) trained under mismatch + noise | 0 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.084 |
| (c) trained under mismatch + noise | 0.05 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.110 | 0.088 |
| (c) trained under mismatch + noise | 0.1 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.100 | 0.068 |
| (c) trained under mismatch + noise | 0.2 | 0 | 3 | 0.03 ± 0.03 | 0.197 | 0.113 | 0.086 |
| (c) trained under mismatch + noise | 0.3 | 0 | 3 | 0.23 ± 0.18 | 0.193 | 0.144 | 0.167 |
| (c) trained under mismatch + noise | 0.4 | 0 | 3 | 3.92 ± 1.39 | 0.203 | 0.128 | 0.209 |
| (c) trained under mismatch + noise | 0.5 | 0 | 3 | 13.08 ± 3.13 | 0.200 | 0.096 | 0.292 |
| (c) trained under mismatch + noise | 0 | 0.05 | 3 | 0.00 ± 0.00 | 0.197 | 0.107 | 0.102 |
| (c) trained under mismatch + noise | 0.05 | 0.05 | 3 | 0.00 ± 0.00 | 0.198 | 0.109 | 0.099 |
| (c) trained under mismatch + noise | 0.1 | 0.05 | 3 | 0.00 ± 0.00 | 0.198 | 0.111 | 0.104 |
| (c) trained under mismatch + noise | 0.2 | 0.05 | 3 | 0.03 ± 0.03 | 0.198 | 0.120 | 0.122 |
| (c) trained under mismatch + noise | 0.3 | 0.05 | 3 | 0.24 ± 0.13 | 0.197 | 0.133 | 0.150 |
| (c) trained under mismatch + noise | 0.4 | 0.05 | 3 | 3.50 ± 1.49 | 0.202 | 0.150 | 0.286 |
| (c) trained under mismatch + noise | 0.5 | 0.05 | 3 | 9.54 ± 2.44 | 0.225 | 0.136 | 0.440 |
| (c) trained under mismatch + noise | 0 | 0.2 | 3 | 0.00 ± 0.00 | 0.197 | 0.102 | 0.176 |
| (c) trained under mismatch + noise | 0.3 | 0.2 | 3 | 0.54 ± 0.00 | 0.197 | 0.109 | 0.172 |
| (c) trained under mismatch + noise | 0 | 0.5 | 3 | 0.02 ± 0.03 | 0.197 | 0.089 | 0.298 |
| (c) trained under mismatch + noise | 0.3 | 0.5 | 3 | 0.72 ± 0.03 | 0.196 | 0.111 | 0.320 |
| (d) trained ideally, evaluated mismatched | 0 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.084 |
| (d) trained ideally, evaluated mismatched | 0.05 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.108 | 0.085 |
| (d) trained ideally, evaluated mismatched | 0.1 | 0 | 3 | 0.00 ± 0.00 | 0.198 | 0.109 | 0.087 |
| (d) trained ideally, evaluated mismatched | 0.2 | 0 | 3 | 0.18 ± 0.20 | 0.198 | 0.110 | 0.101 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0 | 3 | 2.05 ± 1.86 | 0.198 | 0.112 | 0.135 |
| (d) trained ideally, evaluated mismatched | 0.4 | 0 | 3 | 10.35 ± 4.65 | 0.197 | 0.109 | 0.174 |
| (d) trained ideally, evaluated mismatched | 0.5 | 0 | 3 | 18.17 ± 4.58 | 0.198 | 0.091 | 0.212 |
| (d) trained ideally, evaluated mismatched | 0 | 0.05 | 3 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.099 |
| (d) trained ideally, evaluated mismatched | 0.05 | 0.05 | 3 | 0.00 ± 0.00 | 0.198 | 0.108 | 0.100 |
| (d) trained ideally, evaluated mismatched | 0.1 | 0.05 | 3 | 0.00 ± 0.00 | 0.198 | 0.109 | 0.102 |
| (d) trained ideally, evaluated mismatched | 0.2 | 0.05 | 3 | 0.18 ± 0.23 | 0.198 | 0.110 | 0.115 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.05 | 3 | 2.10 ± 1.83 | 0.198 | 0.111 | 0.148 |
| (d) trained ideally, evaluated mismatched | 0.4 | 0.05 | 3 | 10.35 ± 4.57 | 0.198 | 0.108 | 0.187 |
| (d) trained ideally, evaluated mismatched | 0.5 | 0.05 | 3 | 18.10 ± 4.50 | 0.199 | 0.089 | 0.224 |
| (d) trained ideally, evaluated mismatched | 0 | 0.2 | 3 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.224 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.2 | 3 | 2.25 ± 2.05 | 0.198 | 0.109 | 0.267 |
| (d) trained ideally, evaluated mismatched | 0 | 0.5 | 3 | 0.00 ± 0.00 | 0.198 | 0.098 | 0.491 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.5 | 3 | 4.10 ± 3.20 | 0.198 | 0.099 | 0.519 |
| (c) trained, margin 0.10 m | 0 | 0 | 3 | 0.00 ± 0.00 | 0.195 | 0.149 | 0.129 |
| (c) trained, margin 0.10 m | 0.3 | 0 | 3 | 0.02 ± 0.03 | 0.189 | 0.180 | 0.164 |
| (c) trained, margin 0.10 m | 0.4 | 0 | 3 | 1.16 ± 0.44 | 0.194 | 0.198 | 0.335 |
| (c) trained, margin 0.10 m | 0.5 | 0 | 3 | 6.90 ± 1.53 | 0.193 | 0.204 | 0.471 |
| (c) trained, margin 0.15 m | 0 | 0 | 3 | 0.00 ± 0.00 | 0.193 | 0.197 | 0.185 |
| (c) trained, margin 0.15 m | 0.3 | 0 | 3 | 0.00 ± 0.00 | 0.188 | 0.232 | 0.241 |
| (c) trained, margin 0.15 m | 0.4 | 0 | 3 | 0.26 ± 0.12 | 0.196 | 0.259 | 0.523 |
| (c) trained, margin 0.15 m | 0.5 | 0 | 3 | 3.08 ± 0.42 | 0.187 | 0.312 | 0.855 |

![phase3_collisions_vs_mismatch](phase3_collisions_vs_mismatch.png)
![phase3_collisions_vs_noise](phase3_collisions_vs_noise.png)
![phase3_speed_vs_mismatch](phase3_speed_vs_mismatch.png)
![phase3_speed_vs_noise](phase3_speed_vs_noise.png)
![phase3_quiet_turn_vs_mismatch](phase3_quiet_turn_vs_mismatch.png)
![phase3_quiet_turn_vs_noise](phase3_quiet_turn_vs_noise.png)
![phase3_clearance_vs_mismatch](phase3_clearance_vs_mismatch.png)
![phase3_clearance_vs_noise](phase3_clearance_vs_noise.png)
