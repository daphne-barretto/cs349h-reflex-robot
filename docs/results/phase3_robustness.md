# Phase 3: robustness to mismatch and noise (Oct 24, 2026)

Evaluation set `wall_avoid_v1`: 64 mismatched hardware instances × 32 start poses (2048 rollouts) per run; rows with ideal hardware and no noise have 32 distinct rollouts. (c) and (d) use 5 training seeds (the margin follow-up rows use 3); error bars are the std over seeds, or the 95 % cluster interval for the single hand runs. The dotted (c) rows are the clearance-matched follow-up (loss margin raised from 0.05 m), noise 0 only.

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
| (c) trained under mismatch + noise | 0 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.073 |
| (c) trained under mismatch + noise | 0.05 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.106 | 0.069 |
| (c) trained under mismatch + noise | 0.1 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.103 | 0.063 |
| (c) trained under mismatch + noise | 0.2 | 0 | 5 | 0.04 ± 0.02 | 0.198 | 0.109 | 0.075 |
| (c) trained under mismatch + noise | 0.3 | 0 | 5 | 0.21 ± 0.14 | 0.192 | 0.138 | 0.153 |
| (c) trained under mismatch + noise | 0.4 | 0 | 5 | 6.23 ± 5.10 | 0.197 | 0.126 | 0.245 |
| (c) trained under mismatch + noise | 0.5 | 0 | 5 | 11.59 ± 3.10 | 0.199 | 0.122 | 0.335 |
| (c) trained under mismatch + noise | 0 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.109 | 0.107 |
| (c) trained under mismatch + noise | 0.05 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.105 | 0.086 |
| (c) trained under mismatch + noise | 0.1 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.106 | 0.087 |
| (c) trained under mismatch + noise | 0.2 | 0.05 | 5 | 0.04 ± 0.02 | 0.198 | 0.115 | 0.102 |
| (c) trained under mismatch + noise | 0.3 | 0.05 | 5 | 0.21 ± 0.11 | 0.194 | 0.130 | 0.131 |
| (c) trained under mismatch + noise | 0.4 | 0.05 | 5 | 5.16 ± 4.31 | 0.203 | 0.128 | 0.220 |
| (c) trained under mismatch + noise | 0.5 | 0.05 | 5 | 11.60 ± 3.32 | 0.213 | 0.125 | 0.367 |
| (c) trained under mismatch + noise | 0 | 0.2 | 5 | 0.00 ± 0.00 | 0.197 | 0.102 | 0.175 |
| (c) trained under mismatch + noise | 0.3 | 0.2 | 5 | 0.56 ± 0.04 | 0.193 | 0.114 | 0.173 |
| (c) trained under mismatch + noise | 0 | 0.5 | 5 | 0.01 ± 0.02 | 0.197 | 0.092 | 0.299 |
| (c) trained under mismatch + noise | 0.3 | 0.5 | 5 | 0.72 ± 0.21 | 0.193 | 0.108 | 0.304 |
| (d) trained ideally, evaluated mismatched | 0 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.073 |
| (d) trained ideally, evaluated mismatched | 0.05 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.074 |
| (d) trained ideally, evaluated mismatched | 0.1 | 0 | 5 | 0.00 ± 0.00 | 0.198 | 0.108 | 0.075 |
| (d) trained ideally, evaluated mismatched | 0.2 | 0 | 5 | 0.13 ± 0.16 | 0.198 | 0.109 | 0.085 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0 | 5 | 1.57 ± 1.47 | 0.198 | 0.109 | 0.106 |
| (d) trained ideally, evaluated mismatched | 0.4 | 0 | 5 | 9.29 ± 3.61 | 0.198 | 0.105 | 0.131 |
| (d) trained ideally, evaluated mismatched | 0.5 | 0 | 5 | 17.22 ± 3.65 | 0.199 | 0.085 | 0.156 |
| (d) trained ideally, evaluated mismatched | 0 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.091 |
| (d) trained ideally, evaluated mismatched | 0.05 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.108 | 0.091 |
| (d) trained ideally, evaluated mismatched | 0.1 | 0.05 | 5 | 0.00 ± 0.00 | 0.198 | 0.108 | 0.093 |
| (d) trained ideally, evaluated mismatched | 0.2 | 0.05 | 5 | 0.13 ± 0.17 | 0.198 | 0.109 | 0.102 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.05 | 5 | 1.62 ± 1.46 | 0.198 | 0.108 | 0.122 |
| (d) trained ideally, evaluated mismatched | 0.4 | 0.05 | 5 | 9.29 ± 3.55 | 0.198 | 0.104 | 0.146 |
| (d) trained ideally, evaluated mismatched | 0.5 | 0.05 | 5 | 17.25 ± 3.53 | 0.200 | 0.085 | 0.170 |
| (d) trained ideally, evaluated mismatched | 0 | 0.2 | 5 | 0.00 ± 0.00 | 0.198 | 0.107 | 0.213 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.2 | 5 | 1.78 ± 1.59 | 0.198 | 0.107 | 0.240 |
| (d) trained ideally, evaluated mismatched | 0 | 0.5 | 5 | 0.01 ± 0.02 | 0.197 | 0.098 | 0.473 |
| (d) trained ideally, evaluated mismatched | 0.3 | 0.5 | 5 | 3.23 ± 2.56 | 0.198 | 0.098 | 0.490 |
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
