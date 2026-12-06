# Reflex 2 (ledge avoidance): results

## Stage A: task validity and hand designs (validation set `ledge_val_v1`, evaluation only)

Per-encounter outcome of the first encounter of each approach pose (success = resumed cruising within 8 s heading >= 100 deg from the edge, no fall, no re-onset); fall rate over all rollouts. Selection rule: max success, then fewest falls, then heading change in 145-215 deg, then smallest w_hh.

| family | design | mismatch | encounters | success | fell | stalled | wrong heading | fall rate | heading change (deg) | min wheel margin (cm) | quiet speed | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D0 | k_r 2, k_t 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 3.7 | 0.200 | **yes** |
| D0 | k_r 2, k_t 1 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.4 | 0.200 |  |
| D0 | k_r 4, k_t 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 3.8 | 0.200 |  |
| D0 | k_r 4, k_t 1 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.4 | 0.200 |  |
| D0 | k_r 8, k_t 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 3.9 | 0.200 |  |
| D0 | k_r 8, k_t 1 | 0 | 192 | 0.000 | 0.000 | 0.083 | 0.917 | 0.000 | -23 | 0.6 | 0.200 |  |
| D0 | k_r 8, k_t 4 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.5 | 0.200 |  |
| D0 | k_r 2, k_t 4 | 0 | 192 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | -34 | -5.9 | 0.200 |  |
| D0 | k_r 4, k_t 4 | 0 | 192 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | -31 | -4.2 | 0.200 |  |
| D1 | T_rev 0.6, T_turn 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -29 | 2.5 | 0.200 | **yes** |
| D1 | T_rev 0.6, T_turn 2 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -36 | 2.7 | 0.200 |  |
| D1 | T_rev 1, T_turn 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -29 | 3.1 | 0.200 |  |
| D1 | T_rev 1, T_turn 2 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -36 | 3.7 | 0.200 |  |
| D1 | T_rev 0.6, T_turn 1.2 | 0 | 192 | 0.667 | 0.000 | 0.000 | 0.333 | 0.000 | -22 | 2.5 | 0.200 |  |
| D1 | T_rev 1, T_turn 1.2 | 0 | 192 | 0.667 | 0.000 | 0.000 | 0.333 | 0.000 | -22 | 3.4 | 0.200 |  |
| A0 | g0 10, kt0 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 3.6 | 0.200 | **yes** |
| A0 | g0 10, kt0 1 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | -15 | 1.9 | 0.200 |  |
| A0 | g0 10, kt0 2 | 0 | 192 | 0.000 | 0.000 | 0.417 | 0.583 | 0.000 | -23 | 0.7 | 0.200 |  |
| A0 | g0 10, kt0 4 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.5 | 0.200 |  |
| A0 | g0 4, kt0 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0 | 3.3 | 0.200 |  |
| A0 | g0 4, kt0 1 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.5 | 0.200 |  |
| A0 | g0 4, kt0 2 | 0 | 192 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | -21 | 0.6 | 0.200 |  |
| A0 | g0 4, kt0 4 | 0 | 192 | 0.000 | 1.000 | 0.000 | 0.000 | 0.938 | -48 | -3.7 | 0.200 |  |
| A0w | w_RR 0.95, w_LL 0 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -212 | 1.1 | 0.195 | **yes** |
| A0w | w_RR 0.9, w_LL 0 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -169 | 1.0 | 0.199 |  |
| A0w | w_RR 0.95, w_LL 0.3 | 0 | 192 | 0.917 | 0.000 | 0.083 | 0.000 | 0.000 | -200 | 1.0 | 0.195 |  |
| A0w | w_RR 0.9, w_LL 0.3 | 0 | 192 | 0.917 | 0.000 | 0.000 | 0.083 | 0.000 | -158 | 1.0 | 0.199 |  |
| A0w | w_RR 0.98, w_LL 0.3 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | -265 | 1.0 | 0.190 |  |
| A0w | w_RR 0.98, w_LL 0 | 0 | 192 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | -283 | 1.1 | 0.190 |  |
| A0w | w_RR 0.9, w_LL 0 | 0.05 | 192 | 0.958 | 0.000 | 0.000 | 0.042 | 0.000 | -163 | 1.0 | 0.199 |  |
| A0w | w_RR 0.9, w_LL 0.3 | 0.05 | 192 | 0.943 | 0.000 | 0.005 | 0.052 | 0.000 | -151 | 0.9 | 0.199 |  |
| A0w | w_RR 0.95, w_LL 0 | 0.05 | 190 | 0.747 | 0.000 | 0.226 | 0.026 | 0.000 | -208 | 1.0 | 0.196 |  |
| A0w | w_RR 0.95, w_LL 0.3 | 0.05 | 191 | 0.707 | 0.000 | 0.262 | 0.031 | 0.000 | -194 | 1.0 | 0.196 |  |
| A0w | w_RR 0.98, w_LL 0 | 0.05 | 187 | 0.556 | 0.000 | 0.428 | 0.016 | 0.000 | -248 | 1.0 | 0.194 |  |
| A0w | w_RR 0.98, w_LL 0.3 | 0.05 | 190 | 0.537 | 0.000 | 0.453 | 0.011 | 0.000 | -232 | 1.0 | 0.194 |  |
| A1 | w_hh 0.8, G 8, B 1.3 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -154 | 2.2 | 0.200 | **yes** |
| A1 | w_hh 0.85, G 4, B 1.3 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -179 | 2.2 | 0.199 |  |
| A1 | w_hh 0.85, G 4, B 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -157 | 2.3 | 0.200 |  |
| A1 | w_hh 0.85, G 8, B 1.3 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -162 | 2.8 | 0.199 |  |
| A1 | w_hh 0.9, G 4, B 1.3 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -208 | 2.1 | 0.196 |  |
| A1 | w_hh 0.9, G 4, B 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -180 | 2.8 | 0.197 |  |
| A1 | w_hh 0.9, G 8, B 1.3 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -211 | 3.5 | 0.196 |  |
| A1 | w_hh 0.9, G 8, B 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -181 | 3.5 | 0.196 |  |
| A1 | w_hh 0.85, G 8, B 1.6 | 0 | 192 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | -139 | 2.8 | 0.200 |  |
| A1 | w_hh 0.8, G 4, B 1.3 | 0 | 192 | 0.917 | 0.000 | 0.000 | 0.083 | 0.000 | -146 | 1.9 | 0.200 |  |
| A1 | w_hh 0.8, G 4, B 1.6 | 0 | 192 | 0.917 | 0.000 | 0.000 | 0.083 | 0.000 | -133 | 2.0 | 0.200 |  |
| A1 | w_hh 0.8, G 8, B 1.6 | 0 | 192 | 0.917 | 0.000 | 0.000 | 0.083 | 0.000 | -135 | 2.3 | 0.200 |  |
| A1 | w_hh 0.8, G 4, B 1.6 | 0.05 | 192 | 0.969 | 0.000 | 0.000 | 0.031 | 0.000 | -133 | 1.9 | 0.200 |  |
| A1 | w_hh 0.8, G 4, B 1.3 | 0.05 | 192 | 0.953 | 0.000 | 0.000 | 0.047 | 0.000 | -147 | 1.7 | 0.200 |  |
| A1 | w_hh 0.8, G 8, B 1.3 | 0.05 | 192 | 0.953 | 0.000 | 0.000 | 0.047 | 0.000 | -148 | 2.5 | 0.200 |  |
| A1 | w_hh 0.85, G 4, B 1.6 | 0.05 | 190 | 0.953 | 0.000 | 0.000 | 0.047 | 0.000 | -155 | 2.3 | 0.198 |  |
| A1 | w_hh 0.85, G 8, B 1.6 | 0.05 | 190 | 0.942 | 0.000 | 0.000 | 0.058 | 0.000 | -154 | 2.8 | 0.198 |  |
| A1 | w_hh 0.85, G 4, B 1.3 | 0.05 | 190 | 0.910 | 0.000 | 0.000 | 0.089 | 0.000 | -177 | 2.1 | 0.198 |  |
| A1 | w_hh 0.85, G 8, B 1.3 | 0.05 | 186 | 0.903 | 0.000 | 0.005 | 0.091 | 0.000 | -174 | 2.7 | 0.198 |  |
| A1 | w_hh 0.8, G 8, B 1.6 | 0.05 | 192 | 0.896 | 0.000 | 0.000 | 0.104 | 0.000 | -131 | 2.6 | 0.200 |  |
| A1 | w_hh 0.9, G 8, B 1.6 | 0.05 | 192 | 0.734 | 0.000 | 0.250 | 0.016 | 0.000 | -204 | 3.2 | 0.198 |  |
| A1 | w_hh 0.9, G 4, B 1.6 | 0.05 | 192 | 0.729 | 0.000 | 0.250 | 0.021 | 0.000 | -206 | 2.6 | 0.198 |  |
| A1 | w_hh 0.9, G 4, B 1.3 | 0.05 | 192 | 0.719 | 0.000 | 0.250 | 0.031 | 0.000 | -240 | 2.2 | 0.199 |  |
| A1 | w_hh 0.9, G 8, B 1.3 | 0.05 | 192 | 0.708 | 0.000 | 0.250 | 0.042 | 0.000 | -236 | 3.0 | 0.198 |  |

**H1 (task validity):** best memoryless D0 success 0.00, fall rate 0.000; best digital timer D1 success 1.00, fall rate 0.000 -> **supported**.

### Per-encounter success by |approach angle| (selected design per family)

| family | 0-15 deg (n) | 15-30 deg (n) | 30-45 deg (n) |
|---|---|---|---|
| D0 | 0.00 / fell 0.00 (80) | 0.00 / fell 0.00 (64) | 0.00 / fell 0.00 (48) |
| D1 | 1.00 / fell 0.00 (80) | 1.00 / fell 0.00 (64) | 1.00 / fell 0.00 (48) |
| A0 | 0.00 / fell 0.00 (80) | 0.00 / fell 0.00 (64) | 0.00 / fell 0.00 (48) |
| A0w | 1.00 / fell 0.00 (80) | 1.00 / fell 0.00 (64) | 1.00 / fell 0.00 (48) |
| A1 | 1.00 / fell 0.00 (80) | 1.00 / fell 0.00 (64) | 1.00 / fell 0.00 (48) |

## Stage B, stage 1: 300 steps at w_turn 5 (5 % mismatch, evaluation set `ledge_v1`)

| arm | seeds | success per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) | heading change (deg) |
|---|---|---|---|---|---|---|---|
| T0 | 5 | 0.94, 0.00, 0.00, 0.00, 0.89 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.179 | 0.331 | 4.0 | -172 |
| T1 | 5 | 0.00, 0.00, 0.00, 0.28, 0.94 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.178 | 0.348 | 4.1 | -16 |
| T1_600 | 2 | 0.00, 0.69 | 0.000, 0.000 | 0.184 | 0.297 | 2.6 | -52 |
| T1w | 5 | 0.12, 0.00, 0.00, 0.00, 0.86 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.184 | 0.332 | 5.0 | -54 |
| T2 | 5 | 0.90, 0.91, 0.89, 0.65, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.181 | 0.313 | 2.5 | 29 |

### Trained parameters: where the memory sits

| run | w[hidden0->hidden0] | w[motorL->motorL] | w[motorR->motorR] | max |g| | max |w| |
|---|---|---|---|---|---|
| T0__s0 | nan | -1.24 | 0.22 | 4.25 | 1.24 |
| T0__s1 | nan | -1.00 | 0.03 | 3.92 | 1.00 |
| T0__s2 | nan | -0.92 | 0.25 | 4.64 | 0.92 |
| T0__s3 | nan | -0.95 | 0.15 | 5.60 | 1.00 |
| T0__s4 | nan | -1.41 | 0.23 | 3.89 | 1.41 |
| T1__s0 | 0.25 | -1.40 | -0.12 | 6.35 | 1.52 |
| T1__s1 | -0.06 | -0.09 | -1.69 | 5.36 | 1.69 |
| T1__s2 | -0.69 | 0.33 | -1.14 | 5.41 | 1.51 |
| T1__s3 | -0.64 | -1.76 | 0.04 | 4.80 | 1.76 |
| T1__s4 | -0.66 | -1.47 | -0.17 | 4.21 | 1.78 |
| T1_600__s0 | 0.18 | -1.52 | -0.10 | 9.87 | 1.95 |
| T1_600__s1 | -0.01 | -0.18 | -1.87 | 8.74 | 1.87 |
| T1w__s0 | -0.04 | -0.14 | -2.88 | 16.79 | 3.43 |
| T1w__s1 | 0.02 | -1.58 | -0.83 | 16.44 | 3.33 |
| T1w__s2 | 0.28 | -1.44 | -0.87 | 17.53 | 3.83 |
| T1w__s3 | 0.75 | -1.03 | -0.58 | 16.39 | 3.33 |
| T1w__s4 | 0.25 | 0.18 | -3.00 | 14.35 | 3.02 |
| T2__s0 | 0.03 | -0.18 | -1.13 | 5.66 | 1.33 |
| T2__s1 | 0.22 | -0.02 | -1.13 | 5.99 | 1.34 |
| T2__s2 | -1.15 | -1.45 | -0.10 | 6.90 | 1.55 |
| T2__s3 | -1.39 | -1.28 | -0.01 | 4.90 | 2.18 |
| T2__s4 | -0.09 | 0.04 | -1.46 | 4.00 | 1.46 |

## Stage B, stage 2: + 150 steps at w_turn 20 from the stage-1 parameters (`train.finetune`)

| arm | seeds | success per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) | heading change (deg) |
|---|---|---|---|---|---|---|---|
| T0 | 5 | 0.86, 0.88, 0.97, 0.89, 0.95 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.196 | 0.098 | 1.0 | -137 |
| T1 | 5 | 0.90, 0.87, 0.90, 0.87, 0.86 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.198 | 0.109 | 1.1 | -28 |
| T1w | 5 | 0.90, 0.00, 0.93, 0.95, 0.89 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.181 | 0.243 | 3.2 | -42 |
| T2 | 5 | 0.96, 0.89, 0.00, 0.90, 0.99 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.179 | 0.262 | 3.6 | 17 |

### Trained parameters: where the memory sits

| run | w[hidden0->hidden0] | w[motorL->motorL] | w[motorR->motorR] | max |g| | max |w| |
|---|---|---|---|---|---|
| T0__s0 | nan | -0.98 | 0.45 | 8.19 | 0.98 |
| T0__s1 | nan | -0.97 | 0.29 | 7.55 | 0.97 |
| T0__s2 | nan | -0.17 | 0.74 | 8.69 | 0.74 |
| T0__s3 | nan | -0.24 | 0.43 | 9.74 | 0.89 |
| T0__s4 | nan | -1.17 | 0.52 | 8.06 | 1.17 |
| T1__s0 | 0.38 | -1.67 | -0.22 | 10.77 | 2.00 |
| T1__s1 | 0.04 | -0.27 | -1.80 | 9.36 | 1.80 |
| T1__s2 | -0.57 | 0.41 | -1.15 | 9.04 | 1.59 |
| T1__s3 | -0.65 | -1.95 | 0.42 | 8.82 | 1.95 |
| T1__s4 | -0.45 | -1.67 | 0.32 | 8.18 | 2.17 |
| T1w__s0 | -0.33 | 0.35 | -3.21 | 21.04 | 3.63 |
| T1w__s1 | 0.66 | -1.01 | -0.77 | 20.68 | 3.46 |
| T1w__s2 | 0.78 | -1.25 | -1.11 | 21.50 | 3.82 |
| T1w__s3 | 0.92 | -0.81 | -0.70 | 19.96 | 3.75 |
| T1w__s4 | 0.03 | 0.44 | -2.88 | 18.90 | 3.23 |
| T2__s0 | -0.19 | -0.06 | -1.09 | 9.83 | 1.31 |
| T2__s1 | 0.13 | 0.01 | -0.88 | 10.22 | 1.69 |
| T2__s2 | -1.37 | -0.60 | -0.22 | 10.40 | 2.14 |
| T2__s3 | -1.14 | -0.97 | 0.18 | 8.77 | 1.93 |
| T2__s4 | 0.17 | 0.04 | -1.54 | 7.41 | 1.73 |

## Loss tier 1 (validation set, 150 steps, w_turn 5 unless varied)

| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|
| barrier5 | 0.00, 0.33 | 1.00, 0.44 | 0.000, 0.000 | 0.140 | 0.322 | 17.6, 1.6 |
| default | 0.00, 0.31, 0.00 | 1.00, 0.68, 1.00 | 0.000, 0.000, 0.000 | 0.166 | 0.391 | 7.5, 2.5, 5.4 |
| gate_T2.5 | 0.00, 0.88 | 1.00, 0.12 | 0.000, 0.000 | 0.144 | 0.348 | 17.6, 2.1 |
| no_gate | 0.06, 0.00 | 0.86, 1.00 | 0.062, 0.000 | 0.148 | 0.429 | 3.0, 7.3 |
| no_latch | 0.01, 0.00 | 0.01, 0.00 | 0.715, 1.000 | 0.184 | 0.145 | -0.7, -8.5 |
| w_turn1 | 0.00, 0.00 | 1.00, 0.78 | 0.000, 0.055 | 0.144 | 1.002 | 25.6, 18.1 |
| w_turn10 | 0.00, 1.00 | 1.00, 0.00 | 0.000, 0.000 | 0.138 | 0.241 | 9.3, 1.3 |

## Loss tier 2: turn weight alone (validation set, 300 steps)

| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|
| w_turn10 | 0.31, 1.00, 0.91 | 0.00, 0.00, 0.00 | 0.477, 0.000, 0.000 | 0.180 | 0.117 | -3.6, 1.2, 1.1 |
| w_turn100 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.055 | 0.037 | 11.7, 11.6, 11.7 |
| w_turn20 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.059 | 0.109 | 11.6, 11.8, 11.5 |
| w_turn50 | nan, 0.00, 0.00 | nan, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.054 | 0.031 | 12.9, 12.0, 11.6 |

## Loss tier 3: two-stage, 150 steps at w_turn 5 then 150 steps at the stated weight (validation set)

| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|
| ft10 | 0.45, 1.00, 1.00 | 0.54, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.177 | 0.240 | 5.3, 2.3, 1.0 |
| ft20 | 0.92, 1.00, 0.00 | 0.00, 0.00, 1.00 | 0.000, 0.000, 0.000 | 0.178 | 0.233 | 1.1, 2.5, 3.0 |
| ft50 | 0.56, 1.00, 0.12 | 0.44, 0.00, 0.88 | 0.000, 0.000, 0.000 | 0.181 | 0.211 | 3.5, 1.2, 2.9 |

## Loss tier 4, stage 1: barrier / latch variants, 150 steps at w_turn 5 (validation set)

| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|
| barrier5 | 0.00, 0.33, 0.00 | 1.00, 0.44, 1.00 | 0.000, 0.000, 0.000 | 0.138 | 0.411 | 17.6, 1.6, 10.9 |
| barrier_len8 | 0.00, 0.65, 0.12 | 1.00, 0.35, 0.88 | 0.000, 0.000, 0.000 | 0.158 | 0.364 | 18.6, 2.3, 2.5 |
| default | 0.00, 0.31, 0.00 | 1.00, 0.68, 1.00 | 0.000, 0.000, 0.000 | 0.166 | 0.391 | 7.5, 2.5, 5.4 |
| latch40 | 0.00, 0.22, 0.00 | 1.00, 0.00, 1.00 | 0.000, 0.000, 0.000 | 0.153 | 0.253 | 17.1, 0.9, 5.3 |
| latch_len6 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.127 | 0.520 | 14.5, 3.4, 14.0 |

## Loss tier 4, stage 2: + 150 steps at w_turn 20 (validation set); does a stronger barrier buy margin?

| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|
| barrier5 | 1.00, 0.88, 1.00 | 0.00, 0.12, 0.00 | 0.000, 0.000, 0.000 | 0.180 | 0.214 | 1.4, 2.4, 1.0 |
| barrier_len8 | 0.99, 1.00, 1.00 | 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.190 | 0.127 | 1.1, 1.5, 1.1 |
| default | 0.92, 1.00, 0.00 | 0.00, 0.00, 1.00 | 0.000, 0.000, 0.000 | 0.178 | 0.233 | 1.1, 2.5, 3.0 |
| latch40 | 0.67, 1.00, 0.00 | 0.32, 0.00, 1.00 | 0.000, 0.000, 0.000 | 0.147 | 0.213 | 5.7, 1.2, 11.0 |
| latch_len6 | 0.00, 0.00, nan | 1.00, 1.00, nan | 0.000, 0.000, 0.000 | 0.061 | 0.091 | 8.8, 14.8, 13.5 |

## Stage C: robustness over mismatch x noise (evaluation set `ledge_v1`, 2048 rollouts per run)

(c) = stage 1 in the noise-free cell of the same mismatch (300 steps, w_turn 5) + stage 2 in the cell itself (150 steps, w_turn 20); (d) = the two-stage circuit of the ideal cell evaluated everywhere; T1 (c) and (d): 5 seeds in every cell; T0 (c0) and (d0): the seeds in the "n runs" column. Hand designs as selected in Stage A; the digital references are hardware independent.

| controller | mismatch | noise | n runs | fall rate (%) mean ± err | success mean ± err | min wheel margin (cm) | quiet \|ω\| (rad/s) | quiet speed |
|---|---|---|---|---|---|---|---|---|
| (a) digital timer D1 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.5 | 0 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.05 | 0.2 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.05 | 0.5 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a) digital timer D1 | 0.3 | 0.5 | 1 | 0.00 ± 0.00 | 0.962 ± 0.052 | 2.5 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.5 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.05 | 0.2 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.05 | 0.5 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (a') digital memoryless D0 | 0.3 | 0.5 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.6 | 0.000 | 0.200 |
| (b) hand analog timer A1 in circuit | 0 | 0 | 1 | 0.00 ± 0.00 | 0.981 ± 0.037 | 2.2 | 0.001 | 0.200 |
| (b) hand analog timer A1 in circuit | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.900 ± 0.065 | 2.5 | 0.003 | 0.200 |
| (b) hand analog timer A1 in circuit | 0.1 | 0 | 1 | 1.66 ± 3.25 | 0.728 ± 0.128 | 2.1 | 0.003 | 0.199 |
| (b) hand analog timer A1 in circuit | 0.2 | 0 | 1 | 8.20 ± 7.71 | 0.588 ± 0.138 | 0.3 | 0.006 | 0.195 |
| (b) hand analog timer A1 in circuit | 0.3 | 0 | 1 | 6.20 ± 6.75 | 0.429 ± 0.151 | 0.4 | 0.007 | 0.193 |
| (b) hand analog timer A1 in circuit | 0.5 | 0 | 1 | 18.90 ± 12.43 | 0.283 ± 0.149 | -0.2 | 0.015 | 0.191 |
| (b) hand analog timer A1 in circuit | 0 | 0.2 | 1 | 0.05 ± 0.10 | 0.270 ± 0.028 | 3.7 | 0.408 | 0.198 |
| (b) hand analog timer A1 in circuit | 0.05 | 0.2 | 1 | 0.10 ± 0.13 | 0.258 ± 0.027 | 3.9 | 0.414 | 0.198 |
| (b) hand analog timer A1 in circuit | 0.3 | 0.2 | 1 | 2.49 ± 2.12 | 0.208 ± 0.071 | 5.1 | 0.425 | 0.181 |
| (b) hand analog timer A1 in circuit | 0 | 0.5 | 1 | 1.12 ± 0.50 | 0.010 ± 0.005 | 4.5 | 0.639 | 0.201 |
| (b) hand analog timer A1 in circuit | 0.05 | 0.5 | 1 | 1.42 ± 0.65 | 0.007 ± 0.005 | 4.5 | 0.644 | 0.201 |
| (b) hand analog timer A1 in circuit | 0.3 | 0.5 | 1 | 2.93 ± 1.92 | 0.011 ± 0.007 | 5.4 | 0.620 | 0.184 |
| (b') hand motor self-coupling A0w | 0 | 0 | 1 | 0.00 ± 0.00 | 0.978 ± 0.043 | 1.1 | 0.054 | 0.196 |
| (b') hand motor self-coupling A0w | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.528 ± 0.160 | 1.1 | 0.044 | 0.197 |
| (b') hand motor self-coupling A0w | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.472 ± 0.161 | 1.1 | 0.020 | 0.198 |
| (b') hand motor self-coupling A0w | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.338 ± 0.154 | 1.2 | 0.013 | 0.199 |
| (b') hand motor self-coupling A0w | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.287 ± 0.148 | 1.2 | 0.008 | 0.199 |
| (b') hand motor self-coupling A0w | 0.5 | 0 | 1 | 12.35 ± 11.51 | 0.192 ± 0.126 | 0.4 | 0.006 | 0.200 |
| (b') hand motor self-coupling A0w | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.604 ± 0.029 | 1.6 | 0.260 | 0.198 |
| (b') hand motor self-coupling A0w | 0.05 | 0.2 | 1 | 0.00 ± 0.00 | 0.508 ± 0.087 | 2.1 | 0.269 | 0.197 |
| (b') hand motor self-coupling A0w | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.329 ± 0.131 | 7.1 | 0.433 | 0.195 |
| (b') hand motor self-coupling A0w | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.060 ± 0.014 | 3.0 | 0.498 | 0.199 |
| (b') hand motor self-coupling A0w | 0.05 | 0.5 | 1 | 0.00 ± 0.00 | 0.052 ± 0.012 | 3.3 | 0.512 | 0.199 |
| (b') hand motor self-coupling A0w | 0.3 | 0.5 | 1 | 0.00 ± 0.00 | 0.045 ± 0.017 | 7.3 | 0.643 | 0.196 |
| (b'') hand motor-tau A0 | 0 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.5 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0.05 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 2.9 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0.1 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 2.2 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0.2 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 1.5 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0.3 | 0 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 1.2 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0.5 | 0 | 1 | 12.35 ± 11.51 | 0.013 ± 0.024 | 0.3 | 0.000 | 0.200 |
| (b'') hand motor-tau A0 | 0 | 0.2 | 1 | 0.00 ± 0.00 | 0.000 ± 0.000 | 3.4 | 0.120 | 0.200 |
| (b'') hand motor-tau A0 | 0.05 | 0.2 | 1 | 0.00 ± 0.00 | 0.001 ± 0.001 | 2.9 | 0.120 | 0.200 |
| (b'') hand motor-tau A0 | 0.3 | 0.2 | 1 | 0.00 ± 0.00 | 0.040 ± 0.014 | 1.2 | 0.120 | 0.200 |
| (b'') hand motor-tau A0 | 0 | 0.5 | 1 | 0.00 ± 0.00 | 0.002 ± 0.002 | 3.1 | 0.295 | 0.200 |
| (b'') hand motor-tau A0 | 0.05 | 0.5 | 1 | 0.00 ± 0.00 | 0.002 ± 0.002 | 2.8 | 0.295 | 0.200 |
| (b'') hand motor-tau A0 | 0.3 | 0.5 | 1 | 0.00 ± 0.00 | 0.043 ± 0.017 | 1.2 | 0.295 | 0.200 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0 | 0 | 5 | 0.00 ± 0.00 | 0.357 ± 0.490 | 4.9 | 0.353 | 0.175 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0.05 | 0 | 5 | 0.00 ± 0.00 | 0.244 ± 0.406 | 4.1 | 0.348 | 0.178 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0.1 | 0 | 5 | 0.00 ± 0.00 | 0.254 ± 0.371 | 5.7 | 0.357 | 0.180 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0.2 | 0 | 5 | 0.05 ± 0.11 | 0.151 ± 0.250 | 6.5 | 0.347 | 0.163 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0.3 | 0 | 5 | 2.07 ± 1.62 | 0.036 ± 0.076 | 8.3 | 0.465 | 0.177 |
| (c1) trained in cell, stage 1 only (w_turn 5) | 0.5 | 0 | 5 | 17.49 ± 2.26 | 0.000 ± 0.000 | 18.4 | 0.707 | 0.137 |
| (c) trained in cell, two-stage | 0 | 0 | 5 | 0.00 ± 0.00 | 0.733 ± 0.413 | 1.3 | 0.186 | 0.184 |
| (c) trained in cell, two-stage | 0.05 | 0 | 5 | 0.00 ± 0.00 | 0.879 ± 0.019 | 1.1 | 0.109 | 0.198 |
| (c) trained in cell, two-stage | 0.1 | 0 | 5 | 0.00 ± 0.00 | 0.742 ± 0.397 | 1.5 | 0.162 | 0.193 |
| (c) trained in cell, two-stage | 0.2 | 0 | 5 | 0.00 ± 0.00 | 0.752 ± 0.421 | 2.1 | 0.140 | 0.172 |
| (c) trained in cell, two-stage | 0.3 | 0 | 5 | 1.38 ± 1.22 | 0.579 ± 0.281 | 1.9 | 0.203 | 0.193 |
| (c) trained in cell, two-stage | 0.5 | 0 | 5 | 34.39 ± 5.67 | 0.002 ± 0.003 | 13.3 | 0.294 | 0.081 |
| (c) trained in cell, two-stage | 0 | 0.2 | 5 | 0.00 ± 0.00 | 0.853 ± 0.039 | 1.1 | 0.144 | 0.191 |
| (c) trained in cell, two-stage | 0.05 | 0.2 | 5 | 0.00 ± 0.00 | 0.837 ± 0.059 | 1.2 | 0.171 | 0.191 |
| (c) trained in cell, two-stage | 0.3 | 0.2 | 5 | 1.28 ± 1.03 | 0.742 ± 0.018 | 1.4 | 0.216 | 0.189 |
| (c) trained in cell, two-stage | 0 | 0.5 | 5 | 0.00 ± 0.00 | 0.555 ± 0.160 | 1.6 | 0.247 | 0.187 |
| (c) trained in cell, two-stage | 0.05 | 0.5 | 5 | 0.00 ± 0.00 | 0.545 ± 0.067 | 1.3 | 0.249 | 0.188 |
| (c) trained in cell, two-stage | 0.3 | 0.5 | 5 | 2.75 ± 1.65 | 0.323 ± 0.194 | 1.2 | 0.254 | 0.193 |
| (d) trained ideally (two-stage), evaluated in cell | 0 | 0 | 5 | 0.00 ± 0.00 | 0.733 ± 0.413 | 1.3 | 0.186 | 0.184 |
| (d) trained ideally (two-stage), evaluated in cell | 0.05 | 0 | 5 | 0.00 ± 0.00 | 0.767 ± 0.279 | 1.4 | 0.189 | 0.184 |
| (d) trained ideally (two-stage), evaluated in cell | 0.1 | 0 | 5 | 0.00 ± 0.00 | 0.744 ± 0.252 | 1.7 | 0.193 | 0.184 |
| (d) trained ideally (two-stage), evaluated in cell | 0.2 | 0 | 5 | 1.98 ± 3.40 | 0.705 ± 0.175 | 2.7 | 0.211 | 0.182 |
| (d) trained ideally (two-stage), evaluated in cell | 0.3 | 0 | 5 | 5.42 ± 5.39 | 0.681 ± 0.115 | 3.7 | 0.246 | 0.180 |
| (d) trained ideally (two-stage), evaluated in cell | 0.5 | 0 | 5 | 28.28 ± 7.14 | 0.410 ± 0.084 | 3.9 | 0.328 | 0.178 |
| (d) trained ideally (two-stage), evaluated in cell | 0 | 0.2 | 5 | 0.00 ± 0.00 | 0.814 ± 0.066 | 1.5 | 0.226 | 0.184 |
| (d) trained ideally (two-stage), evaluated in cell | 0.05 | 0.2 | 5 | 0.00 ± 0.00 | 0.802 ± 0.068 | 1.6 | 0.228 | 0.184 |
| (d) trained ideally (two-stage), evaluated in cell | 0.3 | 0.2 | 5 | 5.68 ± 5.46 | 0.674 ± 0.052 | 3.4 | 0.286 | 0.181 |
| (d) trained ideally (two-stage), evaluated in cell | 0 | 0.5 | 5 | 0.00 ± 0.00 | 0.209 ± 0.143 | 1.9 | 0.391 | 0.186 |
| (d) trained ideally (two-stage), evaluated in cell | 0.05 | 0.5 | 5 | 0.01 ± 0.02 | 0.211 ± 0.141 | 1.9 | 0.393 | 0.186 |
| (d) trained ideally (two-stage), evaluated in cell | 0.3 | 0.5 | 5 | 6.52 ± 5.17 | 0.184 ± 0.110 | 2.9 | 0.435 | 0.184 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0 | 0 | 3 | 0.00 ± 0.00 | 0.927 ± 0.024 | 1.2 | 0.182 | 0.186 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.05 | 0 | 3 | 0.00 ± 0.00 | 0.901 ± 0.059 | 1.0 | 0.069 | 0.201 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.1 | 0 | 3 | 0.00 ± 0.00 | 0.882 ± 0.028 | 1.0 | 0.097 | 0.199 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.2 | 0 | 3 | 0.00 ± 0.00 | 0.737 ± 0.280 | 1.9 | 0.177 | 0.192 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.3 | 0 | 3 | 0.00 ± 0.00 | 0.285 ± 0.489 | 4.5 | 0.214 | 0.156 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.5 | 0 | 3 | 23.22 ± 7.78 | 0.030 ± 0.049 | 12.3 | 0.242 | 0.098 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0 | 0.2 | 3 | 0.00 ± 0.00 | 0.849 ± 0.002 | 1.0 | 0.162 | 0.196 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.05 | 0.2 | 3 | 0.00 ± 0.00 | 0.791 ± 0.102 | 1.2 | 0.197 | 0.191 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.3 | 0.2 | 3 | 0.00 ± 0.00 | 0.217 ± 0.368 | 5.0 | 0.207 | 0.149 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0 | 0.5 | 3 | 0.00 ± 0.00 | 0.581 ± 0.125 | 1.0 | 0.242 | 0.187 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.05 | 0.5 | 3 | 0.00 ± 0.00 | 0.453 ± 0.225 | 1.8 | 0.276 | 0.185 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.3 | 0.5 | 3 | 0.07 ± 0.06 | 0.228 ± 0.232 | 3.7 | 0.272 | 0.165 |
| (d0) T0 trained ideally, evaluated in cell | 0 | 0 | 3 | 0.00 ± 0.00 | 0.927 ± 0.024 | 1.2 | 0.182 | 0.186 |
| (d0) T0 trained ideally, evaluated in cell | 0.05 | 0 | 3 | 0.00 ± 0.00 | 0.763 ± 0.267 | 1.3 | 0.186 | 0.186 |
| (d0) T0 trained ideally, evaluated in cell | 0.1 | 0 | 3 | 0.00 ± 0.00 | 0.748 ± 0.260 | 1.5 | 0.191 | 0.185 |
| (d0) T0 trained ideally, evaluated in cell | 0.2 | 0 | 3 | 0.00 ± 0.00 | 0.750 ± 0.215 | 2.3 | 0.206 | 0.184 |
| (d0) T0 trained ideally, evaluated in cell | 0.3 | 0 | 3 | 0.37 ± 0.65 | 0.671 ± 0.128 | 3.2 | 0.229 | 0.182 |
| (d0) T0 trained ideally, evaluated in cell | 0.5 | 0 | 3 | 20.77 ± 1.66 | 0.412 ± 0.109 | 3.6 | 0.287 | 0.177 |
| (d0) T0 trained ideally, evaluated in cell | 0 | 0.2 | 3 | 0.00 ± 0.00 | 0.827 ± 0.049 | 1.2 | 0.213 | 0.186 |
| (d0) T0 trained ideally, evaluated in cell | 0.05 | 0.2 | 3 | 0.00 ± 0.00 | 0.824 ± 0.063 | 1.3 | 0.216 | 0.186 |
| (d0) T0 trained ideally, evaluated in cell | 0.3 | 0.2 | 3 | 0.41 ± 0.70 | 0.711 ± 0.099 | 3.0 | 0.260 | 0.183 |
| (d0) T0 trained ideally, evaluated in cell | 0 | 0.5 | 3 | 0.00 ± 0.00 | 0.288 ± 0.104 | 1.6 | 0.351 | 0.187 |
| (d0) T0 trained ideally, evaluated in cell | 0.05 | 0.5 | 3 | 0.00 ± 0.00 | 0.282 ± 0.095 | 1.7 | 0.354 | 0.187 |
| (d0) T0 trained ideally, evaluated in cell | 0.3 | 0.5 | 3 | 0.52 ± 0.66 | 0.250 ± 0.092 | 2.8 | 0.387 | 0.185 |

![ledge_C_falls_vs_mismatch](ledge_C_falls_vs_mismatch.png)
![ledge_C_success_vs_mismatch](ledge_C_success_vs_mismatch.png)
![ledge_C_margin_vs_mismatch](ledge_C_margin_vs_mismatch.png)
![ledge_C_quiet_turn_vs_mismatch](ledge_C_quiet_turn_vs_mismatch.png)

### Criterion sensitivity: success at a 90 / 100 / 120 deg resume-heading threshold

Same encounters, same other conditions; mean over seeds. Shows how much of the trained circuits' `wrong_heading` sits between 90 and 100 deg.

| controller | mismatch | noise | success @90 | @100 (headline) | @120 |
|---|---|---|---|---|---|
| (a) digital timer D1 | 0 | 0 | 0.962 | 0.962 | 0.849 |
| (a) digital timer D1 | 0.05 | 0 | 0.962 | 0.962 | 0.849 |
| (a) digital timer D1 | 0.3 | 0 | 0.962 | 0.962 | 0.849 |
| (a) digital timer D1 | 0 | 0.2 | 0.962 | 0.962 | 0.849 |
| (a) digital timer D1 | 0.05 | 0.2 | 0.962 | 0.962 | 0.849 |
| (a) digital timer D1 | 0.3 | 0.2 | 0.962 | 0.962 | 0.849 |
| (a') digital memoryless D0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| (a') digital memoryless D0 | 0.05 | 0 | 0.000 | 0.000 | 0.000 |
| (a') digital memoryless D0 | 0.3 | 0 | 0.000 | 0.000 | 0.000 |
| (a') digital memoryless D0 | 0 | 0.2 | 0.000 | 0.000 | 0.000 |
| (a') digital memoryless D0 | 0.05 | 0.2 | 0.000 | 0.000 | 0.000 |
| (a') digital memoryless D0 | 0.3 | 0.2 | 0.000 | 0.000 | 0.000 |
| (b) hand analog timer A1 in circuit | 0 | 0 | 0.981 | 0.981 | 0.981 |
| (b) hand analog timer A1 in circuit | 0.05 | 0 | 0.905 | 0.900 | 0.781 |
| (b) hand analog timer A1 in circuit | 0.3 | 0 | 0.463 | 0.429 | 0.254 |
| (b) hand analog timer A1 in circuit | 0 | 0.2 | 0.297 | 0.270 | 0.204 |
| (b) hand analog timer A1 in circuit | 0.05 | 0.2 | 0.287 | 0.258 | 0.194 |
| (b) hand analog timer A1 in circuit | 0.3 | 0.2 | 0.255 | 0.208 | 0.102 |
| (b') hand motor self-coupling A0w | 0 | 0 | 0.978 | 0.978 | 0.978 |
| (b') hand motor self-coupling A0w | 0.05 | 0 | 0.537 | 0.528 | 0.491 |
| (b') hand motor self-coupling A0w | 0.3 | 0 | 0.293 | 0.287 | 0.204 |
| (b') hand motor self-coupling A0w | 0 | 0.2 | 0.616 | 0.604 | 0.560 |
| (b') hand motor self-coupling A0w | 0.05 | 0.2 | 0.526 | 0.508 | 0.449 |
| (b') hand motor self-coupling A0w | 0.3 | 0.2 | 0.348 | 0.329 | 0.250 |
| (b'') hand motor-tau A0 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| (b'') hand motor-tau A0 | 0.05 | 0 | 0.000 | 0.000 | 0.000 |
| (b'') hand motor-tau A0 | 0.3 | 0 | 0.000 | 0.000 | 0.000 |
| (b'') hand motor-tau A0 | 0 | 0.2 | 0.000 | 0.000 | 0.000 |
| (b'') hand motor-tau A0 | 0.05 | 0.2 | 0.002 | 0.001 | 0.000 |
| (b'') hand motor-tau A0 | 0.3 | 0.2 | 0.099 | 0.040 | 0.000 |
| (c) trained in cell, two-stage | 0 | 0 | 0.737 | 0.733 | 0.709 |
| (c) trained in cell, two-stage | 0.05 | 0 | 0.879 | 0.879 | 0.663 |
| (c) trained in cell, two-stage | 0.3 | 0 | 0.663 | 0.579 | 0.176 |
| (c) trained in cell, two-stage | 0 | 0.2 | 0.855 | 0.853 | 0.503 |
| (c) trained in cell, two-stage | 0.05 | 0.2 | 0.844 | 0.837 | 0.509 |
| (c) trained in cell, two-stage | 0.3 | 0.2 | 0.795 | 0.742 | 0.369 |
| (d) trained ideally (two-stage), evaluated in cell | 0 | 0 | 0.737 | 0.733 | 0.709 |
| (d) trained ideally (two-stage), evaluated in cell | 0.05 | 0 | 0.773 | 0.767 | 0.743 |
| (d) trained ideally (two-stage), evaluated in cell | 0.3 | 0 | 0.687 | 0.681 | 0.523 |
| (d) trained ideally (two-stage), evaluated in cell | 0 | 0.2 | 0.824 | 0.814 | 0.768 |
| (d) trained ideally (two-stage), evaluated in cell | 0.05 | 0.2 | 0.814 | 0.802 | 0.752 |
| (d) trained ideally (two-stage), evaluated in cell | 0.3 | 0.2 | 0.693 | 0.674 | 0.535 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0 | 0 | 0.927 | 0.927 | 0.880 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.05 | 0 | 0.903 | 0.901 | 0.897 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.3 | 0 | 0.285 | 0.285 | 0.188 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0 | 0.2 | 0.855 | 0.849 | 0.776 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.05 | 0.2 | 0.797 | 0.791 | 0.762 |
| (c0) T0 (no hidden cell) trained in cell, two-stage | 0.3 | 0.2 | 0.222 | 0.217 | 0.161 |
| (d0) T0 trained ideally, evaluated in cell | 0 | 0 | 0.927 | 0.927 | 0.880 |
| (d0) T0 trained ideally, evaluated in cell | 0.05 | 0 | 0.763 | 0.763 | 0.742 |
| (d0) T0 trained ideally, evaluated in cell | 0.3 | 0 | 0.681 | 0.671 | 0.513 |
| (d0) T0 trained ideally, evaluated in cell | 0 | 0.2 | 0.839 | 0.827 | 0.804 |
| (d0) T0 trained ideally, evaluated in cell | 0.05 | 0.2 | 0.834 | 0.824 | 0.790 |
| (d0) T0 trained ideally, evaluated in cell | 0.3 | 0.2 | 0.741 | 0.711 | 0.549 |

### Residual failures of resumed encounters: why not 'recovered'

Share of `wrong_heading` encounters by cause, one cause per encounter, tested in this order: margin <= 2 cm at resume (edge-following; most of these also turned less than 100 deg), then by resume heading: >= 100 deg (so the failure is a re-onset or fall within 2 s of resuming), in [90, 100) deg, below 90 deg.

| controller | mismatch | resumed-but-failed | re-onset / fall after resume | heading 90-100 | heading < 90 | margin <= 2 cm |
|---|---|---|---|---|---|---|
| A1 hand | 0.05 | 115 (0.07 of valid) | 0.74 | 0.07 | 0.17 | 0.03 |
| A1 hand | 0.2 | 307 (0.18 of valid) | 0.19 | 0.30 | 0.15 | 0.36 |
| A1 hand | 0.3 | 372 (0.22 of valid) | 0.10 | 0.16 | 0.18 | 0.56 |
| T1 (c) seed 0 | 0.05 | 173 (0.10 of valid) | 0.98 | 0.01 | 0.00 | 0.01 |
| T1 (c) seed 0 | 0.2 | 73 (0.04 of valid) | 0.90 | 0.04 | 0.04 | 0.01 |
| T1 (c) seed 0 | 0.3 | 608 (0.35 of valid) | 0.09 | 0.64 | 0.00 | 0.27 |
| T1 (c) seed 1 | 0.05 | 210 (0.13 of valid) | 1.00 | 0.00 | 0.00 | 0.00 |
| T1 (c) seed 1 | 0.2 | 38 (0.02 of valid) | 1.00 | 0.00 | 0.00 | 0.00 |
| T1 (c) seed 1 | 0.3 | 157 (0.11 of valid) | 0.57 | 0.27 | 0.00 | 0.16 |
| T0 (c0) seed 0 | 0.05 | 247 (0.14 of valid) | 1.00 | 0.00 | 0.00 | 0.00 |
| T0 (c0) seed 0 | 0.2 | 119 (0.07 of valid) | 0.97 | 0.02 | 0.00 | 0.01 |
| T0 (c0) seed 0 | 0.3 | 0 | - | - | - | - |

## B3, trained memoryless map, stage 1 (evaluation set `ledge_v1`, 300 steps at w_turn 5)

A two-layer MLP from the two cliff readings to the wheel commands (h = hidden units), the same loss and batches as the circuit, no hardware model (ideal digital).

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| h8 | 5 | 0.00, nan, 0.00, 0.00, 0.00 | 1.00, nan, 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.128 | 0.420 | 14.9, 25.1, 10.7, 8.3, 15.0 |
| h32 | 5 | 0.00, 0.00, 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00, 0.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.159 | 0.429 | 4.8, 11.6, 7.1, 1.0, 16.4 |
| h128 | 5 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.00, 1.00, 1.00, 0.00, 1.00 | 1.000, 0.000, 0.000, 0.000, 0.000 | 0.222 | 0.348 | -7.7, 12.7, 13.1, 0.9, 11.7 |

## B3, trained memoryless map, stage 2 (+ 150 steps at w_turn 20)

The gate for H1: the best memoryless controller should fail the timed reflex. Validation-set runs (`runs/ledge_B3v1`, `ledge_B3v2`, 3 seeds, widths 8 / 32 / 128) gave success 0 everywhere.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| h8 | 5 | nan, nan, 0.00, 0.00, 0.00 | nan, nan, 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.076 | 0.205 | 13.9, 19.5, 14.3, 6.6, 15.8 |
| h32 | 5 | 0.00, nan, nan, nan, 0.00 | 1.00, nan, nan, nan, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.060 | 0.099 | 10.2, 13.4, 13.1, 17.5, 12.4 |
| h128 | 5 | 0.00, nan, nan, nan, 0.00 | 0.00, nan, nan, nan, 0.00 | 1.000, 0.000, 0.000, 0.000, 1.000 | 0.252 | 0.756 | -15.9, 20.8, 20.7, 36.8, -11.9 |

## B4, sampled digital RNN, stage 1 (validation set, 150 steps at w_turn 5)

Three discrete-time leaky-integrator cells on a modeled microcontroller: 8-bit ADC and DAC, 8-bit weights, control period p (ms), wheel commands held between ticks.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p50 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 0.75 | 0.000, 0.000, 0.062 | 0.110 | 0.504 | 18.6, 9.3, 19.3 |
| p100 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.062 | 0.106 | 0.494 | 24.4, 9.9, 16.0 |
| p200 | 3 | 0.00, 0.00, 0.00 | 1.00, 0.00, 0.80 | 0.000, 1.000, 0.062 | 0.209 | 0.495 | 21.7, -25.7, 15.8 |

## B4, sampled digital RNN, stage 2 (validation set, + 150 steps at w_turn 20)

Same runs after the second stage; the control period is the digital controller's latency knob.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p50 | 3 | 0.92, nan, nan | 0.00, nan, nan | 0.000, 0.000, 0.000 | 0.097 | 0.070 | 1.1, 13.1, 12.8 |
| p100 | 3 | 0.00, nan, nan | 0.44, nan, nan | 0.562, 0.000, 0.000 | 0.164 | 0.142 | -1.5, 16.9, 11.9 |
| p200 | 3 | 0.00, 0.00, 0.00 | 0.33, 0.00, 1.00 | 0.688, 0.938, 0.000 | 0.192 | 0.227 | -1.3, -6.1, 5.3 |

## B4 diagnosis, stage 1 (validation set, 300 steps at w_turn 5, 50 ms; h = cells, q = bits, 0 = continuous)

The circuit's full stage-1 length: the 150-step runs above stopped where the analog circuit's loss was still at 1.9.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| h3q0 | 3 | 0.00, 1.00, 0.92 | 1.00, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.134 | 0.177 | 7.5, 1.2, 0.9 |
| h3q8 | 3 | 0.00, 0.00, 0.75 | 1.00, 1.00, 0.00 | 0.000, 0.000, 0.375 | 0.136 | 0.319 | 2.3, 19.2, -1.7 |
| h8q0 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.114 | 0.270 | 23.7, 8.5, 5.1 |
| h8q8 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.133 | 0.235 | 5.7, 2.7, 9.5 |

## B4 diagnosis, stage 2 (+ 150 steps at w_turn 20)

Seeds that had the reflex after stage 1 cruise at 0.150 m/s after stage 2, on the resume threshold, and are scored stalled.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| h3q0 | 3 | nan, 0.00, 0.00 | nan, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.108 | 0.182 | 14.0, 1.7, 13.9 |
| h3q8 | 3 | 1.00, 0.00, 0.00 | 0.00, 1.00, 0.00 | 0.000, 0.000, 1.000 | 0.213 | 0.117 | 2.3, 11.5, -7.2 |
| h8q0 | 3 | nan, 0.00, nan | nan, 1.00, nan | 0.000, 0.000, 0.000 | 0.091 | 0.153 | 9.7, 3.2, 13.4 |
| h8q8 | 3 | 0.00, nan, 0.00 | 1.00, nan, 1.00 | 0.000, 0.000, 0.000 | 0.075 | 0.061 | 9.8, 16.6, 1.1 |

## B4 control period, stage 1 (validation set, 300 steps; p = period in ms, q = bits)

12.5 ms samples at the simulator step (`sim.n_save 961`); 50 ms holds each command for 1 cm of travel, the width of the sensor ramp.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p12q0 | 3 | 0.00, 1.00, 0.77 | 1.00, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.172 | 0.383 | 16.9, 1.1, 1.0 |
| p12q8 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.162 | 0.369 | 9.1, 2.9, 3.2 |
| p50q0 | 3 | 0.00, 1.00, 0.92 | 1.00, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.134 | 0.177 | 7.5, 1.2, 0.9 |
| p50q8 | 3 | 0.00, 0.00, 0.75 | 1.00, 1.00, 0.00 | 0.000, 0.000, 0.375 | 0.136 | 0.319 | 2.3, 19.2, -1.7 |
| p100q0 | 3 | 0.00, 0.00, 0.00 | 0.30, 0.20, 0.20 | 0.500, 0.750, 0.688 | 0.344 | 0.442 | 8.8, -0.1, -0.8 |
| p100q8 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 0.00 | 0.000, 0.000, 0.062 | 0.137 | 0.383 | 2.7, 14.4, 0.2 |
| p200q0 | 3 | 0.00, 0.00, 0.00 | 0.13, 0.43, 0.00 | 0.812, 0.250, 1.000 | 0.308 | 0.865 | -1.4, 15.0, -15.4 |
| p200q8 | 3 | 0.00, 0.00, nan | 0.00, 0.20, nan | 1.000, 0.500, 0.000 | 0.282 | 0.584 | -11.9, -3.2, 26.1 |

## B4 control period, stage 2 (+ 150 steps at w_turn 20)

At 12.5 ms the continuous controller succeeds on all three seeds; at 100 ms and above it falls or stalls.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p12q0 | 3 | 1.00, 0.92, 1.00 | 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000 | 0.173 | 0.151 | 1.5, 1.0, 1.0 |
| p12q8 | 3 | 0.00, 0.00, nan | 1.00, 1.00, nan | 0.000, 0.000, 0.000 | 0.118 | 0.196 | 2.4, 8.3, 13.2 |
| p50q0 | 3 | nan, 0.00, 0.00 | nan, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.108 | 0.182 | 14.0, 1.7, 13.9 |
| p50q8 | 3 | 1.00, 0.00, 0.00 | 0.00, 1.00, 0.00 | 0.000, 0.000, 1.000 | 0.213 | 0.117 | 2.3, 11.5, -7.2 |
| p100q0 | 3 | 0.00, nan, 0.00 | 0.67, nan, 0.73 | 0.312, 0.000, 0.250 | 0.077 | 0.247 | 0.4, 20.2, -1.4 |
| p100q8 | 3 | 0.00, 0.00, 0.92 | 1.00, 0.00, 0.00 | 0.000, 1.000, 0.000 | 0.191 | 0.256 | 6.6, -12.1, 2.6 |
| p200q0 | 3 | 0.00, 0.00, 0.00 | 1.00, 0.50, 1.00 | 0.000, 0.125, 0.000 | 0.104 | 0.523 | 13.3, 20.9, 19.2 |
| p200q8 | 3 | 0.00, nan, 0.00 | 0.00, nan, 0.00 | 1.000, 0.062, 1.000 | 0.309 | 0.342 | -15.8, 13.6, -13.3 |

## B4 quantization ablation, stage 1 (validation set, 50 ms, one 8-bit quantizer at a time)

No single quantizer explains the 8-bit arm's lower reliability (continuous: 2 of 3 seeds; all three quantizers: 0 of 3).

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| w8 | 3 | 0.00, 0.92, 0.00 | 1.00, 0.00, 1.00 | 0.000, 0.000, 0.000 | 0.155 | 0.371 | 6.1, 1.0, 13.6 |
| adc8 | 3 | 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 | 0.163 | 0.433 | 16.7, 7.8, 3.4 |
| dac8 | 3 | 0.00, 0.91, 0.00 | 1.00, 0.00, 0.00 | 0.000, 0.000, 1.000 | 0.231 | 0.786 | 9.7, 1.9, -4.1 |

## B4 on the evaluation set `ledge_v1`, stage 1 (300 steps at w_turn 5, 5 seeds)

The sampled digital controller's arms in the 5 % table (B4): continuous at 12.5 and 50 ms, 8-bit at 12.5 ms.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p12q0 | 5 | 0.00, 1.00, 0.98, 0.94, 0.98 | 1.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.174 | 0.318 | 15.1, 1.1, 1.1, 1.0, 2.1 |
| p12q8 | 5 | 0.00, 0.00, 0.00, 0.00, 0.85 | 1.00, 1.00, 1.00, 1.00, 0.12 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.164 | 0.366 | 6.7, 3.3, 3.9, 5.5, 3.1 |
| p50q0 | 5 | 0.00, 0.98, 1.00, 0.94, 0.98 | 1.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.161 | 0.182 | 12.8, 0.9, 0.9, 0.9, 0.9 |

## B4 on the evaluation set `ledge_v1`, stage 2 (+ 150 steps at w_turn 20)

Continuous at 12.5 ms matches the analog circuit (0.84-0.94, 0 falls); at 50 ms two seeds cruise at or under 0.15 m/s after stage 2 and are scored stalled.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| p12q0 | 5 | 0.94, 0.88, 0.84, 0.92, 0.90 | 0.00, 0.00, 0.00, 0.00, 0.07 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.170 | 0.137 | 1.1, 1.1, 1.2, 1.0, 1.3 |
| p12q8 | 5 | 0.00, 0.00, nan, 0.92, 0.92 | 1.00, 1.00, nan, 0.02, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.148 | 0.187 | 3.0, 5.9, 14.7, 1.0, 1.0 |
| p50q0 | 5 | nan, 0.00, 0.00, 0.93, 0.94 | nan, 1.00, 1.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.128 | 0.159 | 15.8, 1.1, 11.8, 0.8, 1.2 |

## E4a, DAC bits: the two-stage circuit rounded to b-bit levels (evaluation set `ledge_v1`, 5 % mismatch)

Stage-2 parameters of `ledge_B2/T1` rounded to a signed b-bit grid over the parameter range; evaluation only.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| b1 | 5 | 0.00, 0.02, 0.02, 0.00, 0.00 | 0.00, 0.00, 0.00, 0.00, 0.00 | 1.000, 0.984, 0.984, 1.000, 1.000 | 0.200 | 0.000 | -8.1, -7.5, -7.5, -8.1, -8.1 |
| b2 | 5 | 0.00, 0.00, 0.02, 0.00, 0.00 | 0.97, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.984, 1.000, 1.000 | 0.200 | 0.000 | 2.9, 0.5, -4.8, -4.8, -4.8 |
| b3 | 5 | 1.00, 1.00, 0.00, 0.87, 0.00 | 0.00, 0.00, 0.91, 0.00, 0.00 | 0.000, 0.000, 0.087, 0.000, 0.000 | 0.200 | 0.000 | 0.9, 0.9, 1.8, 0.9, 0.5 |
| b4 | 5 | 0.88, 0.23, 0.93, 0.88, 0.59 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.200 | 0.000 | 1.0, 0.6, 1.1, 1.1, 1.0 |
| b6 | 5 | 0.84, 0.88, 0.87, 0.92, 0.86 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.200 | 0.000 | 1.0, 1.1, 1.0, 1.1, 1.0 |

## E4b, DAC bits: few-bit training with Shem's digital trainables (warm start from the stage-2 circuit, 150 steps)

Couplings and biases as b-bit choices (Gumbel-softmax, straight-through for the last third), warm-started from the rounded stage-2 circuit.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| b1 | 5 | 0.00, 0.00, 0.02, 0.00, 0.00 | 0.97, 0.99, 0.00, 0.97, 0.00 | 0.000, 0.000, 0.984, 0.000, 1.000 | 0.200 | 0.000 | 3.0, 3.1, -4.7, 3.0, -4.7 |
| b2 | 5 | 0.93, 0.98, 0.00, 0.93, 0.84 | 0.00, 0.00, 1.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.200 | 0.000 | 1.3, 1.3, 3.0, 1.3, 1.2 |
| b3 | 5 | 0.91, 0.87, 0.85, 0.90, 0.87 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.200 | 0.000 | 1.3, 1.3, 1.0, 1.3, 0.9 |
| b4 | 5 | 1.00, 0.97, 0.88, 0.92, 0.86 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.200 | 0.000 | 1.0, 1.3, 1.0, 1.2, 0.9 |

## E4c, control: the same 150 extra steps without quantization (warm start from the stage-2 circuit)

Separates the effect of few-bit training from the effect of 150 more steps at w_turn 20.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| b0 | 5 | 0.80, 0.86, 0.92, 0.95, 0.88 | 0.14, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.189 | 0.149 | 2.3, 1.1, 1.2, 1.1, 1.0 |

## E6, trainable time constant, stage 1 (evaluation set `ledge_v1`, 5 % mismatch, 300 steps at w_turn 5)

Each cell's rate r = tau0 / tau is a trainable, mismatched attribute in [0.25, 4] (`ctrl.train_tau`); three cells.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r | 5 | 0.00, 0.00, 0.82, 0.00, 0.03 | 1.00, 1.00, 0.01, 1.00, 0.97 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.170 | 0.383 | 6.8, 15.3, 1.2, 5.1, 3.5 |

## E6, trainable time constant, stage 2 (+ 150 steps at w_turn 20)

All five seeds recover 0.93-0.99 with 0 falls, against 0.86-0.90 for the fixed-tau three-cell circuit; the motor cells learn unequal time constants.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r | 5 | 0.97, 0.96, 0.99, 0.93, 0.98 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.197 | 0.073 | 1.2, 1.2, 1.2, 1.4, 1.5 |

## E6, trainable time constant trained in the 10 / 20 / 30 % mismatch cells, stage 1

m = training and evaluation mismatch in percent.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r_m10 | 5 | 0.87, 0.92, 0.00, 0.52, 0.16 | 0.00, 0.01, 1.00, 0.00, 0.83 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.189 | 0.260 | 1.2, 1.2, 3.2, 0.9, 2.0 |
| T1r_m20 | 5 | 0.37, 0.15, 0.09, 0.14, 0.00 | 0.55, 0.81, 0.91, 0.76, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.165 | 0.338 | 1.8, 3.1, 6.0, 3.6, 10.7 |
| T1r_m30 | 5 | 0.00, 0.00, 0.00, 0.00, 0.00 | 1.00, 1.00, 0.99, 0.95, 0.99 | 0.001, 0.000, 0.008, 0.008, 0.004 | 0.152 | 0.428 | 11.2, 7.7, 11.5, 6.4, 12.2 |

## E6, trainable time constant trained in the 10 / 20 / 30 % mismatch cells, stage 2

Compare with the fixed-tau circuit trained in the same cells (`ledge_C2`, T1).

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r_m10 | 5 | 0.87, 0.83, 0.95, 0.96, 0.97 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.192 | 0.077 | 1.3, 1.3, 1.0, 1.2, 1.0 |
| T1r_m20 | 5 | 0.92, 0.89, 0.84, 0.92, 0.00 | 0.00, 0.00, 0.00, 0.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.181 | 0.089 | 1.1, 1.0, 1.1, 1.1, 6.6 |
| T1r_m30 | 5 | 0.86, 0.00, 0.16, 0.87, 0.83 | 0.00, 1.00, 0.82, 0.03, 0.05 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.181 | 0.188 | 1.1, 4.0, 4.3, 1.0, 1.1 |

## E6, trainable time constant trained in the noise cells (mismatch 5 / 20 %, noise 0.2 / 0.5), stage 1

Variant names: m = mismatch in percent, n = noise std x 10.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r_m5_n2 | 5 | 0.84, 0.86, 0.25, 0.59, 0.05 | 0.00, 0.03, 0.71, 0.36, 0.94 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.183 | 0.324 | 0.9, 1.6, 5.3, 3.3, 8.9 |
| T1r_m5_n5 | 5 | 0.68, 0.09, 0.21, 0.00, 0.02 | 0.14, 0.91, 0.77, 1.00, 0.97 | 0.000, 0.000, 0.000, 0.000, 0.003 | 0.168 | 0.419 | 1.0, 6.8, 6.1, 13.4, 10.7 |
| T1r_m20_n2 | 5 | 0.20, 0.84, 0.30, 0.40, 0.00 | 0.78, 0.05, 0.66, 0.52, 1.00 | 0.000, 0.013, 0.000, 0.000, 0.000 | 0.181 | 0.374 | 4.4, 1.5, 3.2, 2.3, 12.2 |
| T1r_m20_n5 | 5 | 0.00, 0.05, 0.00, 0.16, 0.00 | 1.00, 0.94, 0.99, 0.81, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.164 | 0.488 | 14.8, 9.7, 10.5, 4.9, 10.4 |

## E6, recurrence ablation, stage 1 (two cells, recurrent couplings clamped to 0; `ledge_v1`, 5 % mismatch)

T0nr = fixed time constant, T0nr_r = trainable time constants; no recurrent coupling of any kind.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T0nr | 5 | 0.00, 0.00, 0.00, 0.00, 0.00 | 1.00, 1.00, 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.155 | 0.404 | 4.1, 12.9, 3.6, 2.0, 22.2 |
| T0nr_r | 5 | 0.00, 0.00, 0.90, 0.00, 0.00 | 1.00, 1.00, 0.00, 1.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.148 | 0.355 | 15.8, 20.9, 1.0, 3.1, 7.9 |

## E6, recurrence ablation, stage 2

Compare with the recurrent two-cell circuit T0 in the Stage B tables (0.86-0.97).

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) | heading_change_deg_mean | reverse_dist_mean |
|---|---|---|---|---|---|---|---|---|---|
| T0nr | 5 | 0.94, 0.34, 0.94, 0.87, 0.00 | 0.00, 0.65, 0.00, 0.09, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.162 | 0.163 | 1.0, 1.3, 1.0, 1.2, 14.1 | -103.006 | 0.032 |
| T0nr_r | 5 | 0.95, 0.98, 1.00, 0.96, 0.00 | 0.00, 0.00, 0.00, 0.00, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.166 | 0.048 | 1.1, 1.0, 1.2, 1.1, 13.2 | -137.519 | 0.039 |

## E6, trainable time constant trained in the noise cells, stage 2

Compare with `ledge_C2` T1n at 5 % mismatch (five seeds): 0.84 at noise 0.2 and 0.55 at noise 0.5.

| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |
|---|---|---|---|---|---|---|---|
| T1r_m5_n2 | 5 | 0.89, 0.94, 0.94, 0.93, 0.88 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.197 | 0.138 | 1.1, 1.1, 1.1, 1.1, 1.0 |
| T1r_m5_n5 | 5 | 0.72, 0.78, 0.74, 0.77, 0.00 | 0.17, 0.07, 0.15, 0.03, 1.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.157 | 0.214 | 1.2, 1.5, 1.6, 1.2, 17.2 |
| T1r_m20_n2 | 5 | 0.84, 0.82, 0.84, 0.88, 0.86 | 0.00, 0.00, 0.00, 0.00, 0.00 | 0.000, 0.000, 0.000, 0.000, 0.000 | 0.196 | 0.159 | 1.1, 1.1, 1.1, 1.1, 1.0 |
| T1r_m20_n5 | 5 | 0.67, 0.75, 0.73, 0.74, 0.67 | 0.08, 0.07, 0.09, 0.07, 0.18 | 0.000, 0.000, 0.004, 0.000, 0.000 | 0.200 | 0.228 | 1.0, 1.0, 1.0, 1.0, 1.0 |
