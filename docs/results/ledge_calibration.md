# Ledge task: day-1 calibration in the JAX simulator (Oct 24)

Start 0.55 m from the +x edge; ideal hardware; A1 = hand analog timer (w_hh 0.85, G 4, A 5, B 1.3, g0 10); D1 = digital timer (T_rev 1.0, T_turn 1.6); D0 = memoryless (k_r 4, k_t 1 and k_t 0).

## 1. Manoeuvre timings and outcomes

| controller | approach | onset_s | reverse_s | turn_s | max_abs_omega | heading_change_deg | recovery_time_s | min_wheel_margin_cm | fell | recovered | stalled | wrong_heading | loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | head-on | 2.3 | 1.45 | 3.25 | 1.0 | -182.0 | 5.2 | 1.8 | False | True | False | False | 1.63 |
| A1 | +45 deg | 2.8 | 1.55 | 4.05 | 1.0 | -230.0 | 6.4 | 2.4 | False | True | False | False | 1.89 |
| A1 | -45 deg | 2.8 | 0.9 | 2.5 | 1.0 | -145.0 | 4.6 | 2.8 | False | True | False | False | 1.14 |
| D1 | head-on | 2.3 | 1.85 | 2.95 | 1.25 | -118.0 | 3.25 | 3.5 | False | True | False | False | 2.44 |
| D1 | +45 deg | 2.8 | 1.0 | 1.75 | 1.25 | 118.0 | 3.5 | 2.8 | False | True | False | False | 1.31 |
| D1 | -45 deg | 2.8 | 1.0 | 1.75 | 1.25 | -118.0 | 3.5 | 2.8 | False | True | False | False | 1.31 |
| D0 k_t 1 | head-on | 2.3 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 4.3 | False | False | True | False | 4.16 |
| D0 k_t 1 | +45 deg | 2.8 | 2.7 | 0.0 | 0.42 | 45.0 | 2.95 | 0.4 | False | False | False | True | 5.96 |
| D0 k_t 1 | -45 deg | 2.8 | 2.7 | 0.0 | 0.42 | -45.0 | 2.95 | 0.4 | False | False | False | True | 5.96 |
| D0 k_t 0 | head-on | 2.3 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 4.3 | False | False | True | False | 4.16 |
| D0 k_t 0 | +45 deg | 2.8 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 3.0 | False | False | True | False | 4.13 |
| D0 k_t 0 | -45 deg | 2.8 | 0.0 | 0.0 | 0.0 | 0.0 | 8.0 | 3.0 | False | False | True | False | 4.13 |

## 2. Pricing (loss per 12 s rollout)

| behaviour | loss |
|---|---|
| park at the edge | 4.06 |
| fall at ~2.7 s, drive on | 38.79 |
| straight back-and-forth | 4.55 |
| edge-follow (synthetic) | 4.51 |
| A1 hand manoeuvre, head-on / +45 / -45 | 1.63 / 1.89 / 1.14 |
| D1 hand manoeuvre, head-on / +45 / -45 | 2.44 / 1.31 / 1.31 |

Gate (cheapest degenerate / most expensive hand manoeuvre) = **1.66×** (pre-registered threshold 1.5×).

A1 head-on loss terms (unweighted): cruise 0.0118, turn_gated 0.0001, fall_hinge 0.0000, barrier 0.2111, latch 0.0017

## 3. Solver step

Max A1 position difference over the three approaches (head-on / +45 / -45): dt 0.025 vs 0.0125: 438.84 mm, 31.15 mm, 11.85 mm; dt 0.0125 vs 0.00625: 44.61 mm, 4.80 mm, 1.43 mm (design asked for < 1 mm).

D1 head-on outcome: dt 0.025: recovered, dt 0.0125: recovered, dt 0.00625: recovered.

## 4. Training cost (one hidden cell, dt 0.0125, batch 32, unpinned)

compile 9.8 s, 0.186 s per step, first losses 11.446; a 300-step run ≈ 66 s.
