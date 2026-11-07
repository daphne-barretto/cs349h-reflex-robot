# Results manifest

Every number, table and figure reported in the paper maps to the sweep
config, variant, seeds and metric column it comes from. Run directories
live under `runs/<sweep>/<variant>[__<grid>]__s<seed>/` (git-ignored);
each holds `config.json`, `metrics.json` (with the config hash and the
evaluation set's SHA-256), `eval_rollouts.npz`, `params.npz` and
`history.csv`. `runs.csv` and `summary.md` in each sweep directory are
written by `python scripts/sweep.py summarize runs/<sweep>`; the tables
and figures in this directory by `scripts/analyze_*.py`.

Evaluation sets (committed under `src/reflexbot/evalsets/`, read only
through `reflexbot.evalset.load`): `wall_avoid_v1` (64 chips × 32 poses),
`wall_avoid_val_v1` (16 × 16), `ledge_v1` (32 chips × 64 poses),
`ledge_val_v1` (16 × 16). Validation sets are used for every selection
and loss-weight decision; the paper's numbers are on the `_v1` sets.

| Paper item | Sweep config(s) | Variants (arm) | Seeds | Source table / figure | Metric columns |
|---|---|---|---|---|---|
| E1, T1 collision rate vs mismatch and noise | `configs/sweeps/phase3_ideal.json`, `phase3_core.json`, `phase3_ext.json` | `trained` (trained in cell), `ideal_then` (ideally trained), `hand_g6`, `hand_g2` (hand circuit), `digital_g6` (digital reference) | 0–4 (trained, ideal_then); hand and digital are seed-free | `docs/results/phase3_robustness.md`, `phase3_collisions_vs_mismatch.png`, `phase3_collisions_vs_noise.png` | `collision_rate`, `se_cluster`, `mean_speed_mean`, `quiet_turn_rate_mean`, `min_clearance_mean` |
| T2 task validity (hand designs, memoryless maps) | `configs/sweeps/ledge_A.json` | `D0`, `D1`, `A0`, `A0w`, `A1` grids | 0 (eval only) | `docs/results/ledge_results.md`, Stage A | `encounter_success`, `encounter_stalled`, `encounter_wrong_heading`, `failure_rate` |
| T2 trained memoryless map (B3) | `configs/sweeps/ledge_B3.json` → `ledge_B3b.json` (test set, two-stage); `ledge_B3v1.json` → `ledge_B3v2.json` (validation) | `h8`, `h32`, `h128` | 0–4 (test), 0–2 (validation) | `docs/results/ledge_results.md`, "B3" sections | `encounter_success`, `encounter_stalled`, `encounter_wrong_heading`, `failure_rate`, `quiet_speed_mean` |
| T2 sampled digital RNN (B4) | `configs/sweeps/ledge_B4v1.json` → `ledge_B4v2.json` (validation, 150 + 150 steps); `ledge_B4d1.json` → `ledge_B4d2.json` (validation, 300 + 150, hidden 3/8, 0/8 bits); `ledge_B4p1.json` → `ledge_B4p2.json` (validation, periods 12.5–200 ms); `ledge_B4q1.json` (validation, ADC/DAC/weight quantization one at a time); `ledge_B4t1.json` → `ledge_B4t2.json` (test set, 12.5 and 50 ms, 5 seeds) | `p50`, `p100`, `p200`; `h3q0`, `h3q8`, `h8q0`, `h8q8`; `p12q0` … `p200q8`; `adc8`, `dac8`, `w8`; `p12q0`, `p12q8`, `p50q0` (test) | 0–2 (validation), 0–4 (test) | `docs/PLAN.md` "B4 diagnosis", "B4 control-period sweep", "B4 quantization ablation", "B4 on the test set" (paper E5 uses `ledge_B4t2`); `docs/results/ledge_results.md`, "B4" sections | as above, plus `quiet_speed_mean`, `heading_change_deg_mean`, `reverse_dist_mean` |
| E2, T2 vs circuit size | `configs/sweeps/ledge_B.json` → `ledge_B2.json` (two-stage) | `T0` (2 cells), `T1` (3 cells), `T2` (4 cells), `T1w` (warm start) | T0, T1: 0–4; T1w, T2: 0–2 | `docs/results/ledge_results.md`, "Stage B, stage 2" | `encounter_success`, `failure_rate`, `quiet_speed_mean`, `quiet_turn_rate_mean`, `min_wheel_clearance_mean`, `heading_change_deg_mean`, `recovery_time_mean` |
| E3, T2 robustness over mismatch × noise | `configs/sweeps/ledge_C.json`, `ledge_C2.json`, `ledge_C4.json`, `ledge_C5.json`, `ledge_C5b.json`, `ledge_C5d.json` | `A1`, `A0w`, `A0` (hand), `D1`, `D0` (digital), `T1`/`T1n` in `ledge_C2` (trained in cell), `T1d`/`T1dn` in `ledge_C4` (ideally trained), `T0`/`T0n` in `ledge_C5b`, `T0d`/`T0dn` in `ledge_C5d` | 0–4 at noise 0 for `T1`, `T1d`; 0–2 otherwise | `docs/results/ledge_results.md`, "Stage C"; `ledge_C_falls_vs_mismatch.png`, `ledge_C_success_vs_mismatch.png`, `ledge_C_margin_vs_mismatch.png`, `ledge_C_quiet_turn_vs_mismatch.png` | `failure_rate` (falls), `se_cluster`, `encounter_success`, `encounter_success_se_cluster`, `encounter_success_90`, `encounter_success_120` |
| E4, T2 vs DAC bits | `configs/sweeps/ledge_E4_round.json` (post-hoc rounding), `ledge_E4_train.json` (few-bit training), `ledge_E4_cont.json` (continuous control, same extra steps) | `b1`, `b2`, `b3`, `b4`, `b6` (rounding), `b1`–`b4` (training), `b0` (control) | 0–4 | `docs/PLAN.md` "E4 on T2, results"; `docs/results/paper/tab_e4.tex` | `failure_rate`, `encounter_success`, `encounter_stalled`, `encounter_wrong_heading` |
| E6, trainable time constant (ablation) | `configs/sweeps/ledge_E6tau1.json` → `ledge_E6tau2.json` (test set, three cells, `ctrl.train_tau`, two-stage); `ledge_E6c1.json` → `ledge_E6c2.json` (trained in the 10/20/30 % mismatch cells); `ledge_E6n1.json` → `ledge_E6n2.json` (mismatch 5/20 % × noise 0.2/0.5) | `T1r`; `T1r_m10`, `T1r_m20`, `T1r_m30`; `T1r_m5_n2` … `T1r_m20_n5` | 0–4 (main cell), 0–2 (other cells) | `docs/PLAN.md` "E6"; `docs/results/ledge_results.md`, "E6" section | `encounter_success`, `failure_rate`, `quiet_speed_mean`, the trained rates `r[*]` in `params.npz` |
| T3 bump escape, hand designs (Stage A) | `configs/sweeps/bump_A.json` (validation set `bump_val_v1`, ideal hardware and 5 %) | `D0`, `D1`, `A0`, `A0w`, `A1` grids | 0 (eval only) | `docs/PLAN.md` "Reflex 3"; `docs/results/bump_results.md` | `encounter_success`, `encounter_stalled`, `encounter_wrong_heading`, `failure_rate` (crashes), `min_wheel_clearance_mean` (min mu) |
| T3 bump escape, trained circuits | `configs/sweeps/bump_B.json` → `bump_B2.json` (test set `bump_v1`, 5 % mismatch, two-stage) | `T0` (2 cells), `T1` (3 cells), `T1r` (3 cells, trainable tau) | 0–4 | `docs/PLAN.md` "Reflex 3"; `docs/results/bump_results.md` | as above, plus `quiet_speed_mean`, `heading_change_deg_mean`, `reverse_dist_mean` |
| T3 bump escape, memoryless gate (B3) | `configs/sweeps/bump_B3v1.json` → `bump_B3v2.json` (validation set, two-stage) | `h8`, `h32`, `h128` | 0–2 | `docs/PLAN.md` "Reflex 3"; `docs/results/bump_results.md` | as above |
| T3 bump escape, robustness (Stage C) | `configs/sweeps/bump_C1.json` → `bump_C2.json` (trained and evaluated in the 10/20/30 % cells); `bump_H.json` (hand timers at 0–30 %) | `T1_m10` … `T1r_m30`; `A1`, `A0w`, `D1`, `D0` | 0–2 (trained); hand designs seed-free | `docs/PLAN.md` "Stage C, robustness on the bump task"; `docs/results/bump_results.md` | `encounter_success`, `failure_rate` (crashes), `encounter_stalled` |
| T3 bump escape, crash-tolerance sensitivity | `configs/sweeps/bump_D1.json` → `bump_D2.json` (`bump.crash_depth` 0.02) | `T0`, `T1` | 0–2 | `docs/PLAN.md` "Reflex 3"; `docs/results/bump_results.md` | as above, plus `min_wheel_clearance_mean` (min mu), `reverse_dist_mean` |
| Loss design and negative results | `configs/sweeps/ledge_B5.json`, `ledge_B5b.json`, `ledge_B5c.json`, `ledge_B5d1.json`, `ledge_B5d.json` (validation set) | loss-weight variants | 0–1 or 0–2 | `docs/results/ledge_results.md`, "Loss tier" sections | as above |
| Calibration (solver step, pricing gate) | `scripts/ledge_calibrate.py` | – | – | `docs/results/ledge_calibration.md` | – |
| T1 few-bit programming | `configs/sweeps/phase4_quant.json`, `phase4_quant_train.json`, `phase4_quant_train2.json` | rounding and few-bit training variants | 0–2 | `docs/results/phase4_fewbit.md` | `collision_rate`, `mean_speed_mean` |

Rows are added as experiments finish; a paper number that is not in this
table is not reportable.
