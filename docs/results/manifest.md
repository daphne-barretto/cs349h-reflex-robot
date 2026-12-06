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
| E6, recurrence ablation | `configs/sweeps/ledge_E6r1.json` → `ledge_E6r2.json`, `bump_E6r1.json` → `bump_E6r2.json` (two cells, recurrent couplings clamped to 0, 5 % mismatch, held-out sets); `ledge_E6rc1.json` → `ledge_E6rc2.json` (10/20/30 % cells) | `T0nr` (fixed tau), `T0nr_r` (trainable tau); `T0nr_m10` … `T0nr_r_m30` | 0–4 | `docs/PLAN.md` "E6, recurrence ablation"; `docs/results/ledge_results.md`, `bump_results.md` | `encounter_success`, `failure_rate`, `reverse_dist_mean`, `heading_change_deg_mean`; parameters in `params.npz` |
| 50 % mismatch: sign-flip diagnosis | `configs/sweeps/ledge_S1.json` → `ledge_S2.json` (two-stage with positive factors, `train_hw.positive`, `eval_hw.positive`); `ledge_S3.json` (curriculum last stage with positive factors, from `ledge_E6rc4`); standard arms `ledge_C` → `ledge_C2` (50 % cell), `ledge_E6rc5`, hand `A1` of `ledge_C` and `A1p` of `ledge_S1`; cross evaluations by `scripts/reeval.py --set eval_hw.positive=true|false` → `runs/ledge_S_std_on_pos`, `runs/ledge_S_pos_on_std`, `runs/ledge_S_cur_on_pos`, `runs/ledge_S_curpos_on_std` | `T1p`, `T0p`, `A1p`; `T0cp`, `T1cp`, `T1rcp`; `T1` (50 %), `T0_w_m50` … | 0–4 (T0p 0–2) | `docs/results/mismatch50.md` (`scripts/mismatch50.py`); `docs/PLAN.md` "50 % mismatch" | per-rollout `fell`, `recovered`, `encounter_valid`; mismatch factors read back with `reflexbot.mismatch` |
| Hand timer tuned per mismatch level (T2 and T3) | grid on the validation sets by `scripts/tune_hand.py grid` (1152 settings per level; `docs/results/hand_grid/<task>_m<level>.csv`); `scripts/tune_hand.py select` → `configs/sweeps/ledge_Ht.json`, `bump_Ht.json` (held-out, evaluation only); trained arms from `ledge_B2`, `ledge_C2`, `ledge_E6rc4`, `bump_B2`, `bump_C2`, `bump_Cw`; fixed hand timer `A1` of `ledge_C` and `bump_H` | `A1t_m5` … `A1t_m30` (tuned per level), `A1u_m5` … `A1u_m30` (one setting for every level) | 0 (evaluation only); trained arms 0–4 | `docs/results/hand_tuning.md` (`scripts/tune_hand.py report`); `docs/PLAN.md` "Tuned hand timer" | `encounter_success`, `failure_rate`; per-rollout `fell`, `recovered`, `encounter_valid` for the paired intervals |
| Power at 30 % mismatch on 256 new instances | evaluation set `ledge_power_v1` (`reflexbot.seeds`, `reflexbot/evalsets/ledge_power_v1.json`); `scripts/reeval.py --set eval.eval_set=ledge_power_v1` on `ledge_C2` (T1 at 30 %), `ledge_C` (A1 at 30 %), `ledge_E6rc4` (T1_w_m30, T0_w_m30), `ledge_Ht` (A1t_m30, A1u_m30) → `runs/ledge_power30` | `T1`, `A1`, `T1_w_m30`, `T0_w_m30`, `A1t_m30`, `A1u_m30` | 0–4 | `docs/results/power30.md` (`scripts/power30.py`); `docs/PLAN.md` "Power at 30 % mismatch" | per-rollout `fell`, `recovered`, `encounter_valid` |
| Paired intervals for the 2 cm bump curriculum, the no-recurrence circuits at 10–30 % and the minimal circuits | `bump_F1` → `bump_F2` → `bump_F3` → `bump_F4s`, `bump_B2`, `bump_H` scored by `scripts/reeval.py` with the fixed 2 cm settings → `runs/bump_test_2cm` (held-out), `runs/bump_val_2cm` (validation); `ledge_E6rc2`, `ledge_E6rc3`, `ledge_C2`, hand `A1` of `ledge_C`, validation `runs/ledge_val_cells`; `ledge_E6z1` → `ledge_E6z2`, `bump_E6z1` → `bump_E6z2`, `ledge_E6r2`, `bump_E6r2`, and `scripts/reeval.py --set ctrl.z_range=0,0` → `runs/ledge_zeroz`, `runs/bump_zeroz` | `T0`, `T1`, `T1r`; `T0nr_m10` … `T0nr_r_w_m30`; `T0min`, `T0min_r`, `T0nr`, `T0nr_r` | 0–4 | `docs/results/final_items.md` sections 2–4 (`scripts/final_items.py`); `docs/PLAN.md` entries of Nov 28 | `encounter_success`, `failure_rate`; per-rollout `fell`, `recovered`, `encounter_valid` |
| Solver-step convergence | `scripts/reeval.py --set sim.dt=0.00625` and `sim.dt=0.003125` on `ledge_B2`, `ledge_E6tau2`, `ledge_C`, `ledge_C2` (variants T0, T1, T1r, A1, D1) and `ledge_B4t2` → `runs/ledge_conv_dt6`, `runs/ledge_conv_dt3` | as listed | 0–4 | `docs/results/b4_period.md`, first section (`scripts/b4_period.py`) | `encounter_success`, `failure_rate` |
| E6, recurrence ablation under mismatch: diagnosis, transfer, warm start | validation diagnosis: `scripts/reeval.py --set eval.eval_set=ledge_val_v1 --set eval_hw.mismatch_rstd=<m>` on `ledge_E6r2` → `runs/ledge_val_E6r_mm0.1`, `_mm0.2`, `_mm0.3`; `configs/sweeps/ledge_E6rc3v.json` (warm start in the cell from the 5 % stage-2 circuits, 150 steps, turn weight 20, validation set). Held-out: `scripts/reeval.py --set eval_hw.mismatch_rstd=<m> --variants T0,T1,T1r,T0nr,T0nr_r` on `ledge_B2`, `ledge_E6tau2`, `ledge_E6r2` → `runs/ledge_transfer_mm0.1`, `_mm0.2`, `_mm0.3`; `configs/sweeps/ledge_E6rc3.json` (the warm-start recipe, feed-forward circuits), `ledge_E6rc4.json` (same recipe, T0, T1, T1r); `ledge_E6rc5.json` (50 % cell from the adapted 30 % circuits of `ledge_E6rc4`); `ledge_C5.json` → `ledge_C5b.json` (T0 from scratch in the cells) | `T0nr_w_m10` … `T0nr_r_w_m30`; `T0_w_m10` … `T1r_w_m30`; `T0`, `T1`, `T1r`, `T0nr`, `T0nr_r` (transfer); `T0` (C5b) | 0–4 | `docs/PLAN.md` "E6, recurrence ablation in the mismatch cells"; `docs/results/wr4_tables.md` ("mismatch cells", "only evaluated at the cell's mismatch") | `encounter_success`, `failure_rate`, `encounter_stalled`, `mean_speed_mean`; parameters through `controller.effective_params` |
| E6 under noise, like for like | `configs/sweeps/ledge_E6nf1.json` → `ledge_E6nf2.json` (fixed tau, both stages in the noise cell) against `ledge_E6n1.json` → `ledge_E6n2.json` (trainable tau); validation re-evaluation `runs/ledge_val_noise` | `T1f_m5_n2`, `T1f_m5_n5`, `T1f_m20_n2`, `T1f_m20_n5`; `T1r_m5_n2` … `T1r_m20_n5` | 0–4 | `docs/PLAN.md` "Like-for-like noise comparison"; `docs/results/wr4_tables.md` ("noise cells"); `docs/results/val_selection.md` | `encounter_success`, `failure_rate`, `encounter_stalled` |
| E6 under noise, warm start | `configs/sweeps/ledge_E6nw.json` (150 steps at turn weight 20 in the noise cell from the 5 % noise-free stage-2 circuits of `ledge_B2` (T1) and `ledge_E6tau2` (T1r); held-out); validation re-evaluation in `runs/ledge_val_noise` | `T1_w_m5_n2` … `T1_w_m20_n5`, `T1r_w_m5_n2` … `T1r_w_m20_n5` | 0–4 | `docs/PLAN.md` "Noise warm start"; `docs/results/wr4_tables.md` ("noise cells"); `docs/results/val_selection.md` | `encounter_success`, `failure_rate` |
| T3 bump escape, two-cell circuit in the mismatch cells (4 cm and 2 cm) | `configs/sweeps/bump_Cm1.json` → `bump_Cm2.json` (4 cm, from scratch in the 10/20/30 % cells, held-out); `bump_CmF1.json` → `bump_CmF2.json` → `bump_CmF3.json` → `bump_CmF4s.json` (tolerance curriculum 3.5 → 2.0 cm from `bump_Cm2`); `runs/bump_test_2cm_cells` = `scripts/reeval.py` with the fixed 2 cm criterion on `bump_CmF4s` and `bump_Cm2` (held-out `bump_v1`) | `T0_m10`, `T0_m20`, `T0_m30` | 0–4 | `docs/PLAN.md` "Bump escape, two-cell circuit in the mismatch cells"; `docs/results/wr4_tables.md` ("T3 bump escape, 4 cm tolerance: mismatch cells", "2 cm crash tolerance") | `encounter_success`, `encounter_fell_first`, `failure_rate`, `encounter_stalled`, `quiet_speed_mean`, `quiet_turn_rate_mean` |
| Minimal circuits (no recurrence, no biases) | `configs/sweeps/ledge_E6z1.json` → `ledge_E6z2.json`, `bump_E6z1.json` → `bump_E6z2.json` (trained bias-free); `runs/ledge_zeroz` = `scripts/reeval.py --set ctrl.z_range=0,0` on `ledge_E6r2`, `ledge_B2`, `ledge_E6tau2` (trained with biases, biases zeroed at evaluation) | `T0min`, `T0min_r`; `T0`, `T1`, `T1r`, `T0nr`, `T0nr_r` | 0–4 | `docs/PLAN.md` "Minimal circuits" | `encounter_success`, `failure_rate` |
| Validation-selected training | `scripts/reeval.py --set eval.eval_set=<validation set>` → `runs/ledge_val_5pct`, `runs/bump_val_5pct`, `runs/ledge_val_cells`, `runs/bump_val_cells`, `runs/ledge_val_noise`; `scripts/val_select.py` | every trained arm | 0–4 | `docs/results/val_selection.md` | validation and held-out `encounter_success`, `failure_rate` |
| Paired statistics | `scripts/paired_stats.py` on `eval_rollouts.npz` of `ledge_C2`, `ledge_C`, `ledge_C4`, `ledge_B2`, `ledge_E6tau2`, `ledge_E6r2`, `bump_B2`, `bump_C2`, `bump_H` | see headings | 0–4 | `docs/results/paired_stats.md` | per-rollout `fell`, `recovered`, `encounter_valid` |
| T3 bump escape at a 2 cm tolerance | `configs/sweeps/bump_F1.json` … `bump_F3.json`, `bump_F4s.json` (chosen final stage), `bump_F4.json`, `bump_F4l.json`, `bump_F5.json`, `bump_F6.json` (other candidates), `bump_Fz1` … `bump_Fz4` (bias-free), `bump_G1` → `bump_G2` (random init), `bump_A2cm` (hand grids); scored by `scripts/reeval.py` with the fixed 2 cm settings → `runs/bump_val_2cm` (validation), `runs/bump_test_2cm` (held-out, once) | `T0`, `T1`, `T1r`; hand `A1`, `A0w`, `D1` | 0–4 | `docs/results/bump_2cm.md`; `docs/PLAN.md` "Bump escape at 2 cm" | `encounter_success`, `encounter_fell_first`, `failure_rate`, `encounter_stalled`, `quiet_speed_mean`, `quiet_turn_rate_mean` |
| E5, speed as a controller time scale | `configs/sweeps/ledge_E5a1.json` → `ledge_E5a2.json` (analog, `sim.tau` 0.4/0.6/0.8 s), `ledge_E5d1.json` → `ledge_E5d2.json` (sampled digital, tau 0.2 k s, period 12.5 k ms); k = 1 from `ledge_B2`, `ledge_B4t2` | `T0_k2` … `T1_k4`; `p12q0_k2` … `p12q0_k4` | 0–4 | `docs/PLAN.md` "E5"; `docs/results/wr4_tables.md` | `encounter_success`, `failure_rate`, `quiet_speed_mean` |
| E5 with a time-scale warm start | `configs/sweeps/ledge_E5w2v.json` → `ledge_E5w3v.json` → `ledge_E5w4v.json` (validation set; k = 2 from `ledge_B2` T0/T1 and `ledge_B4t2` p12q0, then each level from the previous one; 150 steps, turn weight 20); held-out: `scripts/reeval.py --set eval.eval_set=ledge_v1` on the three sweeps → `runs/ledge_E5w_test`; save-resolution check: the same with `--set sim.n_save=961` on the analog variants → `runs/ledge_E5w_test_ns961` | `T0_k2` … `T1_k4`, `p12q0_k2` … `p12q0_k4` | 0–4 | `docs/PLAN.md` "E5 with a time-scale warm start"; `docs/results/wr4_tables.md` ("E5 with a time-scale warm start") | `encounter_success`, `failure_rate`, `encounter_stalled`, `reverse_dist_mean`, `heading_change_deg_mean` |
| T3 bump escape, mismatch warm start (4 cm) | `configs/sweeps/bump_Cw.json` (150 steps at turn weight 20 in the 10/20/30 % cell from the 5 % stage-2 circuits of `bump_B2`; held-out `bump_v1`); validation re-evaluation in `runs/bump_val_cells` | `T0_w_m10` … `T1r_w_m30` | 0–4 | `docs/PLAN.md` "Mismatch warm start on the bump task"; `docs/results/wr4_tables.md` ("T3 bump escape, 4 cm tolerance: mismatch cells"); `docs/results/val_selection.md` | `encounter_success`, `failure_rate` |
| Figure: validation-selected circuits vs the hand timer over mismatch (`docs/results/paper/fig_selected.pdf`) | `scripts/paper_figures.py::fig_selected`; held-out rows of `ledge_C2` (T1), `ledge_E6tau2` and `ledge_E6c2` (T1r), `bump_B2` and `bump_C2` (T1, T1r), hand `A1` from `ledge_C` and `bump_H`; selection from `runs/ledge_val_5pct`, `runs/ledge_val_cells`, `runs/bump_val_5pct`, `runs/bump_val_cells` | as listed | 0–4 | `docs/results/val_selection.md` | `encounter_success`, `failure_rate` |
| Figure: random start against mismatch warm start, per seed (`fig_warmstart`) | `scripts/paper_figures.py` (`fig_warmstart`): random start in the cell from `ledge_C5b` (T0), `ledge_C2` (T1), `ledge_E6c2` (T1r), `ledge_E6rc2` (T0nr_r); 5 % circuit adapted in the cell from `ledge_E6rc4` (T0, T1, T1r) and `ledge_E6rc3` (T0nr_r); hand analog timer from `ledge_C` (A1, noise 0) | variants as in those rows, mismatch 10 / 20 / 30 % | 0–4 | `docs/results/paper/fig_warmstart.pdf`, `.png` | `encounter_success` per run |
| Figure: E5, random start against time-scale warm start, per seed (`fig_e5`) | `scripts/paper_figures.py` (`fig_e5`): random start from `ledge_E5a2` (T0, T1) and `ledge_E5d2` (sampled); warm start from `runs/ledge_E5w_test` (held-out re-evaluation of `ledge_E5w2v`, `ledge_E5w3v`, `ledge_E5w4v`) | `T0_k2` … `p12q0_k4` | 0–4 | `docs/results/paper/fig_e5.pdf`, `.png` | `encounter_success` per run (a run without a judged encounter, i.e. one that creeps to the edge too late for the episode window, is drawn at 0) |
| Table: validation-selected circuit per family and cell, both recipes (`tab_selected`) | `scripts/paper_figures.py` (`tab_selected`): selection from `runs/ledge_val_cells` and `runs/bump_val_cells` (rule of `scripts/val_select.py`); held-out rows of `ledge_C5b` (T0), `ledge_C2` (T1), `ledge_E6c2` (T1r), `ledge_E6rc4` (5 % circuit adapted), `bump_Cm2` (T0), `bump_C2` (T1, T1r), `bump_Cw` (adapted); hand analog timer from `ledge_C` and `bump_H` (A1) | as in those rows, mismatch 10 / 20 / 30 % | selected among 0–4 | `docs/results/paper/tab_selected.tex` | `encounter_success`, `failure_rate` of the selected run |
| Derisking of the final ledge circuits | `scripts/reeval.py` on `ledge_B2` (T0, T1), `ledge_E6tau2` (T1r), `ledge_E6r2` (T0nr_r), `ledge_C` (A1 at 5 %, D1) with one override each → `runs/ledge_derisk_<name>`: `sim.dt=0.00625`; `sim.duration=36 sim.n_save=721`; `robot.wheel_gain` 0.95,1.05 / 1.05,0.95 / 0.9,1.1 / 1.1,0.9; `robot.cliff_len` 0.005 / 0.02; `robot.cliff_sensors` 3 cm / 5 cm ahead | as listed | 0–4 | `docs/results/derisk.md` (`scripts/derisk_table.py`); `docs/PLAN.md` "Derisking" | `encounter_success`, `failure_rate`, `encounter_stalled`, `quiet_turn_rate_mean` |
| Loss design and negative results | `configs/sweeps/ledge_B5.json`, `ledge_B5b.json`, `ledge_B5c.json`, `ledge_B5d1.json`, `ledge_B5d.json` (validation set) | loss-weight variants | 0–1 or 0–2 | `docs/results/ledge_results.md`, "Loss tier" sections | as above |
| Calibration (solver step, pricing gate) | `scripts/ledge_calibrate.py` | – | – | `docs/results/ledge_calibration.md` | – |
| T1 few-bit programming | `configs/sweeps/phase4_quant.json`, `phase4_quant_train.json`, `phase4_quant_train2.json` | rounding and few-bit training variants | 0–2 | `docs/results/phase4_fewbit.md` | `collision_rate`, `mean_speed_mean` |

Rows are added as experiments finish; a paper number that is not in this
table is not reportable.

<!-- seed counts: begin -->

## Seed counts of every arm in the pipeline

Generated by `scripts/seed_counts.py` from the sweep definitions in `configs/paper.json` and the saved circuits in `checkpoints/`. A *cell* is one grid point of a variant (a mismatch level, a noise level). Hand designs and digital references have no training seed: they are one run per cell.

| sweep | variant (arm) | trained | cells | seeds per cell | runs | saved in `checkpoints/` |
|---|---|---|---|---|---|---|
| `bump_B` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_B` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_B` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_B2` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_B2` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_B2` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1r_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1r_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_C1` | `T1r_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1r_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1r_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_C2` | `T1r_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm1` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm1` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm1` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm2` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm2` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_Cm2` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF1` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF1` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF1` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF2` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF2` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF2` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF3` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF3` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF3` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF4s` | `T0_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF4s` | `T0_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_CmF4s` | `T0_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T0_w_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1_w_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1r_w_m10` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T0_w_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1_w_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1r_w_m20` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T0_w_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1_w_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_Cw` | `T1r_w_m30` | yes | 1 | 5 | 5 | 5 |
| `bump_E6r1` | `T0nr` | yes | 1 | 5 | 5 | 5 |
| `bump_E6r1` | `T0nr_r` | yes | 1 | 5 | 5 | 5 |
| `bump_E6r2` | `T0nr` | yes | 1 | 5 | 5 | 5 |
| `bump_E6r2` | `T0nr_r` | yes | 1 | 5 | 5 | 5 |
| `bump_E6z1` | `T0min` | yes | 1 | 5 | 5 | 5 |
| `bump_E6z1` | `T0min_r` | yes | 1 | 5 | 5 | 5 |
| `bump_E6z2` | `T0min` | yes | 1 | 5 | 5 | 5 |
| `bump_E6z2` | `T0min_r` | yes | 1 | 5 | 5 | 5 |
| `bump_F1` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_F1` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_F1` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_F2` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_F2` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_F2` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_F3` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_F3` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_F3` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_F4s` | `T0` | yes | 1 | 5 | 5 | 5 |
| `bump_F4s` | `T1` | yes | 1 | 5 | 5 | 5 |
| `bump_F4s` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `bump_H` | `A1` | no | 5 | 1 | 5 | 5 |
| `bump_H` | `A0w` | no | 5 | 1 | 5 | 5 |
| `bump_H` | `D1` | no | 1 | 1 | 1 | 1 |
| `bump_H` | `D0` | no | 1 | 1 | 1 | 1 |
| `ledge_A` | `D0` | no | 9 | 1 | 9 | 9 |
| `ledge_A` | `D1` | no | 6 | 1 | 6 | 6 |
| `ledge_A` | `A0` | no | 8 | 1 | 8 | 8 |
| `ledge_A` | `A0w` | no | 12 | 1 | 12 | 12 |
| `ledge_A` | `A1` | no | 24 | 1 | 24 | 24 |
| `ledge_B` | `T0` | yes | 1 | 5 | 5 | 5 |
| `ledge_B` | `T1` | yes | 1 | 5 | 5 | 5 |
| `ledge_B` | `T1w` | yes | 1 | 5 | 5 | 5 |
| `ledge_B` | `T1_600` | yes | 1 | 2 | 2 | 2 |
| `ledge_B` | `T2` | yes | 1 | 5 | 5 | 5 |
| `ledge_B2` | `T0` | yes | 1 | 5 | 5 | 5 |
| `ledge_B2` | `T1` | yes | 1 | 5 | 5 | 5 |
| `ledge_B2` | `T1w` | yes | 1 | 5 | 5 | 5 |
| `ledge_B2` | `T2` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3` | `h8` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3` | `h32` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3` | `h128` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3b` | `h8` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3b` | `h32` | yes | 1 | 5 | 5 | 5 |
| `ledge_B3b` | `h128` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t1` | `p12q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t1` | `p12q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t1` | `p50q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t2` | `p12q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t2` | `p12q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_B4t2` | `p50q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_C` | `A1` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `A1n` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `A0w` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `A0wn` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `A0` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `A0n` | no | 6 | 1 | 6 | 6 |
| `ledge_C` | `D0` | no | 1 | 1 | 1 | 1 |
| `ledge_C` | `D1` | no | 1 | 1 | 1 | 1 |
| `ledge_C` | `T1` | yes | 6 | 5 | 30 | 30 |
| `ledge_C2` | `T1` | yes | 6 | 5 | 30 | 30 |
| `ledge_C2` | `T1n` | yes | 6 | 5 | 30 | 0 |
| `ledge_C4` | `T1d` | no | 6 | 5 | 30 | 30 |
| `ledge_C4` | `T1dn` | no | 6 | 5 | 30 | 0 |
| `ledge_C5` | `T0` | yes | 6 | 5 | 30 | 30 |
| `ledge_C5b` | `T0` | yes | 6 | 5 | 30 | 14 |
| `ledge_C5b` | `T0n` | yes | 6 | 3 | 18 | 0 |
| `ledge_E2n6` | `T3` | yes | 1 | 5 | 5 | 5 |
| `ledge_E2n6b` | `T3` | yes | 1 | 5 | 5 | 5 |
| `ledge_E4_cont` | `b0` | yes | 1 | 5 | 5 | 5 |
| `ledge_E4_round` | `b1` | no | 1 | 5 | 5 | 5 |
| `ledge_E4_round` | `b2` | no | 1 | 5 | 5 | 5 |
| `ledge_E4_round` | `b3` | no | 1 | 5 | 5 | 5 |
| `ledge_E4_round` | `b4` | no | 1 | 5 | 5 | 5 |
| `ledge_E4_round` | `b6` | no | 1 | 5 | 5 | 5 |
| `ledge_E4_train` | `b1` | yes | 1 | 5 | 5 | 0 |
| `ledge_E4_train` | `b2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E4_train` | `b3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E4_train` | `b4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T1_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T1_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a1` | `T1_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T1_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T1_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5a2` | `T1_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d1` | `p12q0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d1` | `p12q0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d1` | `p12q0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d2` | `p12q0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d2` | `p12q0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5d2` | `p12q0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w2v` | `T0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w2v` | `T1_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w2v` | `p12q0_k2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w3v` | `T0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w3v` | `T1_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w3v` | `p12q0_k3` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w4v` | `T0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w4v` | `T1_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E5w4v` | `p12q0_k4` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c1` | `T1r_m10` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c1` | `T1r_m20` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c1` | `T1r_m30` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c2` | `T1r_m10` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c2` | `T1r_m20` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6c2` | `T1r_m30` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n1` | `T1r_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n1` | `T1r_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n1` | `T1r_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n1` | `T1r_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n2` | `T1r_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n2` | `T1r_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n2` | `T1r_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6n2` | `T1r_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf1` | `T1f_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf1` | `T1f_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf1` | `T1f_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf1` | `T1f_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf2` | `T1f_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf2` | `T1f_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf2` | `T1f_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nf2` | `T1f_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6tau1` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6tau2` | `T1r` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6nw` | `T1_w_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1r_w_m5_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1_w_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1r_w_m5_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1_w_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1r_w_m20_n2` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1_w_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6nw` | `T1r_w_m20_n5` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6r1` | `T0nr` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6r1` | `T0nr_r` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6r2` | `T0nr` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6r2` | `T0nr_r` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_r_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_r_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc1` | `T0nr_r_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_r_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_r_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc2` | `T0nr_r_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_w_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_r_w_m10` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_w_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_r_w_m20` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_w_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc3` | `T0nr_r_w_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc4` | `T0_w_m10` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T1_w_m10` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T1r_w_m10` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T0_w_m20` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T1_w_m20` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T1r_w_m20` | yes | 1 | 5 | 5 | 0 |
| `ledge_E6rc4` | `T0_w_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc4` | `T1_w_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc4` | `T1r_w_m30` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc5` | `T0_w_m50` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc5` | `T1_w_m50` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6rc5` | `T1r_w_m50` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6z1` | `T0min` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6z1` | `T0min_r` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6z2` | `T0min` | yes | 1 | 5 | 5 | 5 |
| `ledge_E6z2` | `T0min_r` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p3q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p3q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p6q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p6q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p12q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p12q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p25q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p25q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p50q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p50q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p100q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P1` | `p100q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p3q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p3q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p6q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p6q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p12q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p12q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p25q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p25q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p50q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p50q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p100q0` | yes | 1 | 5 | 5 | 5 |
| `ledge_P2` | `p100q8` | yes | 1 | 5 | 5 | 5 |
| `ledge_S1` | `T1p` | yes | 1 | 5 | 5 | 5 |
| `ledge_S1` | `T0p` | yes | 1 | 3 | 3 | 3 |
| `ledge_S1` | `A1p` | no | 1 | 1 | 1 | 1 |
| `ledge_S2` | `T1p` | yes | 1 | 5 | 5 | 5 |
| `ledge_S2` | `T0p` | yes | 1 | 3 | 3 | 3 |
| `ledge_S3` | `T0cp` | yes | 1 | 5 | 5 | 5 |
| `ledge_S3` | `T1cp` | yes | 1 | 5 | 5 | 5 |
| `ledge_S3` | `T1rcp` | yes | 1 | 5 | 5 | 5 |
| `phase3_ideal` | `digital_g6` | no | 1 | 1 | 1 | 1 |
| `phase3_ideal` | `digital_g2` | no | 1 | 1 | 1 | 1 |
| `phase3_ideal` | `hand_g6` | no | 1 | 1 | 1 | 1 |
| `phase3_ideal` | `hand_g2` | no | 1 | 1 | 1 | 1 |
| `phase3_ideal` | `trained` | yes | 1 | 5 | 5 | 5 |
| `phase3_core` | `hand_g6` | no | 10 | 1 | 10 | 0 |
| `phase3_core` | `hand_g2` | no | 10 | 1 | 10 | 0 |
| `phase3_core` | `trained` | yes | 10 | 5 | 50 | 0 |
| `phase3_core` | `ideal_then` | no | 10 | 5 | 50 | 0 |
| `phase3_ext` | `hand_g6` | no | 4 | 1 | 4 | 0 |
| `phase3_ext` | `hand_g2` | no | 4 | 1 | 4 | 0 |
| `phase3_ext` | `trained` | yes | 4 | 5 | 20 | 0 |
| `phase3_ext` | `ideal_then` | no | 4 | 5 | 20 | 0 |
| `phase3_ext` | `hand_g6_noise` | no | 4 | 1 | 4 | 0 |
| `phase3_ext` | `hand_g2_noise` | no | 4 | 1 | 4 | 0 |
| `phase3_ext` | `ideal_then_noise` | no | 4 | 5 | 20 | 0 |
| `phase3_ext` | `trained_noise` | yes | 4 | 5 | 20 | 0 |
| `ledge_Ht` | `A1t_m5` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1t_m10` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1t_m20` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1t_m30` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1u_m5` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1u_m10` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1u_m20` | no | 1 | 1 | 1 | 1 |
| `ledge_Ht` | `A1u_m30` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1t_m5` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1t_m10` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1t_m20` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1t_m30` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1u_m5` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1u_m10` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1u_m20` | no | 1 | 1 | 1 | 1 |
| `bump_Ht` | `A1u_m30` | no | 1 | 1 | 1 | 1 |

Total: 1702 runs, 1057 with a saved circuit.

<!-- seed counts: end -->
