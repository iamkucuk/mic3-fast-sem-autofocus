# Full Benchmark Results and Stress Tests

This document holds the full tables, equal-footing controls, per-session diagnostics, and separate lens-lag and shot-noise stress tests moved out of the root [README.md](../README.md). The replay script checks the full record of these results, [results-record.md](results-record.md), against the raw logs, and checks that every number on this page appears in a checked file.

All numbers reported here are **development** results (not blind or confirmatory). The 14 evaluation volumes (`vol_18` through `vol_31`, 2 recording sessions, 10,206 starts) were scored 19 times during development (recorded in [the 19-look evaluation log](../BLIND_LOOKS.md)), the default local sharpness-polish thresholds were chosen while inspecting all 40 volumes (`spikes/3.25-sem-fastgym/controller.py:5-7`, so the evaluation is not fully blind), and the 7-fold leave-one-session-out models train across the two evaluation recording days.

## 1. Full zero-lag SEM-FASTGym comparison (14 controllers)

Protocol: unchanged zero-lag SEM-FASTGym benchmark (Zhang et al., 2026), 40 Hitachi SU7000 volumes across 7 recording sessions, open-world margin 2, start frame counted as step 1, exact success only when stopping at `(0, 0, 0)` within the frame budget (50, 25, or 15 frames).

Reproduce with `python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay`, `python3 pcp_fusion/replay_pcp_fusion.py --replay`, `python3 side_325_next5/replay_side_325_next5.py --replay`, `python3 deepfocus5_loso/replay_deepfocus5.py --replay`, and `python3 -O organizer_baselines/replay_orgbase.py --replay` (run inside `spikes/3.25-sem-fastgym/`).

| Controller (all results: development) | 14 eval vols: 50 / 25 / 15 frames (% exact, higher is better) | All 40 vols: 50 / 25 / 15 frames (% exact, higher is better) | Split and protocol note |
|---|---:|---:|---|
| 5-crop DeepFocus, 3-iteration loop (Schubert et al., 2024) | 2.20 / 2.20 / 2.20% | 3.05 / 3.05 / 3.05% | 7-fold leave-one-session-out, 32% training schedule (~7 h per fold for full schedule) |
| MAPFoSt + return-to-best (Binding et al., 2013) | 11.39 / 11.39 / 8.69% | 18.58 / 18.58 / 14.94% | 7-fold leave-one-session-out classical 2-frame baseline |
| BEACON GP-BO + return-to-best (Pattison et al., 2025) | 25.15 / 14.83 / 3.65% | 24.32 / 13.82 / 3.59% | 7-fold leave-one-session-out transferred STEM Bayesian optimization |
| 5-crop DeepFocus + return-to-best (Schubert et al., 2024) | 28.45 / 23.19 / 12.99% | 25.85 / 22.65 / 13.57% | 7-fold leave-one-session-out loop variant, 32% training schedule |
| SEM-FASTGym RL (out-of-sample) + return-to-best (Zhang et al., 2026) | 78.89 / 74.31 / 44.99% | 76.27 / 73.18 / 47.08% | Retrained out-of-sample on 26 design volumes (5-day leave-one-day-out on design volumes) + return-to-best; caps 25 and 15 lie outside 50-step training budget |
| 5-crop DeepFocus + same sharpness polish (Schubert et al., 2024) | 79.10 / 72.83 / 33.85% | 80.10 / 73.19 / 33.61% | 32% schedule DeepFocus + shared sharpness polish (`controller.py:5-7`, not fully blind) |
| Quadratic line search (Zhang et al., 2026; strongest 50-frame baseline) | 83.79 / 8.99 / 0.14% | 78.55 / 11.24 / 0.15% | Unchanged upstream `run_baselines.py` (commit `95d5048`), 5-fold CV selected at 50 frames, no return-to-best wrapper |
| Sharpness polish alone, thresholds chosen leave-session-out | 86.67 / 85.56 / 52.35% | 90.47 / 87.54 / 57.40% | Structure-tensor polish alone (`controller.py:5-7`, not fully blind) |
| SEM-FASTGym RL (out-of-sample) + same sharpness polish | 86.91 / 79.35 / 45.42% | 88.93 / 80.10 / 48.07% | Frozen out-of-sample RL bundles + identical sharpness polish stage (0 anchor differences across 20,412 episodes) |
| Train-26-only jump network + constant stub router | 94.48 / 90.85 / n/a | - | Trained strictly on the 26 design volumes (0 evaluation volumes); constant stub router, no stop head |
| **Training-free controller (0 learned weights)** | **94.54 / 92.55 / 79.39%** | **96.14 / 94.84 / 84.58%** | Hand-off tuned on 26 design volumes; polish thresholds from all 40 volumes (`controller.py:5-7`, not fully blind) |
| 7-fold typed-head jump network + sharpness polish | 97.06 / 92.13 / 66.19% | 98.30 / 93.00 / 72.31% | 7-fold leave-one-session-out + sharpness polish (cross-day folds across the 2 evaluation days) |
| Two-regime budget fusion (< 20 frames training-free, else 7-fold jump network) | 97.06 / 92.13 / 75.22% | 98.30 / 93.00 / 82.89% | Hand-set budget threshold; 7-fold leave-one-session-out at 50 frames |
| **Combined 3-regime controller** | **97.06 / 94.34 / 79.39%** | **98.30 / 95.97 / 84.58%** | < 20 frames training-free; 20 to 37 frames 7-fold jump-network warm start + training-free; >= 38 frames 7-fold jump network + polish |

**Exact start counts behind key rows:**

| Controller | 14 eval vols: 50 / 25 / 15 frames (of 10,206 starts) | All 40 vols: 50 / 25 / 15 frames (of 25,346 starts) |
|---|---:|---:|
| 5-crop DeepFocus + return-to-best (Schubert et al., 2024) | 2,904 / 2,367 / 1,326 | 6,552 / 5,741 / 3,440 |
| SEM-FASTGym RL (out-of-sample) + return-to-best | 8,052 / 7,584 / 4,592 | 19,332 / 18,549 / 11,934 |
| Quadratic line search (Zhang et al., 2026) | 8,552 / 918 / 14 | 19,910 / 2,850 / 39 |
| SEM-FASTGym RL (out-of-sample) + same sharpness polish | 8,870 / 8,098 / 4,636 | 22,541 / 20,303 / 12,184 |
| **Training-free controller (0 learned weights)** | **9,649 / 9,446 / 8,103** | **24,367 / 24,039 / 21,437** |
| **Combined 3-regime controller** | **9,906 / 9,628 / 8,103** | **24,915 / 24,325 / 21,437** |

**In-sample upstream RL checkpoint note:** The released upstream RL checkpoint (`plain47_64_64_32_all40`) was trained on all 40 volumes, which creates a +9.28 percentage point optimistic leak on the 14 evaluation volumes compared with the out-of-sample retrained RL baseline. That in-sample checkpoint reaches 88.17 / 80.69 / 47.22% on the 14 evaluation volumes (87.82 / 81.38 / 51.95% on all 40 volumes), and 90.74 / 82.51 / 47.49% on the 14 evaluation volumes (92.07 / 84.34 / 53.05% on all 40 volumes) when given the same sharpness polish. Even against that in-sample RL + polish upper bound on the 14 evaluation volumes, the training-free controller leads by +3.80 / +10.04 / +31.90 percentage points (all 95% confidence intervals above 0).

## 2. Unchanged upstream SEM-FASTGym baselines (5-fold cross-validation)

All 8 completed classical baselines from Zhang et al. (2026) were run with unchanged upstream `scripts/run_baselines.py --main-budget 50 --no-plot` (commit `95d5048`, canonical 5-fold CV, per-fold selection at 50 frames on 96 starts per training volume, no return-to-best wrapper). Live simulator parity on `stop_at_start` matched 25,346 of 25,346 episodes with 0 mismatches. Two imitation baselines (`imitation_dagger` and `imitation_dagger_aug`) were not run because they require building three extra upstream caches plus 5-fold CPU MLP training outside the available compute window.

Reproduce with `python3 -O organizer_baselines/replay_orgbase.py --replay` (23.0 s on CPU). Full log report: [the 5-fold baseline report](../spikes/3.25-sem-fastgym/organizer_baselines/RESULTS.md).

| Upstream method (5-fold CV, development) | 14 eval vols: 50 / 25 / 15 frames (% exact, higher is better) | All 40 vols: 50 / 25 / 15 frames (% exact, higher is better) | Training-free minus method at 50 frames, 14 vols (pp, 95% CI) | Method minus RL (out-of-sample) at 50 frames, 14 vols (pp, 95% CI) |
|---|---:|---:|---:|---:|
| Quadratic line search (Zhang et al., 2026) | 83.79 / 8.99 / 0.14% | 78.55 / 11.24 / 0.15% | +10.75 (+3.37 to +19.66) | +4.90 (-1.11 to +10.82, tie) |
| Greedy hill climb | 76.59 / 6.51 / 0.14% | 70.45 / 6.70 / 0.15% | +17.95 (+12.83 to +24.90) | -2.30 (-10.17 to +3.94, tie) |
| Nelder-Mead (Rudnaya et al., 2011) | 29.37 / 2.12 / 0.00% | 31.58 / 2.65 / 0.01% | +65.18 (+52.50 to +78.80) | -49.53 (-64.74 to -34.90) |
| Coordinate sweep (Batten, 2000) | 28.03 / 0.00 / 0.00% | 31.67 / 0.00 / 0.00% | +66.51 (+56.00 to +77.08) | -50.86 (-64.51 to -36.70) |
| Gaussian-process exploit (RBF GP) | 12.40 / 12.39 / 11.04% | 12.79 / 12.77 / 11.30% | +82.14 (+74.37 to +89.37) | -66.49 (-76.30 to -55.68) |
| Fourier sharpness ratio (Ong et al., 1997) | 12.35 / 11.45 / 5.30% | 16.61 / 15.96 / 9.16% | +82.20 (+64.30 to +97.05) | -66.55 (-81.44 to -49.40) |
| Random sampling | 6.44 / 0.00 / 0.00% | 7.38 / 0.00 / 0.00% | +88.11 (+79.28 to +93.42) | -72.46 (-81.92 to -60.41) |
| Stop at start (reference floor) | 0.14 / 0.14 / 0.14% | 0.16 / 0.16 / 0.16% | +94.41 (+85.28 to +99.75) | -78.76 (-88.28 to -66.62) |

**Cap-25 selection control (`--main-budget 25`):** Re-selecting per fold specifically for a 25-frame cap keeps every classical baseline below 9% on the 14 evaluation volumes (quadratic line search 8.99%, coordinate sweep 8.49%, hill climb 8.20%, Nelder-Mead 5.69%, random sampling 1.36%, stop at start 0.14%) and below 12% across all 40 volumes.

## 3. Per-method configuration and equal-footing table

| Method family | Selection protocol | Return-to-best wrapper | Starts evaluated (14 vols / 40 vols) | Protocol difference to note |
|---|---|---:|---:|---|
| 8 upstream classical methods (Zhang et al., 2026) | Canonical 5-fold CV, per-fold grid at 50 frames on 96 starts per training volume (6 fast methods also re-selected at 25 frames) | No | 10,206 / 25,346 | Each fold's 32 training volumes include evaluation volumes; no return-to-best wrapper; DAgger arms not run |
| SEM-FASTGym RL (out-of-sample) + return-to-best | Trained on 26 design volumes for evaluation set; 5-day leave-one-day-out on design volumes; trained at 50 frames | Yes | 10,206 / 25,346 | Uses return-to-best wrapper; 25- and 15-frame caps fall outside 50-step training budget |
| SEM-FASTGym RL (out-of-sample) + same sharpness polish | Same frozen out-of-sample RL bundles + identical sharpness polish stage | No (Stage-2 polish) | 10,206 / 25,346 | Shares the all-40 polish thresholds (`controller.py:5-7`) with the training-free controller |
| Training-free controller | Hand-off tuned on 26 design volumes; polish thresholds chosen on all 40 volumes | No (Stage-2 polish) | 10,206 / 25,346 | Polish thresholds chosen on all 40 volumes (`controller.py:5-7`, development on every split) |

## 4. Equal-footing controls, recording-day bootstrap, and diagnostics

- **Training-free vs quadratic line search (paired volume bootstrap, 10,000 resamples):** At 50 frames, the training-free controller beats quadratic line search by +10.75 percentage points (+3.37 to +19.66, 9 wins / 4 ties / 1 loss on `vol_18`: 721 vs 726) on the 14 evaluation volumes, and by +17.58 percentage points (+9.51 to +26.80, 23 wins / 15 ties / 2 losses) across all 40 volumes. The combined controller leads by +13.27 percentage points (+4.74 to +23.04, 10 of 14 volumes) on the 14 evaluation volumes and +19.75 percentage points (+10.34 to +30.96) across all 40 volumes.
- **Training-free vs out-of-sample RL + return-to-best:** On the 14 evaluation volumes, the training-free controller leads by +15.65 percentage points (+10.23 to +21.25, 14 of 14 volumes) at 50 frames, +18.24 percentage points (+12.61 to +23.90, 14 of 14 volumes) at 25 frames, and +34.40 percentage points (+28.23 to +40.77, 14 of 14 volumes) at 15 frames. Across all 40 volumes, the margins are +19.87 (+13.36 to +27.07), +21.66 (+15.92 to +27.87), and +37.49 (+32.24 to +42.67) percentage points. The combined controller leads out-of-sample RL at 50 frames on the 14 evaluation volumes by +18.17 percentage points (+11.17 to +25.92, 14 of 14 volumes).
- **Out-of-sample RL + identical sharpness polish control (`fairness_rl_polish/replay_rl_polish.py`):**
  - On the 14 evaluation volumes (10,206 starts), adding the identical polish stage lifts out-of-sample RL from 78.89 / 74.31 / 44.99% to 86.91 / 79.35 / 45.42% (+8.01 / +5.04 / +0.43 percentage points). The training-free controller still leads at all three budgets by +7.63 (+3.61 to +12.22, 12 wins / 0 ties / 2 losses), +13.21 (+8.16 to +18.57, 14 of 14 wins), and +33.97 (+27.89 to +40.26, 14 of 14 wins) percentage points.
  - Across all 40 volumes (25,346 starts), out-of-sample RL + polish reaches 88.93 / 80.10 / 48.07%, and the training-free controller leads by +7.20 (+4.28 to +10.16), +14.74 (+10.66 to +18.75), and +36.51 (+31.59 to +41.29) percentage points.
  - On the 26 design volumes alone (5-day leave-one-day-out, 15,140 starts), polish lifts out-of-sample RL from 74.50 / 72.42 / 48.49% to 90.30 / 80.61 / 49.85% (+15.79 / +8.19 / +1.36 percentage points), and the training-free controller (97.21 / 96.39 / 88.07%) still leads by +6.92 (+3.05 to +10.99, 17 wins / 9 ties / 0 losses), +15.77 (+10.07 to +21.44, 25 wins / 1 tie / 0 losses), and +38.22 (+31.23 to +44.75, 26 of 26 wins) percentage points.
- **7-session recording-day cluster bootstrap (`day_cluster/day_cluster_bootstrap.py`):** Resampling the 7 recording days across all 40 volumes (training-free minus 7-fold typed-head jump network) yields a statistical tie at 50 frames (-2.16 percentage points, -5.49 to +0.27), and gains for the training-free controller at 25 frames (+1.84 percentage points, +0.24 to +4.81) and 15 frames (+12.27 percentage points, +7.12 to +19.10). Because the 14 evaluation volumes span only 2 recording sessions, at 25 frames the training-free controller leads on `2026-10-08` (+1.63 percentage points) and trails on `2026-10-29` (-0.78 percentage points).
- **25-frame warm-start splice (`side_325_next5/replay_side_325_next5.py`):** Adding the 7-fold jump-network reach-clipped warm start at 25 frames lifts the combined controller from 92.55% to 94.34% on the 14 evaluation volumes (+1.78 percentage points, +182 net episodes, 14-volume CI +0.42 to +3.30, 12 wins / 1 tie / 1 loss) and from 94.84% to 95.97% across all 40 volumes (+1.13 percentage points, +286 net episodes, 40-volume CI +0.33 to +1.55, 7-day CI +0.44 to +1.92), with 0 differing episodes at 50 and 15 frames.
- **5-crop DeepFocus per-session error (`deepfocus5_loso/replay_deepfocus5.py`):** Retrained to 32% of upstream's 1M-step schedule (~7 hours per fold needed for full schedule). Leave-one-session-out lattice 5-crop MAE versus predicting zero (grid steps per axis, lower is better): `2026-03-29` 1.642 vs 1.714, **`2026-04-03` 1.998 vs 1.714 (worse than zero)**, `2026-08-24` 2.399 vs 2.727, `2026-08-27` 1.991 vs 2.222, `2026-10-08` 2.014 vs 2.222, `2026-10-29` 1.824 vs 2.222, `2026-10-31` 1.714 vs 2.222.
- **Train-26-only stub router check:** Training the jump network strictly on the 26 design volumes (0 evaluation volumes) with a constant stub router and no stop head reaches 94.48 / 90.85% on the 14 evaluation volumes (-2.58 percentage points below the 7-fold jump network's 97.06% at 50 frames).
- **Volume sensitivity and outer-shell drift seams:** On the 14 evaluation volumes at 15 frames, `vol_25` accounts for 424 of the 426 extra successes added by sharpness polish. At 50 frames, 395 of 420 wrong stops sit on 3 outer-shell drift seams (shown in [unmodified micrographs of the three outer-shell drift seams](../spikes/3.25-sem-fastgym/figures/seam_traps_unmodified.png)).

## 5. Latency and live simulator parity measurements

Two separate CPU benchmarks and two separate live simulator parity suites exist in the repository; each measures a different scope:

| Measurement | Training-free controller | Combined controller | Scope and source log |
|---|---:|---:|---|
| Live single-thread CPU latency (reported in `SUMMARY.pdf`) | 9.47 ms per call | 24.11 ms per call | Full live controller evaluation (`pcp_fusion/RESULTS.md`, `side_325_next5/replay_side_325_next5.py`) |
| 200-call microbenchmark on `vol_25` micrographs | 4.73 ms per step | - | Single-volume timing of 388x388 PNGs: sharpness metric 3.77 ms, polar Fourier descriptor 1.07 ms, lag-aware controller 4.64 ms per step (`larmor_hysteresis_v2/logs/per_call_latency.csv.gz`) |
| Headline live unmemoized simulator parity (`SUMMARY.pdf`) | 216 of 216 episodes, 0 mismatches | 216 of 216 episodes, 0 mismatches | Across 18 volumes (`unified_3regime/RESULTS.md`, `pcp_fusion/RESULTS.md`) |
| Lag-study live unmemoized simulator parity | 340 of 340 episodes, 0 mismatches | - | Across 17 volumes on unmodified PNGs (`larmor_hysteresis_v2/logs/live_semsim_parity.json`) |

## 6. Separate stress tests: assumed lens backlash, eddy lag, drift, and shot noise

These experiments (`spikes/3.25-sem-fastgym/larmor_hysteresis_v2/` and `spikes/3.25-sem-fastgym/side_325b/`) are separate from the zero-lag headline above. All lag, backlash, eddy-current, drift, shot-noise, and wall-time magnitudes (`w=1, 2` steps, 30-DAC Z backlash, eddy decay `alpha=0.55`, Z drift `0.04` step/frame, scalar noise `sigma_S=0.015`, frame acquisition time `0.50 s`, coil inductance ratio `10:1`) are **assumed stress parameters**, not calibrated measurements from an instrument.

### Lens-hysteresis and lag stress study (`larmor_hysteresis_v2/`)

- **Provenance:** The 14 evaluation volumes were scored by lag-aware controller v2.0 (commit `53e6d56`) and re-scored by v2.1 (commit `15b2f1d`) after 373 controller lines and 16 simulator lines changed, making v2.1 a second look (not blind). Only the lag-aware controller was tuned for lag (on the 26 design volumes), and the post-look simulator wrapper edit lowered wrapped RL baselines on the 14 evaluation volumes (for example from 74.11% to 70.54% on 1-step Z backlash). The combined-controller rows in `larmor_hysteresis_v2/RESULTS.md` refer to the pre-splice combined controller (the 25-frame warm-start splice was not run under assumed lag).
- **Zero-lag regression and modeled wall time (14 evaluation volumes, 50 frames):** On zero-lag H0, the lag-aware controller v2.1 scores 88.92 / 73.93% at 50 / 25 frames (88.62 / 75.11% on all 40 volumes; v2.0 scored 89.01% at 50 frames). That loses to the zero-lag training-free controller (94.54%, -5.62 percentage points, -9.12 to -2.45) while beating out-of-sample RL (78.89%, +10.02 percentage points, +3.99 to +15.93; +12.35 percentage points on all 40 volumes). On modeled parallel wall time (`t_acq=0.50 s` assumed), the lag-aware controller cuts direction reversals by 41.2% (13.39 vs 22.76 reversals for the training-free controller) but uses more steps (28.25 vs 22.62) and takes longer overall (21.69 s vs 18.77 s for the training-free controller and 17.76 s for out-of-sample RL).
- **Assumed lag regimes on the 14 evaluation volumes (50 frames, v2.0 first look vs v2.1 second look):**
  - 1-step Z backlash (`H1z`): lag-aware controller reaches 82.36% (v2.0) and 81.93% (v2.1) vs wrapped RL 74.11% (v2.0) and 70.54% (v2.1, +11.40 percentage points, +5.26 to +17.56), unwrapped out-of-sample RL 66.32%, and zero-lag training-free controller 52.79%.
  - Balanced 30-DAC Z backlash (`H_DAC_Z30_bal`): v2.0 tied wrapped RL (68.75% vs 66.84%, -7.05 to +10.27); second-look v2.1 reached 78.11% vs wrapped RL 67.07% (+11.04 percentage points, +4.27 to +17.34), unwrapped out-of-sample RL 48.90%, and zero-lag training-free controller 34.99%.
  - Wide 3-axis backlash (`H2p`, `w=2`): lag-aware controller lost to monotonic hill climb (`MU-HC-v3`) in both v2.0 (31.30% vs 68.35%) and v2.1 (62.92% vs 74.57%, -11.65 percentage points), though above wrapped RL (25.51%), unwrapped RL (1.60%), and zero-lag training-free (0.40%).
  - 3-axis eddy lag (`H_Eddy45`): v2.0 lost heavily to out-of-sample RL (6.25% vs 60.75%); second-look v2.1 tied out-of-sample RL (62.87% vs 60.77%, -5.75 to +9.74), while monotonic hill climb reached 68.36% (70.05% on all 40 volumes, tie) and zero-lag training-free dropped to 26.48%. On Z-only eddy lag (`H_Eddy45_Z`), v2.1 reached 75.20% (v2.0: 46.71%).
  - Focus drift (`H_Drift04`, 0.04 step/frame): both v2.0 (52.44% vs 55.77%) and v2.1 (57.49% vs 55.77%, -5.26 to +9.25) tied out-of-sample RL; zero-lag training-free dropped to 13.70%.
- **26-design-volume lag-magnitude sweep (0 evaluation volumes, 15,140 starts, frozen v2.0 wrapper):**
  - Balanced Z backlash (15 / 30 / 60 DAC): lag-aware controller 83.87 / 78.87 / 68.04% vs wrapped RL 68.02 / 60.44 / 49.55% (ahead at all three magnitudes).
  - 3-axis eddy lag (0.5x / 1x / 2x time constant): lag-aware controller 85.37 / 63.32 / 30.74% vs best baseline (training-free 83.26% at 0.5x tie; out-of-sample RL 47.69% at 1x and 6.47% at 2x).
  - Focus drift (0.02 / 0.04 / 0.08 step/frame): lag-aware controller 75.94 / 52.56 / 18.66% vs best baseline (training-free 88.41% at 0.02, loss; out-of-sample RL 56.28% at 0.04, tie; out-of-sample RL 36.16% at 0.08, loss).
- **26-design-volume noise checks (0 evaluation volumes):** Earlier 14-volume scalar-noise runs were invalidated by an object-id cache bug, archived under `larmor_hysteresis_v2/logs/archive/2026-12-16_corrupted_n015/`, and not re-scored on the 14 evaluation volumes. On the 26 design volumes with the fixed content-keyed cache (15,140 starts), the lag-aware controller retains 91.8% on zero-lag scalar noise (81.17% vs 88.42% clean), 92.7% on Z-backlash scalar noise (75.90% vs 81.89%), and 75.0% on 3-axis backlash scalar noise (58.76% vs 78.30%). On 936 starts per condition with pixel-level Poisson + Gaussian shot noise (`388x388` PNGs), it retains 93.1% at 0.50 e-/gray (91.67% to 85.36%, vs training-free 97.22% to 91.45%), 85.3% at 0.15 e-/gray (78.21% vs training-free 85.79%), and 92.9% under Z backlash + 0.50 e-/gray (86.97% to 80.77%, +66.0 percentage points over zero-lag training-free at 14.74%).

### 26-design-volume fair-lag and pixel-level Poisson follow-up (`side_325b/`)

Reproduce with `python3 -O side_325b/replay_side325b.py` (5.5 s on CPU; 0 evaluation volumes touched; live parity 312 of 312 episodes with 0 mismatches).

- **Candidate v2.2 rejected:** Candidate lag-aware controller v2.2 missed its fixed zero-lag accuracy bar (88.55% vs 91.0% threshold) and modeled wall-time bar (22.563 s vs 21.0 s threshold; training-free 20.393 s), and lost to monotonic hill climb on 1x focus drift (54.76% vs 58.57%), 3-axis eddy lag (39.72% vs 71.28%; v2.1 scored 63.32%), and wide 3-axis backlash (72.57% vs 76.80%).
- **Wrapper-tuning check:** Giving the wrapped RL baseline its own nested 5-day leave-one-day-out tuning on the 26 design volumes changed its 30-DAC Z-backlash score by +0.06 percentage points (59.33% vs 59.27%).
- **Pixel-level Poisson shot noise with out-of-sample RL (624 starts/condition = 24 starts/vol across 26 design volumes):**

| 26-volume condition (624 starts/condition, development) | Training-free controller (% exact) | Lag-aware v2.1 (% exact) | Monotonic hill climb (% exact) | SEM-FASTGym RL out-of-sample (% exact) |
|---|---:|---:|---:|---:|
| Zero-lag H0 clean (`388x388` PNGs) | **96.96%** | 91.19% | 83.65% | 75.32% |
| Zero-lag H0 + Poisson 0.50 e-/gray (read noise 2) | **91.19%** | 80.61% | 77.08% | 71.63% |
| Zero-lag H0 + Poisson 0.15 e-/gray (read noise 2) | **85.58%** | 74.36% | 66.99% | 59.94% |
| Assumed Z backlash (`+1`) + Poisson 0.50 e-/gray | 12.02% | **78.85%** | 70.19% | 57.37% |
| Assumed Z backlash (`-1`) + Poisson 0.50 e-/gray | 11.54% | **79.97%** | 68.43% | 58.49% |

Under zero-lag H0 pixel-level shot noise, the training-free controller beats out-of-sample RL by +19.55 percentage points (+10.10 to +29.97) at 0.50 e-/gray and +25.64 percentage points (+14.74 to +37.98) at 0.15 e-/gray (26-volume bootstrap). Under assumed Z backlash + 0.50 e-/gray shot noise, lag-aware v2.1 beats out-of-sample RL by +21.47 percentage points (+11.70 to +31.73), while the zero-lag training-free controller falls to 12.02%. (Two additional columns in the raw log, rejected v2.2 and domain-randomized RL, reach 91.19 / 81.41 / 74.52 / 78.04 / 78.21% and 71.63 / 73.08 / 62.02 / 65.71 / 64.26% across the five rows above.)

On the 26-volume nested 5-day fair-lag benchmark (15,140 starts, 50 frames), zero-lag H0 ranks: training-free 97.21% > lag-aware v2.2 88.55% > lag-aware v2.1 88.42% > tuned monotonic hill climb 82.02% > out-of-sample RL 74.50% > one-way sweep 73.14% > domain-randomized RL 71.02%. On balanced 30-DAC Z backlash: lag-aware v2.2 78.88% / v2.1 78.87% > tuned monotonic hill climb 74.44% > tuned wrapped RL 59.33% > one-way sweep 56.27% > domain-randomized RL 51.50% > out-of-sample RL 43.75% > zero-lag training-free 29.92%.

## 7. Things tried and not adopted

- **Lag-aware controllers (`larmor_hysteresis_v2/` and `side_325b/`):** Kept as separate stress studies, not adopted for the zero-lag headline, because they trail the zero-lag training-free controller by 5.62 percentage points on zero-lag H0 and increase modeled wall time.
- **Alternative controller variant (`pcp_loop/`, never merged):** Evaluated once on the 14 evaluation volumes (10,206 starts) and lost to the training-free controller at all three budgets: 77.94 / 54.75 / 21.60% vs 94.55 / 92.56 / 79.39% paired control (-16.61 [-31.36, -4.32] / -37.81 [-55.90, -21.29] / -57.79 [-67.29, -47.79] percentage points; paired control differs by +1 episode on `vol_21` at caps 50 and 25 from the committed log `94.54 / 92.55 / 79.39%` due to the upstream out-of-bounds beam fit, with 0 differences on recorded frames).
- **Frozen vision-language feature ablation (`qwen35_jev/README.md`):** Tested frozen `Qwen3.5-0.8B` image embeddings as features for the typed decision head; did not replace the lightweight CNN jump network.
- **Phase-diversity PSF retrieval (`spikes/3.25-sem-fastgym/RESULTS.md` §5a):** Tried early in development; not used in the final controller.
