# Pre-Registration v2.1 — Gate 2 Blocker-Fix Wave (Track 3.25 `larmor_hysteresis_v2`)

**Committed strictly BEFORE running the locked v2.1 Blind-14 + Full-40 evaluation on the remote Linux GPU server.**

## 1. Frozen Hyperparameters (Unchanged from `dd79b75`, Train-26 5-Day LODO Only)
- Candidate: `r55_d30_t50` (`rho_thresh = 0.55`, `drop_min = 0.03`, `trust_tau = 5.0`).
- Zero hyperparameters were tuned on Blind-14 (`vol_18..vol_31`). All v2.1 mechanism fixes below were diagnosed and verified strictly on a 7-volume Train-26 sample spanning all 5 Train-26 acquisition days (`vol_01, vol_04, vol_08, vol_12, vol_16, vol_33, vol_37`; 0 Blind-14 volumes).

## 2. Pre-Registered Structural & Physics Fixes (v2.0 `53e6d56` -> v2.1)
1. **Eddy-vs-Backlash Disambiguation (`larmor_controllers.py` — BLOCKER-1):**
   - In `_MonotonicBacklashPolisher._recover_peak`: issue a zero-move eddy-disambiguation dwell `step(0, 0, 0)` **before** committing any static deadband preload (`extra >= 1`) whenever `rho < rho_thresh` on the first reversal; if sharpness rises during the zero-move dwell, lock `eddy_mode[axis] = True` immediately.
   - Add post-recovery dwell verification when `w_hat` is first estimated (preventing exponential eddy transients from locking false `w_hat > 0`), revocation of false `w_hat > 0` if a preloaded return overshoots and continues shifting during a dwell, and a 3-sigma-safe (`> 0.065`) post-Stage-1 zero-move dwell when generous budget remains (`steps_remaining >= 22`) plus final eddy settle dwell before `stop()`.
   - Allow `sweep_axis` entry zero-motion dwell on confirmed eddy/zero-lag axes so residual eddy positions (e.g. `act_f` crossing `+0.25 -> -0.44`) settle onto the probed neighbor.
2. **Stage-1 Wide-Deadband & Zero-Lag Upgrades (`larmor_controllers.py` — BLOCKER-1):**
   - Extend the Stage-1 `s = 2` deadband-stall guard across all 3 axes (`ax_i in {0, 1, 2}`), aborting cleanly to Stage 2 (`MU-HC-v3` polisher) on wide-deadband stall.
   - Leave engagement direction unknown (`last_dir[a] = 0`) after reversing Stage-1 jumps (`du_j[a] < 0`) and allow entry deadband clearing in `sweep_axis` whenever `not w_confirmed[axis]`, preventing partial-deadband lockups under `w = 2` (`H2p`).
   - Confirm `w_hat[axis] = 0` whenever `rho >= 0.80` on step-1 recovery (even for `climb_steps >= 2`), and add an optional zero-reversal 5-frame Larmor refit jump only when Jump 1 was forward (`du_j >= 0`), improved sharpness (`> +0.05`), and the 5-frame fit has tight Fisher uncertainty (`max(pos_se) <= 2.2`).
3. **`BacklashActuatorV2` Zero-Lag Preservation (`larmor_controllers.py` — HIGH-ROI-1):**
   - Never split or alter multi-axis moves until static deadband `w_hat[k] > 0` is confirmed (`0` extra steps and `0` desync on zero-lag multi-axis jumps).
   - Gate single-axis deadband probing strictly behind a frozen-frame test (`|score - s_turn| <= 0.020` and `rho < rho_thresh`) plus a zero-move eddy hold before adding static preload.
4. **Physical DAC Rail vs Image-Field OOB Separation (`lens_sim_v2.py` — BLOCKER-6):**
   - Separate Hitachi SU7000 physical DAC rail limits (`focus in [0, 65535]`, `stigmator in [-32768, 32767]`) on commanded `tgt` from recorded image-field OOB on physical lens state `act` (`not _inside_open(act)`), eliminating the synthetic `34.1%` `left_area` crash on `H2m` while remaining bit-identical to upstream `SEMSimulator` on `H0`.
5. **KQ11 Fail-Loud Input Validation (`controller.py`, `pcp_fusion/vendor_pcp_c3_065f6f2.py` — BLOCKER-7):**
   - Validate 2-D shape (`>= 16x16` for `compute_physics_metrics`, `>= 384x384` for `pcp.describe`) and `np.all(np.isfinite(...))`, raising `ValueError` loudly on NaN/Inf or undersized inputs.

## 3. Pre-Registered New Verification Suites (v2.1)
1. **Live `SEMSimulator` PNG Parity (`validate_larmor_v2.py` — BLOCKER-6):** `340` live episodes (`170` `BALarmorMUHCController` + `170` `MUHCv3Controller`) on unmodified upstream `SEMSimulator` `388x388` PNGs across all 14 Blind-14 volumes + 3 Train-26 volumes asserting `0` mismatches vs `LensSimV2(H0)`, plus a committed `demo_larmor_v2.npz` live CPU demo verified by `replay_larmor_v2.py --live`.
2. **Real Pixel-Level Poisson + Gaussian Shot-Noise Stress Test (`validate_larmor_v2.py` — BLOCKER-2):** Corrupt raw `388x388` `uint8` micrographs via `clip(round(Poisson(gain * I) / gain + Normal(0, 2.0)), 0, 255)` at `gain in {0.50, 0.15}` e-/gray on 7 Blind-14 volumes spanning both days (`252` starts per condition), running real `compute_physics_metrics` and `pcp.describe` on every noisy frame (`logs/real_poisson_shot_noise.csv.gz`), clearly separated from scalar-level `NoisyToken`.
3. **Strictly Train-26-Only `system1_t26` (`train_system1_train26.py` — BLOCKER-5):** Train `JumpNet` (`cnn_pm2`), `Idea-C` (`FrameEncoder + PairHead`), and router strictly on Train-26 (`0` Blind-14 volumes) and evaluate `system1_t26` and `ba2_system1_t26` on all `10,206` Blind-14 starts (`logs/system1_train26_blind14.csv.gz`).
4. **Raw Per-Call CPU Latency Trace & Stage-2 Sensitivity (`validate_larmor_v2.py` — BLOCKER-4/5):** Record `200` unmemoized 1-thread CPU timings (`logs/per_call_latency.csv.gz`) and `±25%` perturbations of inherited Stage-2 constants across Train-26 and Blind-14 (`logs/stage2_sensitivity.csv.gz`).
5. **Auto-Generated Tables & Honest Reporting (`replay_larmor_v2.py` — BLOCKER-4):** Generate all numeric tables in `RESULTS.md` directly from committed raw `csv.gz` logs to prevent rounding or split-label mismatches.
