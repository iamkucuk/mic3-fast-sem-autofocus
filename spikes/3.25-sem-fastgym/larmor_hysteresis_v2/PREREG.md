# Pre-Registration: Track 3.25 Hardware-Faithful Larmor & Hysteresis Redesign (`larmor_hysteresis_v2`)

**Status:** Frozen BEFORE running Train-26 5-day LODO hyperparameter tuning and BEFORE any evaluation on Blind-14 (`vol_18..vol_31`).  
**Scope:** Strictly isolated inside `spikes/3.25-sem-fastgym/larmor_hysteresis_v2/` (zero modifications to pre-existing files at `a5fae61`).

---

## 1. Scientific Objective & Ranked Components

This pre-registration locks the hardware simulator (`LensSimV2`), wall-time metrics (`LensMetricsV2`), three controller architectures (Ranks 1–3), Train-26-only hyperparameter selection protocol, leak-free RL baseline protocol, and the 9-gate Kill-Test Matrix (`KT-1..KT-9`).

1. **Rank 4 — `lens_sim_v2.py` + `lens_metrics_v2.py`:**
   - Exact episode semantics matching upstream `SEM-FASTGym` (`start` frame = step 1; every move or dwell costs 1 step; move at `steps >= max_steps` truncates without moving; `stop()` succeeds iff *actual* physical position equals `(0, 0, 0)`).
   - Hardware regimes:
     - `H0`: zero lag.
     - `H1z` (`sigma=+1`) and `H1z_m` (`sigma=-1`): Z-only static backlash `w=(1, 0, 0)`.
     - `H1p` (`sigma=+1`) and `H1m` (`sigma=-1`): 3-axis static backlash `w=(1, 1, 1)`.
     - `H2p` (`sigma=+1`) and `H2m` (`sigma=-1`): 3-axis heavy static backlash `w=(2, 2, 2)`.
     - `H_DAC_Z30` (`sigma=+1`), `H_DAC_Z30_m` (`sigma=-1`), and `H_DAC_Z30_bal` (deterministic per-episode balanced `sigma in {-1, +1}` from `episode_seed`): physical 30 DAC ferromagnetic objective hysteresis (`w_z = round_half_away(30 / step_dz_dac)`, `w_x = w_y = 0`).
     - `H_Eddy45`: conservative 3-axis worst-case exponential eddy-current lag `a_t = a_{t-1} + 0.55 * (c_t - a_{t-1})` decaying on every step including zero-move dwell `step(0, 0, 0)`.
     - `H_Eddy45_Z`: iron-core Z-only eddy-current lag (`alpha=0.55` on Z, air-core X/Y instantaneous), matching the coil inductance ratio.
     - `H_Drift04`: thermal/charging focus drift of `0.04` lattice steps/frame along Z.
     - `H_Preisach_bal`: deterministic minor-loop hysteresis on Z with balanced per-episode polarity `sigma in {-1, +1}`.
   - Anti-cheat per-frame shot noise (`shot_noise_sigma = 0.015`): fresh deterministic seeded Gaussian perturbations on every frame acquisition applied symmetrically across ALL perception paths:
     - `controller.compute_physics_metrics`: independent Gaussian noise on `score`, `coarse_score`, `lmax_score`, `scale_scores`, `ellipticity`, `major_angle_rad`.
     - `afas_rl_v2.RLPolicy.features`: independent multiplicative log-normal perturbations on channel 0 and channel 1 so `plain_ratio` does not cancel.
     - `vendor_pcp_c3_065f6f2.describe` / cached PCP descriptor: deterministic per-bin multiplicative log-normal noise seeded by `NoisyToken.pol_rel_seed` (never bypassed or cached across noisy acquisitions).
   - Actual Hitachi SU7000 DAC settling wall time (exact upstream `scripts/afas_rl_v2.py:87-89, 396-404`):
     - `t_settle_axis(d_dac, mag) = clip(0.15 + 0.005 * |d_dac| * max(1.0, mag / 25000.0), 0.15, 2.0)` seconds,
     - `t_acq = 0.50 s` per frame acquisition,
     - Reported for **Parallel** (`max(t_z, t_x, t_y)`), **Serial** (`t_z + t_x + t_y`), and **Inductance-weighted Parallel** (`max(t_z, t_x/10, t_y/10)`, iron-core Z vs air-core X/Y ratio `tau_Z / tau_XY = 10`), alongside legacy linear settling hit rates (`moderate`, `heavy` at `B=50`).

2. **Rank 1 — `BA-Larmor-MU-HC` (`BALarmorMUHCController`):**
   - Stage 1: Zero-reversal 3-axis forward staircase `(0,0,0) -> (s,0,0) -> (s,s,0) -> (s,s,s)` with unknown-polarity deadband-stall guard (`sigma=-1, w>=s`), online 8-parameter rotated Gaussian blur Levenberg-Marquardt fit recovering Larmor rotation `phi = pi + delta_phi`, and Fisher-conditioned trust-region jump (zero `max_reach=5`, zero `6 - ceil(-L)`).
   - Stage 2: Noise-robust backlash-compensated monotonic polish (`rho_rec` deadband estimation + mid-climb/zero-move eddy disambiguation + sigma-invariant 1-step peak return + recency-aware Z drift check + bounded local-trap escape).

3. **Rank 2 — `MU-HC-v3` (`MUHCv3Controller`):**
   - Pure unidirectional preload coordinate controller (Stage 2 only; zero spectral model, zero neural weights).

4. **Rank 3 — `BacklashActuatorV2`:**
   - Drop-in virtual linearized actuator wrapper enforcing the Single-Axis Observability Law, online `rho_rec` deadband discovery + eddy check, and transparent reversal preloading, tested on `pcp_polish`, leak-free `rl_rtb` (Train-26-only / LODO), and `system1`.

---

## 2. Strict Leakage-Free Split & Tuning Protocol

- **Train-26 (Tuning & RL Training ONLY):** 26 volumes across 5 acquisition days:
  - `2026-03-29` (`vol_01..07`, 7 vols), `2026-04-03` (`vol_08..13`, 6 vols), `2026-08-24` (`vol_14..15`, 2 vols), `2026-08-27` (`vol_16..17`, 2 vols), `2026-10-31` (`vol_32..40`, 9 vols); `15,140` starts total.
- **Blind-14 (Single Locked Test Evaluation ONLY):** 14 volumes across 2 acquisition days:
  - `2026-10-08` (`vol_18..24`, 7 vols), `2026-10-29` (`vol_25..31`, 7 vols); `10,206` starts total.
  - All day-cluster bootstrap CIs on Blind-14 explicitly state `N_days = 2` and are paired with 7-day LODO CV across all 40 volumes (`25,346` starts).
- **Zero In-Sample `all40` RL Checkpoint:**
  - `plain47_64_64_32_all40` is NEVER loaded.
  - Instead, we train fresh `plain47_64_64_32` PPO checkpoints using the exact upstream recipe (`3.5M` steps, seed 0) strictly on:
    - `plain47_64_64_32_train26` (trained on Train-26 ONLY; evaluated out-of-sample on Blind-14), and
    - 5 Train-26 LODO fold checkpoints (each holding out 1 Train-26 day and excluding all 14 Blind-14 volumes; evaluated out-of-sample on its held-out Train-26 day).
- **Train-26 5-Day LODO Hyperparameter Grid (`<= 3` dimensionless parameters):**
  - `rho_thresh in {0.55, 0.65, 0.72}` (Relative Recovery Ratio threshold)
  - `drop_min in {0.030, 0.045}` (minimum sharpness turn drop in log-curvature units)
  - `trust_tau in {3.0, 5.0}` (Fisher posterior SE trust-region scale in lattice steps)
  - Total: `3 x 2 x 2 = 12` candidates evaluated strictly on Train-26 (`vol_01..17, 32..40`).
  - **Pre-registered selection rule:** For each of the 5 Train-26 LODO folds (leaving out 1 day), score each candidate on the 4 remaining training days by the macro-day composite objective:
    `J = 0.25 * H0_c50 + 0.15 * H0_c25 + 0.15 * H1z_c50 + 0.15 * H_DAC_Z30_bal_c50 + 0.10 * 0.5*(H1p_c50 + H1m_c50) + 0.10 * H_Eddy45_c50 + 0.05 * H_Drift04_c50 + 0.05 * H0_noise015_c50 - 2.0 * max(0, H0_LA_pct - 1.0)`
    (exact percentages in `[0, 100]`). Report the 5-day LODO held-out performance AND freeze the single global Train-26 winner `(rho_thresh*, drop_min*, trust_tau*)` in `logs/train26_lodo_tuning.json` BEFORE running a single evaluation on Blind-14.

---

## 3. Pre-Registered 9-Gate Kill-Test Matrix (`KT-1..KT-9`)

All 9 gates are evaluated honestly on the single locked run; failing any gate is reported verbatim without post-hoc Blind-14 tuning.

| Gate | Category | Protocol | Pass Criterion | Kill Condition |
|---|---|---|---|---|
| **KT-1** | Zero-Lag Non-Regression (`H0`) | Blind-14 (`10,206` starts), cap 50 & cap 25 | B14 c50 >= 93.0%, c25 >= 88.0%, LA <= 1.0% | c50 < 90.0% OR LA > 2.0% |
| **KT-2** | Real Hardware Wall-Time Efficiency | SU7000 Parallel & Serial DAC settling (`SETTLE_ALPHA=0.005`, `t_acq=0.5s`) + linear `moderate`/`heavy` B=50 | Parallel wall time <= 15.0 s AND `mean_rev` <= 15.0 | Parallel wall time > 18.0 s OR `mean_rev` > 19.0 |
| **KT-3** | Physical Z-Only Hysteresis (`H1z`, `H_DAC_Z30`) | Blind-14 cap 50 & cap 25 (plus polarity-balanced `H_DAC_Z30_bal` & `H1z_m`) | B14 c50 `H1z` >= 80.0% AND `H_DAC_Z30` >= 75.0% | `H1z` < 70.0% OR `H_DAC_Z30` < 65.0% |
| **KT-4** | 3-Axis Backlash & `sigma`-Invariance (`H1p`, `H1m`, `H2p`) | Blind-14 cap 50 (plus `H2m` polarity audit) | `H1p` >= 70.0%, `H1m` >= 70.0%, `|H1p - H1m|` <= 3.0 pts, `H2p` >= 50.0% | `min(H1p, H1m)` < 55.0% OR `|H1p - H1m|` > 6.0 pts OR `H2p` < 35.0% |
| **KT-5** | Anti-Cheat Shot-Noise Robustness | Symmetric per-frame noise `sigma_S = 0.015` across Physics, RL, and PCP on `H0`, `H1z`, `H1p` | Retains >= 80% of clean exact% on `H0` and >= 75% on `H1z`/`H1p` | Drop > 25 relative % |
| **KT-6** | Eddy-Current & Drift Safety (`H_Eddy45`, `H_Drift04`) | Blind-14 cap 50 under `H_Eddy45` (plus `H_Eddy45_Z`) and `H_Drift04` | `H_Eddy45` >= 55.0% AND `H_Drift04` >= 45.0% | `H_Eddy45` < 35.0% OR `H_Drift04` < 30.0% |
| **KT-7** | Larmor Rotation OOD Stress | Synthetic `+/-45` and `+/-60` deg rotation on Train-26 + live Blind-14 (`vol_18..31`, highlighting `vol_25..31`) | Online `phi` MAE <= 10 deg on well-conditioned starts; 1-jump L1 beats fixed-180 on >= 12/14 B14 vols | Fixed-180 beats redesigned jump on > 3/14 B14 vols |
| **KT-8** | Zero Benchmark-Geometry Hardcoding & Grid Invariance | Static AST/grep audit + variable-grid invariance (`override_half in {3, 4, 5, 7}` on identical real interior starts `[-3,+3]^3`) | Zero refs to `info["in_bounds"]`, `max_reach=5`, `6 - ceil(-L)`, `total_budget >= 38`; exact% spread <= 2.0 pts across `half in {3,4,5,7}` | Any geometry/budget hardcoding OR spread > 2.0 pts |
| **KT-9** | Zero Blind-14 Leakage & Day-Cluster Validation | Git commit order proof + 5-day LODO CV on Train-26 + single locked Blind-14 run + 7-day LODO CV + day-cluster bootstrap CIs (`N_days=2` on B14) | Train-26 LODO mean within 5.0 pts of Blind-14; zero Blind-14 tuning; zero `all40` RL weights | Any post-Blind-14 tuning OR use of `all40` RL weights |
