# Pre-Registration — Side Study `3.25-B`: Fair Lag-Aware SEM Lens Control (Design-Data Only)

**Status:** Frozen and committed strictly **BEFORE** any training, hyperparameter tuning, or evaluation run on branch `side-325-b-fair-lag`.
**Scope & Anti-Peeking Rule:** This is an isolated side study evaluating Track 3.25's disclosed magnetic-lens lag/hysteresis controller under equal-footing lag-aware competition, fixed simulator/cache bugs, and parametric lag/eddy-settle sensitivity. **Zero Blind-14 volumes (`vol_18..vol_31`) are loaded, trained on, tuned on, or scored (`blind_looks = none`).** Every design blueprint item originally referencing Full-40 (7-day LODO) or Blind-14 pixel-level Poisson is adjusted strictly to **Train-26 design data only (`26` volumes, `5` acquisition days, `15,140` exhaustive starts)** using **nested 5-day Leave-One-Day-Out (LODO) CV** and **all-26 Train-26 pixel-level Poisson**.

---

## 1. Research Question

Under **fair lag-aware competition** — where every compared controller receives the same bug-fixed lag simulator (`_pair_memo` recycled-`id()` bug fixed, `H1z` polarity sign fixed, stigmator DAC rails aligned to upstream `±2000` DAC, fail-loud blank/NaN frame validation), equal nested 5-day Train-26 LODO tuning effort, and fair lag-adapted baselines (standard SEM vendor one-way lens-normalization sweep, lag-domain-randomized organizer PPO `RL-DR`, per-baseline Train-26-tuned `BacklashActuatorV2` wrappers, and classical structure-tensor Nelder-Mead) — plus a parametric lag magnitude and coupled-vs-decoupled eddy-settle sweep:

1. Does retuned **`BA-Larmor v2.2`** (`drop_min in {0.015, 0.022, 0.030}`, gated post-Stage-1 dwell, strictly nested 5-day LODO selection) recover zero-lag accuracy (`H0 >= 93.0%`) and SU7000 modeled parallel wall time (`par_s <= 19.5 s`, faster than `pcp_polish` `20.39 s` on Train-26)?
2. Does `BA-Larmor v2.2` still beat all fair lag-aware baselines (`rl_dr_rtb_oos`, `vendor_oneway_sweep`, `ba2_rl_rtb_tuned`, `mu_hc_v3_tuned`) by `>= +5.0 pts` on `H_DAC_Z30_bal` and `H1z` while matching/beating `mu_hc_v3_tuned` on `H1p` and `H_Eddy45`?
3. How does controller ranking behave across assumed lag magnitudes (`h_dac in {10, 30, 60}` DAC, decoupled eddy `alpha in {0.25, 0.55, 0.80}`, **coupled physical eddy-settle** `tau_eddy in {0.5, 1.0, 2.0}` s, drift `rate_z in {0.02, 0.04, 0.08}` steps/frame) and under **all-26 Train-26 real pixel-level Poisson + Gaussian readout shot noise** with corrected `H1z` (`sigma=+1`) polarity?

A tie or a loss (demoting `BA-Larmor` in favor of `MU-HC-v3`, `vendor_oneway_sweep`, or `RL-DR`) is an explicitly pre-registered valid outcome.

---

## 2. Frozen Split File and Hashes (Design Data Only — Zero Blind-14)

- **Frozen split file:** `spikes/3.25-sem-fastgym/side_325b/train26_split.json`
  - **SHA-256:** `0535c52d2a1c4137d200425e708ce64d33aa8c87766d4e1709575e555c8a0943`
- **Source manifest:** `spikes/3.25-sem-fastgym/logs/volumes_meta.csv`
  - **SHA-256:** `f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0`
- **Design volumes (`26` volumes, `5` acquisition days, `15,140` exhaustive lattice starts):**
  - Fold 0 (`2026-03-29`): `vol_01..vol_07` (`7` vols, `2,401` val starts / `12,739` train starts)
  - Fold 1 (`2026-04-03`): `vol_08..vol_13` (`6` vols, `2,058` val starts / `13,082` train starts)
  - Fold 2 (`2026-08-24`): `vol_14, vol_15` (`2` vols, `2,662` val starts / `12,478` train starts)
  - Fold 3 (`2026-08-27`): `vol_16, vol_17` (`2` vols, `1,458` val starts / `13,682` train starts)
  - Fold 4 (`2026-10-31`): `vol_32..vol_40` (`9` vols, `6,561` val starts / `8,579` train starts)
- **Strictly excluded volumes:** `vol_18..vol_31` (Blind-14; every script enforces a hard `RuntimeError` if any Blind-14 ID is passed or loaded).
- **Nested 5-day LODO protocol:** For every outer fold `d in {2026-03-29, 2026-04-03, 2026-08-24, 2026-08-27, 2026-10-31}`, ALL trained weights (`RL-DR` PPO) and ALL tuned controller hyperparameters are fitted/selected strictly on the **other 4 Train-26 days** (`inner_days = design_days \ {d}`) using stride-2 tuning starts (`7,583` starts across Train-26) and the identical pre-registered macro-day composite objective `J` below, then evaluated strictly out-of-day on all exhaustive lattice starts of held-out day `d`.
- **All-26 Train-26 real pixel-level Poisson subset:** Deterministic stride selecting `24` starts per volume across **all 26 Train-26 volumes** (`624` starts/condition; zero omitted hard design volumes, zero Blind-14).

### Shared Tuning Objective (Equal Footing for All Tuned Methods)
On each inner 4-day set `inner_days`, select the candidate maximizing macro-day `J` (tie-breaker: lower `H0_c50` `mean_par_s`), identical to `larmor_hysteresis_v2/tune_train26_lodo.py`:
```text
J(d) = 0.25 * H0_c50 + 0.15 * H0_c25 + 0.15 * H1z_c50 + 0.15 * H_DAC_Z30_bal_c50
     + 0.10 * 0.5 * (H1p_c50 + H1m_c50) + 0.10 * H_Eddy45_c50
     + 0.05 * H_Drift04_c50 + 0.05 * H0_noise015_c50
     - 2.0 * max(0.0, H0_LA_pct - 1.0)
```

---

## 3. Bug Fixes & Simulator Contract

1. **`_pair_memo` stale-`id()` fix (resolving Claude BLOCKER F2):** Clean table-cached `pcp.Frame` objects carry an immutable integer `_cache_idx`; `_pair_memo` memoizes strictly on `(fa._cache_idx, fb._cache_idx)` and bypasses memoization whenever either frame is noisy (`_cache_idx is None`). `_fit_memo` in `BALarmorMUHCController` likewise keys strictly by `_cache_idx` tuple (never `id(f.s)`). Verified by recycled-`id()` unit test (`0/400` stale hits).
2. **`H1z` polarity sign fix in real-image adapter (resolving Gemini BLOCKER #4):** `RealImageSimAdapterFair` implements `_clip_backlash` bit-identically to `LensSimV2` (`sigma=+1`: `[cmd, cmd+w]`; `sigma=-1`: `[cmd-w, cmd]`), verified via live PNG parity (`0` mismatches vs `FairLensSim` on `H0`, `H1z`, `H1z_m`).
3. **Aligned upstream stigmator DAC rails (resolving Claude F9 / Gemini Hunk 2):** `_inside_dac_rail` enforces upstream `scripts/afas_rl_v2.py:83` limits: `0.0 <= z_dac <= 65535.0`, `-2000.0 <= x_dac <= 2000.0`, `-2000.0 <= y_dac <= 2000.0`.
4. **Fail-loud input validation (resolving Gemini #8 / WORKER_CONTRACT Rule 1):** All frame perception wrappers raise `ValueError` on NaN/Inf, undersized (`< 16x16` / `< 384x384`), or zero-variance blank micrographs (`arr.std() == 0`).
5. **Coupled vs decoupled eddy-settle model (resolving Claude F7):** Alongside decoupled fixed-per-frame eddy `alpha in {0.25, 0.55, 0.80}`, `FairLensSim` adds a **coupled physical eddy-settle** regime where each step's effective decay is `alpha_eff = 1 - exp(-t_step / tau_eddy)` with `t_step = t_acq + t_settle_parallel(du, vol)` (`t_settle_parallel = 0` on zero-move dwell `(0,0,0)`), swept across assumed `tau_eddy in {0.5, 1.0, 2.0}` s.

---

## 4. Equal-Footing Baselines & Candidate Per-Method Config Table

All methods run on the exact same `FairLensSim`, `±2000` DAC stigmator rails, `open_world_margin = 2`, `max_steps in {50, 25}`, and harness `stop()` accounting.

| Method ID | Category | Inputs / Features | Training / Weights | Nested 5-Day LODO Tuning Grid (Equal Effort) | Wrapper / Polish |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rl_rtb_oos`** | **Organizer SEM-FASTGym baseline** (zero-lag PPO + RTB) | 2-D `steer_lmin_s2, polar_total` -> 47-D `ObservationBuilder` | Upstream `plain47_64_64_32` (`models/lodo_<day>`, 5-day LODO, 0 Blind-14) | Frozen (zero-lag reference; 0 grid params) | Return-to-best (1-step reserve) |
| **`rl_phys_polish_oos`** | **Organizer SEM-FASTGym PPO + Stage-2 polish** | 47-D RL + `compute_physics_metrics` | Same `models/lodo_<day>` (0 Blind-14) | Frozen (`max_excursion=6`, `min_polish_rem=1`) | `PhysicsAFASController` polish |
| **`rl_dr_rtb_oos`** | **Lag-Domain-Randomized Organizer PPO** (`RL-DR` + RTB) | Exact same 47-D `ObservationBuilder` | Trained strictly 5-day LODO on Train-26 (`rl_dr_lodo_<day>`, 4 train days/fold, 0 Blind-14) with randomized lag (`H0` 25%, Z-backlash `w in {1,2}` 25%, 3-axis backlash `w in {1,2}` 20%, eddy `alpha in {0.40,0.55,0.75}` 15%, Z-drift `rate_z in {0.02,0.04}` 15%), `[64,64,32]` tanh MLP, 1.5M steps/fold, upstream `OracleRewardConfig` | Frozen policy per fold (trained on lag distribution) | Return-to-best (1-step reserve) |
| **`rl_dr_phys_polish_oos`** | **Lag-DR Organizer PPO + Stage-2 polish** | 47-D RL + `compute_physics_metrics` | Same `rl_dr_lodo_<day>` | Frozen (`max_excursion=6`) | `PhysicsAFASController` polish |
| **`vendor_oneway_sweep`** | **Standard SEM Vendor Practice** (lens-normalization + unidirectional coordinate sweep) | `compute_physics_metrics` (0 neural weights, 0 spectral model) | None (0 weights) | 12-cand grid: `sweep_half in {2, 3, 4}` × `preload_clear in {1, 2}` × `n_passes in {1, 2}` | Unidirectional reset-below + `+1` forward sweep (0 in-sweep reversals) |
| **`nelder_mead_st`** | **Classical Derivative-Free Baseline** (Rudnaya 2011 / upstream `baselines/methods.py`) | `compute_physics_metrics` (0 neural weights) | None (0 weights) | 6-cand grid: `init_step in {1, 2, 3}` × `xatol in {0.5, 1.0}` | Simplex + RTB on budget exhaustion |
| **`pcp_polish`** | Zero-lag physics anchor (`PCP-C3 -> PhysicsAFAS`) | `pcp.describe` + `compute_physics_metrics` | None (0 weights) | Frozen (`FROZEN_POLISH_CONFIG`) | `PhysicsAFASController` polish |
| **`ba2_pcp_polish_tuned`** | Per-baseline lag-tuned `BacklashActuatorV2` on `pcp_polish` | `pcp.describe` + `compute_physics_metrics` | None (0 weights) | 12-cand grid: `rho_thresh in {0.45, 0.55, 0.65, 0.72}` × `drop_min in {0.015, 0.022, 0.030}` | Own tuned `BacklashActuatorV2` |
| **`ba2_rl_rtb_tuned`** | Per-baseline lag-tuned `BacklashActuatorV2` on `rl_rtb_oos` | 47-D RL + `compute_physics_metrics` | `models/lodo_<day>` (0 Blind-14) | 12-cand grid: `rho_thresh in {0.45, 0.55, 0.65, 0.72}` × `drop_min in {0.015, 0.022, 0.030}` | Own tuned `BacklashActuatorV2` |
| **`ba2_rl_dr_rtb_tuned`** | Per-baseline lag-tuned `BacklashActuatorV2` on `rl_dr_rtb_oos` | 47-D RL + `compute_physics_metrics` | `rl_dr_lodo_<day>` (0 Blind-14) | 12-cand grid: `rho_thresh in {0.45, 0.55, 0.65, 0.72}` × `drop_min in {0.015, 0.022, 0.030}` | Own tuned `BacklashActuatorV2` |
| **`mu_hc_v3_v21`** | Pure unidirectional preload controller (v2.1 frozen anchor) | `compute_physics_metrics` (0 spectral model) | None (0 weights) | Frozen (`rho=0.55, drop=0.030`) | Built-in monotonic backlash polish |
| **`mu_hc_v3_tuned`** | Pure unidirectional preload controller (nested LODO tuned) | `compute_physics_metrics` (0 spectral model) | None (0 weights) | 12-cand grid: `rho_thresh in {0.45, 0.55, 0.65, 0.72}` × `drop_min in {0.015, 0.022, 0.030}` | Built-in monotonic backlash polish |
| **`ba_larmor_v21`** | `BA-Larmor-MU-HC` v2.1 frozen anchor | `pcp.describe` + `compute_physics_metrics` | None (0 weights) | Frozen (`rho=0.55, drop=0.030, tau=5.0, dwell=always`) | Built-in Stage-1 Larmor + Stage-2 polish |
| **`ba_larmor_v22`** | **Candidate `BA-Larmor-MU-HC v2.2`** (nested LODO retuned + gated dwell) | `pcp.describe` + `compute_physics_metrics` | None (0 weights) | 12-cand grid: `rho_thresh in {0.55, 0.65}` × `drop_min in {0.015, 0.022, 0.030}` × `dwell_mode in {"off", "gated"}` (`trust_tau=5.0` fixed) | Built-in Stage-1 Larmor + gated dwell + Stage-2 polish |

---

## 5. Scorer and Statistical Protocol

- **Primary episode scorer:** Upstream SEM-FASTGym exact-optimum indicator (`success = 1` iff `actual == (0, 0, 0)` on `stop()`; start frame = step 1; every `step`/`move_to` costs 1 step; move at `steps >= max_steps` truncates without moving; harness calls `stop()` if controller returns undone).
- **Primary aggregate metrics:** Pooled exact-optimum rate `%` across all `N = 15,140` exhaustive Train-26 nested-LODO starts (`26` volumes), `left_area %`, mean steps, mean coil reversals, and modeled Hitachi SU7000 parallel wall time `par_s` (`s`).
- **Uncertainty intervals:**
  - **26-volume paired bootstrap 95% CI** (`10,000` resamples of volumes with replacement, `random.Random(0)`) on pooled difference `A - B` in percentage points, plus volume win count `wins / 26`.
  - **5-day acquisition-session breakdown** (`5` days) reported alongside every primary comparison.

---

## 6. Pre-Registered Numeric Pass Bar and Kill Bar

*(Calibrated strictly to Train-26 design data `N = 15,140`; committed v2.1 Train-26 anchors: `pcp_polish` `H0 = 97.21%`, `par_s = 20.39 s`; `ba_larmor_v21` `H0 = 88.42%`, `par_s = 23.03 s`; `rl_rtb_oos` `H0 = 74.50%`, `par_s = 22.66 s`.)*

### Pass Bar (ALL 3 required for `PASS`)
1. **Zero-lag recovery & wall time (Train-26 nested 5-day LODO, `H0` cap 50):**
   - `ba_larmor_v22` achieves **`H0 >= 93.0%`** AND modeled SU7000 parallel wall time **`par_s <= 19.5 s`** (faster than `pcp_polish`'s `20.39 s` on Train-26, matching the blueprint's faster-than-`pcp_polish` criterion adjusted from Blind-14 `17.5 s` vs `18.77 s` to Train-26 `19.5 s` vs `20.39 s`).
2. **Lag dominance over fair lag baselines (Train-26 nested 5-day LODO, cap 50):**
   - `ba_larmor_v22` beats **all three** fair lag baselines (`rl_dr_rtb_oos`, `vendor_oneway_sweep`, and `ba2_rl_rtb_tuned`) by **`>= +5.0 pts`** on **both** `H_DAC_Z30_bal` and `H1z` (with 26-volume paired bootstrap 95% CI strictly **`> 0`**).
   - `ba_larmor_v22` matches or beats `mu_hc_v3_tuned` on `H1p` (`diff >= 0.0 pts`) and `H_Eddy45` (`diff >= 0.0 pts`) and stays within `2.0 pts` on `H2p` (`diff >= -2.0 pts`).
3. **Fixed-bug pixel-level noise & parametric magnitude robustness (all 26 Train-26 volumes, `624` starts/condition):**
   - With `_pair_memo` fixed and `H1z` (`sigma=+1`) polarity fixed, `ba_larmor_v22` on real pixel-level Poisson (`0.50 e-/gray`, `sigma_read=2.0`) + `H1z` retains **`>= 90.0%`** of its clean `H1z` accuracy AND beats unwrapped `rl_rtb_oos` and `pcp_polish` by **`>= +15.0 pts`**.
   - Parametric lag sweep (`h_dac in {10, 30, 60}`, decoupled `alpha in {0.25, 0.55, 0.80}`, coupled eddy-settle `tau_eddy in {0.5, 1.0, 2.0}` s, `rate_z in {0.02, 0.04, 0.08}`, and `t_acq in {0.25, 0.50, 1.00}` s) reports exact ranking flip thresholds honestly.

### Kill Bar (ANY 1 triggers `KILL` — demote `BA-Larmor`)
1. Any of `vendor_oneway_sweep`, `rl_dr_rtb_oos`, `rl_dr_phys_polish_oos`, or simpler `mu_hc_v3_tuned` beats `ba_larmor_v22` on **`>= 3` of `{H_DAC_Z30_bal, H1z, H1p, H_Eddy45}`** on Train-26 nested 5-day LODO (cap 50), **OR**
2. `ba_larmor_v22` scores **`< 91.0%`** on Train-26 nested 5-day LODO `H0` (cap 50), **OR**
3. `ba_larmor_v22` modeled SU7000 parallel wall time stays **`> 21.0 s`** on Train-26 nested 5-day LODO `H0` (cap 50) (slower than `pcp_polish` `20.39 s`).

If `KILL` triggers (or if neither `PASS` nor `KILL` triggers -> `FAIL`), `BA-Larmor` is not promoted and the honest bug-fixed fair lag benchmark table (with `MU-HC-v3`, `vendor_oneway_sweep`, `RL-DR`, and coupled eddy-settle sweep) is reported as the disclosed hardware side study.

---

## 7. Compute Host and Resource Limits

- **Compute host:** Remote GPU host (NVIDIA RTX 3090 24 GB VRAM; checked via `nvidia-smi` for no other process `> 4 GB` before GPU training; CPU workers strictly capped at **`<= 8` threads** with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
- **Expected wall time:** ~2.0–2.5 hours total (GPU `RL-DR` 5-fold PPO training ~30 min; nested LODO tuning ~20 min; exhaustive 26-vol eval + lag magnitude sweep ~35 min; all-26 pixel-level Poisson ~20 min).

---

## 8. Physical Parameters, Units, and Sources

| Parameter | Value(s) | Physical Unit | Source / Epistemic Status |
| :--- | :--- | :--- | :--- |
| Lattice step sizes (`step_dz_dac`, `step_dsx_dac`, `step_dsy_dac`) | `8–80` (Z), `8–180` (X/Y) | Hitachi SU7000 DAC ticks / lattice step (no `µm` or `mA` conversion in dataset) | Upstream SEM-FASTGym V1.0 `volumes.csv` (Zenodo `10.5281/zenodo.25042491`) |
| Magnification (`magnification_x`) | `3,500–40,000` (`NA -> 25,000`) | Dimensionless (`×`) | Upstream `volumes.csv` & `scripts/afas_rl_v2.py:378` |
| DAC safety rails (`FOCUS_MIN/MAX`, `STIG_MAX_DAC`) | `[0, 65535]` (Z), `[-2000, +2000]` (X/Y) | DAC ticks | Upstream `scripts/afas_rl_v2.py:83-85` |
| Axis settling delay law (`SETTLE_T_MIN`, `SETTLE_ALPHA`, `SETTLE_MAX`) | `clip(0.15 + 0.005 * |ΔDAC| * max(1, mag/25000), 0.15, 2.0)` | Seconds (`s`) | Upstream `scripts/afas_rl_v2.py:87-89, 396-404` |
| Frame acquisition time (`T_ACQ_S`) | `0.50` (primary); swept `{0.25, 0.50, 1.00}` | Seconds / frame (`s`) | **Assumed** (not in upstream; parametric sweep reported) |
| Coil inductance ratio (`COIL_INDUCTANCE_RATIO`) | `10.0` (`tau_Z / tau_XY`) | Dimensionless | **Assumed** (iron-core objective vs air-core stigmator; secondary column only) |
| DAC Z-backlash magnitude (`h_dac`) | `30` (core); swept `{10, 30, 60}` | DAC ticks (converted to integer lattice steps `round(h_dac / step_dz_dac)`) | **Assumed parametric sweep** (NOT instrument-measured) |
| Lattice static backlash width (`w`) | `1` (`H1z`, `H1p/m`), `2` (`H2p/m`) | Lattice steps | **Assumed parametric sweep** |
| Decoupled eddy decay factor (`alpha`) | `0.55` (`H_Eddy45`); swept `{0.25, 0.55, 0.80}` | Dimensionless fraction per frame | **Assumed parametric sweep** |
| Coupled physical eddy time constant (`tau_eddy`) | Swept `{0.5, 1.0, 2.0}` (`alpha_eff = 1 - exp(-t_step / tau_eddy)`) | Seconds (`s`) | **Assumed parametric sweep** (resolves eddy/settle double-counting) |
| Focus Z-drift rate (`rate_z`) | `0.04` (`H_Drift04`); swept `{0.02, 0.04, 0.08}` | Lattice steps / frame | **Assumed parametric sweep** |
| Pixel-level shot noise (`gain`, `sigma_read`) | `gain in {0.50, 0.15}`, `sigma_read = 2.0` | `e-/gray` (effective gain), 8-bit ADU (`gray`) | **Assumed parametric stress** on raw `uint8` `388x388` micrographs (`clip(round(Poisson(g*I)/g + N(0,2)), 0, 255)`) |
| Scalar feature shot noise (`shot_noise_sigma`) | `0.015` | Log-sharpness / log-spectral units | **Assumed** symmetric feature-space noise (with fixed `_pair_memo`) |
| Frame count (`steps`) | Integer `1..50` | Frames (dimensionless; dose proxy ONLY at fixed dwell time and beam current; no `e-/nm²` metadata exists) | Upstream `SEMSimulator` contract |
