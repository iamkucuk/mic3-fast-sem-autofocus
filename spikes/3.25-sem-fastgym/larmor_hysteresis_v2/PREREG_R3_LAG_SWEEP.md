# Pre-Registration: Round-3 Train-26 `×0.5 / ×2` Lag Parameter Sweep (`larmor_hysteresis_v2`)

**Status:** Frozen and committed **BEFORE** executing the `×0.5 / ×2` lag grid on Train-26 design volumes.  
**Scope:** Strictly a disclosed exploratory side study on **Train-26 design volumes only** (`vol_01..vol_17, vol_32..vol_40`; 26 volumes, 5 acquisition days, `15,140` starts; **0 Blind-14 volumes**). Blind-14 (`vol_18..vol_31`) is frozen and MUST NOT be scored.

---

## 1. Purpose & Motivation (Round-3 Audit Findings F1, F2, F4)

Round-3 Tier 2 audits identified three fairness/robustness gaps in the lag side study:
1. Controller hyperparameters and post-look edits (`53e6d56 -> 42be5ee`) were evaluated on fixed single lag magnitudes (`30 DAC` Z-backlash, `alpha=0.55` eddy lag, `rate_z=0.04` drift), never swept at `×0.5` and `×2`.
2. `BacklashActuatorV2` was modified by 93 lines between `53e6d56` (v2.0) and `42be5ee` (v2.1), lowering wrapped baselines (`ba2_rl_rtb`, `ba2_pcp_polish`, `ba2_system1`) on Blind-14.
3. Unseen lag magnitudes (`×0.5` and `×2`) must be evaluated **once** with a **frozen controller** and the **v2.0 (`53e6d56`) baseline wrapper** (plus unwrapped baselines), with outcomes reported verbatim as measured (`WIN`, `TIE`, or `LOSS` from paired 26-volume bootstrap 95% CIs).

---

## 2. Frozen Simulator, Controllers, and Wrappers

- **Controller code frozen at `b464149`:** `larmor_controllers.py` and `lens_sim_v2.py` are NOT modified.
- **Frozen controller parameters (from `logs/train26_lodo_tuning.json`):** `rho_thresh = 0.55`, `drop_min = 0.03`, `trust_tau = 5.0`.
- **Six controllers evaluated per regime (`cap = 50`, official SEM-FASTGym step rules, `open_world_margin = 2`):**
  1. `ba_larmor_mu_hc`: frozen v2.1 `BALarmorMUHCController(0.55, 0.03, 5.0)`.
  2. `mu_hc_v3`: frozen v2.1 `MUHCv3Controller(0.55, 0.03)`.
  3. `rl_rtb_oos`: unwrapped out-of-sample 5-day LODO `plain47_64_64_32` PPO + RTB (`models/lodo_<day>/policy.onnx`, zero `all40`).
  4. `pcp_polish`: unwrapped `PCP-C3 -> PhysicsAFAS polish` (`FROZEN_POLISH_CONFIG`).
  5. `ba2v20_rl_rtb`: exact v2.0 (`53e6d56`) `BacklashActuatorV2` wrapper around `rl_rtb_oos`.
  6. `ba2v20_pcp_polish`: exact v2.0 (`53e6d56`) `BacklashActuatorV2` wrapper around `pcp_polish`.

---

## 3. Pre-Registered 9-Condition Lag Grid (`×0.5`, `×1` Anchor, `×2`)

All lag magnitudes are **assumed** stress parameters (not calibrated measurements on the Hitachi SU7000):

| Family | `×0.5` (unseen) | `×1` (reference anchor) | `×2` (unseen) | Physical meaning |
|---|---|---|---|---|
| **Z-only DAC backlash (balanced polarity)** | `H_DAC_Z15_bal` (`h_dac=15.0`) | `H_DAC_Z30_bal` (`h_dac=30.0`) | `H_DAC_Z60_bal` (`h_dac=60.0`) | `w_z = round(h_dac / step_dz_dac)`, deterministic balanced `sigma in {-1, +1}` |
| **3-axis eddy-current lag (time constant `tau`)** | `H_Eddy_tau05` (`alpha=0.80`, `tau ≈ 0.62` frames) | `H_Eddy45` (`alpha=0.55`, `tau ≈ 1.25` frames) | `H_Eddy_tau20` (`alpha=0.33`, `tau ≈ 2.50` frames) | `a_t = a_{t-1} + alpha * (c_t - a_{t-1})` on `(Z, X, Y)` |
| **Z thermal focus drift (`rate_z`)** | `H_Drift02` (`rate_z=0.02` step/frame) | `H_Drift04` (`rate_z=0.04` step/frame) | `H_Drift08` (`rate_z=0.08` step/frame) | `a_z = c_z - round(rate_z * (steps - 1))` |

---

## 4. Split, Execution, and Verdict Rules

- **Volumes:** Strictly **Train-26** (`vol_01..vol_17`, `vol_32..vol_40`; 26 volumes, `15,140` starts per `(regime, controller)` cell). An explicit runtime assertion aborts if any Blind-14 volume (`vol_18..vol_31`) is passed.
- **Single execution:** The grid is run **exactly once** after this file is committed. No controller edits or re-runs based on the observed outcomes.
- **Primary comparison per regime:** Compare `ba_larmor_mu_hc` (and `mu_hc_v3`) against the **best non-Larmor baseline** in that regime (`max` over `rl_rtb_oos`, `pcp_polish`, `ba2v20_rl_rtb`, `ba2v20_pcp_polish` by pooled Train-26 exact success), AND specifically against `ba2v20_rl_rtb` and `rl_rtb_oos`.
- **Verdict rule (paired 26-volume bootstrap, 10,000 resamples, seed 0):**
  - `WIN`: 95% CI lower bound `> 0.0` pts.
  - `LOSS`: 95% CI upper bound `< 0.0` pts.
  - `TIE`: 95% CI spans `0.0` pts.
- **Outputs:** Raw per-volume CSV `logs/r3_lag_sweep_train26.csv.gz` (all 9 × 6 × 26 = 1,404 rows, every start count, exact count, reversals, path length, wall-time sums) and metadata `logs/r3_lag_sweep_train26_meta.json`.
