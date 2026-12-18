# Pre-Registration: Organizer RL OOS + Same PhysicsAFAS Polish on Test-14 (`PREREG_RLPOLISH_T14.md`)

**Status:** Frozen and committed **BEFORE** executing the Test-14 run.  
**Evidence level:** **`development`** (explicitly authorized single Test-14 scoring for Option 2; Test-14 look #16 in `BLIND_LOOKS.md`). No method choice or hyperparameter tuning uses this result; nothing from this run may be called held out, blind, or confirmatory.

---

## 1. Purpose & Equal-Footing Scope

Design blueprint Option 2 (`design-325-improve.md` §2) closes two remaining H0 fairness gaps:
1. Previously, out-of-sample Organizer RL + Stage-2 `PhysicsAFAS` polish (`RLPhysicsPolishController`) had been scored only on Train-26 (`5-day LODO`, `15,140` starts; `RESULTS.md` §7), while Test-14 (`vol_18..vol_31`, `10,206` starts) had only the legacy in-sample `all40` RL + polish control (`RESULTS.md` §§1–6).
2. The headline H0 table left Organizer `RL+RTB OOS` at cap 15 as `n/a` on Test-14 (and therefore Full-40).

This single run scores the frozen Train-26 out-of-sample RL ONNX bundle (`larmor_hysteresis_v2/models/train26`) on Test-14 with the identical `PhysicsAFAS` polish stage, and scores `rl_rtb_oos` at cap 15 in the same run.

---

## 2. Frozen Code, Model Bundle, Simulator, and Split

- **Controller code unchanged:** `fairness_rl_polish/controllers_rl.py` (SHA-256 `6ed14c0359b4e533e285c155c88fe3f37f00dd850c95e0a6bed998fbec3bc1e4`), `controller.py` (SHA-256 `a22885403d8d3891be38d1ee6d80032e2057afd1a7b74ee57ba50f320090a892`), and `pcp_fusion/controllers.py` (SHA-256 `eb610f6d91cf4f7cdb0cd7fab43f260ab06cbb3d7865cd8d68541409a9bddd69`) are **not modified**.
- **Polish configuration (frozen):** `min_polish_rem = 1`, `phys_max_excursion = 6` (identical to `pcp_fusion/FROZEN_POLISH_CONFIG` `full_then_polish_r1_me6`).
- **Organizer RL bundle (frozen, out-of-sample):** `larmor_hysteresis_v2/models/train26/policy.onnx` (`plain47_64_64_32_train26`, SHA-256 `1a76e4e44ed9e3886bc1cc9de9a4dffa921d6aabeda53afa823e2af42d4a74d7`; trained strictly on Train-26 `vol_01..17, 32..40`, `blind14_excluded = true`, `0` Test-14 training volumes, normalizer parity `<= 3.5e-10`).
- **Simulator & data:** `FastSim` (`fastsim.py`) on the existing `frames_v1` cache, `open_world_margin = 2`, exact-optimum `(0, 0, 0)` stop criterion.
- **Split:** `Test-14` (`vol_18..vol_31`, 14 volumes from acquisition days `2026-10-08` and `2026-10-29`, `10,206` recorded lattice starts).
- **Arms evaluated at caps `50`, `25`, `15`:**
  1. `rl_rtb_oos`: Organizer RL OOS + return-to-best (`eval_larmor_v2._rl_rtb_run`).
  2. `rl_oos_phys_polish`: Organizer RL OOS -> identical `PhysicsAFAS` Stage-2 polish (`RLPhysicsPolishController`).
  3. `rl_oos_rtb_lminms`: Organizer RL OOS + return-to-best scored by `lmin_ms` (`controllers_rl.rl_rtb_lminms`).
- **Comparator:** Committed `pcp_phys_polish` (`pcp_fusion/logs/pervolume_pcp_fusion.csv.gz`, Test-14: `94.54 / 92.55 / 79.39%`; Full-40: `96.14 / 94.84 / 84.58%`), not re-run.
- **Remaining disclosed difference:** The RL policy was trained with `max_episode_steps = 50`; caps 25 and 15 lie outside its training budget. `PhysicsAFAS` default thresholds were chosen on all 40 volumes (`controller.py:5-7`), shared equally by both polished arms (`rl_oos_phys_polish` and `pcp_phys_polish`).

---

## 3. Pre-Registered Validity Anchor, Result Bar, WIN Rule, and Text Rule

1. **Validity anchor (must pass before reading or reporting any new cell):**
   - `rl_rtb_oos` at caps `50` and `25` on Test-14 (`vol_18..vol_31`, `28` `(cap, vol)` cells, `20,412` episodes) must reproduce `larmor_hysteresis_v2/logs/per_volume_eval.csv.gz` (`regime == "H0"`, `ctrl == "rl_rtb_oos"`) with **0 differing episodes** (exact match on `(n, exact, ws, trunc, la, sum_steps)` for every volume and cap).
2. **Result bar:**
   - Every cell (`rl_rtb_oos`, `rl_oos_phys_polish`, `rl_oos_rtb_lminms` at caps `50 / 25 / 15` on Test-14, plus combined Full-40 with committed Train-26 logs) is reported verbatim regardless of outcome.
3. **WIN / TIE / LOSS rule:**
   - Paired 14-volume bootstrap (`10,000` resamples with replacement, `random.Random(0)`) of the pooled exact-match rate difference in percentage points (`A - B`, same scheme as `replay_larmor_v2.py::_paired_vol_boot`):
     - **WIN:** 95% CI lower bound `> 0.00` pts.
     - **LOSS:** 95% CI upper bound `< 0.00` pts.
     - **TIE:** 95% CI spans `0.00` pts (including `lo <= 0 <= hi`).
4. **Text rule (mandatory):**
   - If `pcp_phys_polish - rl_oos_phys_polish` at **cap 50** on Test-14 is a **TIE** (95% CI spans `0`), the README fairness bullet **must** explicitly state: `"TIE at cap 50 when the organizer RL gets the same polish"`.

---

## 4. Outputs & Replay Pinning

- Raw per-volume log: `fairness_rl_polish/logs/rl_oos_polish_test14_per_volume.csv.gz` (`126` rows: `3` arms × `3` caps × `14` volumes).
- Raw per-episode log: `fairness_rl_polish/logs/rl_oos_polish_test14_episodes.csv.gz` (`91,854` rows: `3` arms × `3` caps × `10,206` starts).
- Metadata: `fairness_rl_polish/logs/rl_oos_polish_test14_meta.json`.
- Ledger: one new row (#16, level `development`) appended to `BLIND_LOOKS.md`.
- Offline verification: `larmor_hysteresis_v2/replay_larmor_v2.py --replay` pins all new files by SHA-256, cross-checks per-episode sums against per-volume rows, verifies `0` differing episodes against `per_volume_eval.csv.gz`, recomputes every Test-14 and Full-40 number and paired bootstrap CI from raw logs, and asserts every quoted number in the judge documents.
