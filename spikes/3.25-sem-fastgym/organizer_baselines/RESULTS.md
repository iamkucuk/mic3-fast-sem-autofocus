
# Organizer Paper Baselines on Canonical 5-Fold CV (`RESULTS.md`)

**HEADLINE COMPARATOR CHANGE AT CAP 50:** Unchanged upstream `quadratic_line_search` ("Per-axis parabolic fit (cf. AutoRASOR, Zhang et al. 2026)", commit `95d5048`) scores **83.79%** (**8,552 / 10,206**) on Test-14 at cap 50 — **+4.90 pp above `RL+RTB OOS` (78.89%, 8,052 / 10,206; paired 14-volume 95% CI `[-1.11, +10.82]`, TIE)** — and **78.55%** micro (**19,910 / 25,346**; **78.74%** macro) on Full-40 at cap 50 (above `RL+RTB OOS` at **76.27%** micro / **78.50%** macro). Under the pre-registered Headline Comparator Rule ([`PREREG_ORGBASE.md`](PREREG_ORGBASE.md) §4.4, committed at `4f00a72` prior to any scored run), **`quadratic_line_search` replaces `RL+RTB OOS` as the strongest organizer comparator at cap 50** in downstream judge documents. Against this stronger organizer comparator, `PCP-C3 -> PhysicsAFAS polish` (**94.54%** on Test-14, **96.14%** micro on Full-40) still **WINS** by **+10.75 pp `[+3.37, +19.66]`** on Test-14 (9W / 4T / 1L across 14 volumes) and **+17.58 pp `[+9.51, +26.80]`** on Full-40 (23W / 15T / 2L across 40 volumes).

- **Evidence level:** **`development`** for every number in this report. No untouched Track 3.25 data exists (all 40 volumes in Zenodo record `25042491` v1.0.0 have been previously scored). Nothing here is called held out, blind, or confirmatory.
- **Pre-registration commit:** `4f00a722f7ee17b25821b0dff3453c47d1880ef0` (`PREREG_ORGBASE.md`, committed `2026-12-17 09:58:44 +0100`, strictly before any scored run).
- **Upstream repository commit (unchanged):** `95d5048c8623050ba747a8a16940952c23c87350` (`git diff 95d5048 --stat` and `git status --short` both empty before and after all runs).
- **Test-14 ledger update:** Appended row #16 to `BLIND_LOOKS.md` (level `development`, method commit = upstream `95d5048`).
- **Compute host:** Remote GPU host (CPU only, GPU unused, thread-pinned `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, at most 10 worker processes, finished prior to 12:00 CET).

---

## 1. Validity Bar Audit (All Checks Passed Before Reading Scores)

| Validity Clause (`PREREG_ORGBASE.md` §4.1) | Result | Proof / Artifact |
|---|---|---|
| 1. Upstream code unchanged at `95d5048` | **PASS** | `git rev-parse HEAD` = `95d5048c8623050ba747a8a16940952c23c87350`; `git diff 95d5048 --stat` empty; `git status --short` empty |
| 2. All 5 folds complete per reported method | **PASS** | 8 of 8 completed methods (`stop_at_start`, `random_sampling`, `coordinate_sweep`, `hill_climb`, `quadratic_line_search`, `nelder_mead`, `ong1997`, `gpr_exploit`) plus 6 `methods_b25` controls have all 5 folds (`fold0..fold4`, 40 unique volumes) |
| 3. Start counts verified before reading scores | **PASS** | Every reported method: `729` starts per Test-14 volume (`10,206` on Test-14), `25,346` on Full-40; 0 per-volume count discrepancies vs committed comparator logs |
| 4. `stop_at_start` parity (`baselines/episode.py` vs live `SEMSimulator`) | **PASS** | `logs/stop_at_start_parity.json`: 40 volumes, `25,346 / 25,346` episodes matched (`0` mismatches in outcome, steps, initial distance, final distance; `34.55 s` wall time) |
| 5. `eval_val_final.csv` vs `budget_curve.json` cross-check | **PASS** | `0` discrepancies on cap 50 across all 320 volume-method cells; `0` budget-agnostic step-truncation diffs on cap 25 and cap 15 across all 320 cells (`step_trunc_diff_vols_vs_budget_curve == {25: 0, 15: 0}` for all 8 methods) |
| 6. Pure-stdlib offline replay & tamper check | **PASS** | `replay_orgbase.py --replay` verifies SHA-256 of every pinned file, recomputes all tables and 10,000-resample paired bootstraps, exits `0` from fresh clone, exits `1` on 1-byte tamper |

---

## 2. Primary Comparison Table — Organizer `--main-budget 50` Protocol (All Numbers: `development`)

Every upstream method was run via unchanged `scripts/run_baselines.py --main-budget 50 --no-plot` on the canonical 5-fold CV split (`configs/folds_cv5.json`: 32 train / 8 val per fold, hyperparameters selected per fold on 96 starts/train volume at cap 50, then evaluated on all recorded lattice starts of each validation volume across all budgets). Cap-50 rates come directly from raw `logs/upstream/<method>/fold*/eval_val_final.csv`; cap-25 and cap-15 rates come from `logs/upstream/<method>/fold*/budget_curve.json` from the same run (verified 0-diff against cap-50 `eval_val_final.csv` truncation steps on all 40 volumes).

**Paired bootstrap rule (`PREREG_ORGBASE.md` §4.3):** 10,000 volume resamples with replacement (`random.Random(0)`) on pooled exact-match percentage difference; `WIN` if 95% CI lower bound `> 0`, `LOSS` if upper bound `< 0`, `TIE` otherwise.

### 2.1 Test-14 (`vol_18..vol_31`, 14 volumes × 729 starts = `10,206` starts; micro == macro)

| Method (Source) | Cap 50 Exact (`n/10206`) | Cap 25 Exact (`n/10206`) | Cap 15 Exact (`n/10206`) | Cap 50 Mean Steps | `PCP -> polish` minus Method (Cap 50, 95% CI, Verdict) | Method minus `RL+RTB OOS` (Cap 50, 95% CI, Verdict) |
|---|---:|---:|---:|---:|---|---|
| **`PCP-C3 -> polish`** (team committed log) | **94.54%** (9,649) | **92.55%** (9,446) | **79.39%** (8,103) | — | — | +15.65 `[+10.23, +21.25]` **WIN** (14W/0T/0L) |
| **`quadratic_line_search`** (upstream `95d5048`, cf. AutoRASOR) | **83.79%** (8,552) | 8.99% (918) | 0.14% (14) | 28.93 | **+10.75 `[+3.37, +19.66]` WIN** (9W/4T/1L) | **+4.90 `[-1.11, +10.82]` TIE** (10W/0T/4L) |
| **`RL+RTB OOS`** (committed Train-26 PPO + team RTB) | 78.89% (8,052) | 74.31% (7,584) | n/a | — | +15.65 `[+10.23, +21.25]` **WIN** (14W/0T/0L) | — |
| `hill_climb` (upstream `95d5048`) | 76.59% (7,817) | 6.51% (664) | 0.14% (14) | 38.87 | +17.95 `[+12.83, +24.90]` **WIN** (14W/0T/0L) | -2.30 `[-10.17, +3.94]` **TIE** (7W/0T/7L) |
| `nelder_mead` (upstream `95d5048`, Rudnaya 2011) | 29.37% (2,997) | 2.12% (216) | 0.00% (0) | 26.64 | +65.18 `[+52.50, +78.80]` **WIN** (14W/0T/0L) | -49.53 `[-64.74, -34.90]` **LOSS** (0W/0T/14L) |
| `coordinate_sweep` (upstream `95d5048`, Batten 2000) | 28.03% (2,861) | 0.00% (0) | 0.00% (0) | 30.00 | +66.51 `[+56.00, +77.08]` **WIN** (14W/0T/0L) | -50.86 `[-64.51, -36.70]` **LOSS** (0W/0T/14L) |
| `gpr_exploit` (upstream `95d5048`, RBF GP) | 12.40% (1,266) | 12.39% (1,265) | 11.04% (1,127) | 10.26 | +82.14 `[+74.37, +89.37]` **WIN** (14W/0T/0L) | -66.49 `[-76.30, -55.68]` **LOSS** (0W/0T/14L) |
| `ong1997` (upstream `95d5048`, Ong 1997) | 12.35% (1,260) | 11.45% (1,169) | 5.30% (541) | 40.34 | +82.20 `[+64.30, +97.05]` **WIN** (14W/0T/0L) | -66.55 `[-81.44, -49.40]` **LOSS** (0W/0T/14L) |
| `random_sampling` (upstream `95d5048`) | 6.44% (657) | 0.00% (0) | 0.00% (0) | 50.00 | +88.11 `[+79.28, +93.42]` **WIN** (14W/0T/0L) | -72.46 `[-81.92, -60.41]` **LOSS** (0W/0T/14L) |
| `stop_at_start` (upstream `95d5048`, floor) | 0.14% (14) | 0.14% (14) | 0.14% (14) | 1.00 | +94.41 `[+85.28, +99.75]` **WIN** (14W/0T/0L) | -78.76 `[-88.28, -66.62]` **LOSS** (0W/0T/14L) |

**Per-volume exception note:** On Test-14 at cap 50, `quadratic_line_search` outperforms `PCP-C3 -> polish` on 1 of 14 volumes (`vol_18`: `726/729 = 99.59%` vs `721/729 = 98.90%`), ties on 4 volumes, and loses on 9 volumes.

### 2.2 Full-40 (`vol_01..vol_40`, 40 volumes, `25,346` starts; micro-pooled / volume-macro)

| Method (Source) | Cap 50 Exact Micro / Macro (`n/25346`) | Cap 25 Exact Micro / Macro (`n/25346`) | Cap 15 Exact Micro / Macro (`n/25346`) | `PCP -> polish` minus Method (Cap 50, 95% CI, Verdict) | Method minus `RL+RTB OOS` (Cap 50, 95% CI, Verdict) |
|---|---:|---:|---:|---|---|
| **`PCP-C3 -> polish`** (team committed log) | **96.14% / 97.14%** (24,367) | **94.84% / 96.14%** (24,039) | **84.58% / 87.69%** (21,437) | — | +19.87 `[+13.36, +27.07]` **WIN** (39W/1T/0L) |
| **`quadratic_line_search`** (upstream `95d5048`, cf. AutoRASOR) | **78.55% / 78.74%** (19,910) | 11.24% / 12.79% (2,850) | 0.15% / 0.18% (39) | **+17.58 `[+9.51, +26.80]` WIN** (23W/15T/2L) | **+2.28 `[-5.59, +10.90]` TIE** (22W/2T/16L) |
| **`RL+RTB OOS`** (committed Train-26 / 5-day LODO PPO + RTB) | 76.27% / 78.50% (19,332) | 73.18% / 75.63% (18,549) | n/a | +19.87 `[+13.36, +27.07]` **WIN** (39W/1T/0L) | — |
| `hill_climb` (upstream `95d5048`) | 70.45% / 70.85% (17,857) | 6.70% / 7.50% (1,698) | 0.15% / 0.17% (38) | +25.68 `[+19.38, +33.04]` **WIN** (40W/0T/0L) | -5.82 `[-11.44, -0.45]` **LOSS** (13W/0T/27L) |
| `coordinate_sweep` (upstream `95d5048`, Batten 2000) | 31.67% / 37.43% (8,028) | 0.00% / 0.00% (0) | 0.00% / 0.00% (0) | +64.46 `[+56.48, +71.94]` **WIN** (40W/0T/0L) | -44.60 `[-54.83, -34.05]` **LOSS** (4W/0T/36L) |
| `nelder_mead` (upstream `95d5048`, Rudnaya 2011) | 31.58% / 37.22% (8,005) | 2.65% / 3.30% (672) | 0.01% / 0.01% (2) | +64.55 `[+56.44, +72.35]` **WIN** (40W/0T/0L) | -44.69 `[-55.45, -33.35]` **LOSS** (3W/0T/37L) |
| `ong1997` (upstream `95d5048`, Ong 1997) | 16.61% / 20.11% (4,210) | 15.96% / 19.55% (4,046) | 9.16% / 12.37% (2,322) | +79.53 `[+68.60, +88.90]` **WIN** (38W/2T/0L) | -59.66 `[-70.02, -48.73]` **LOSS** (3W/0T/37L) |
| `gpr_exploit` (upstream `95d5048`, RBF GP) | 12.79% / 15.56% (3,242) | 12.77% / 15.54% (3,237) | 11.30% / 13.80% (2,864) | +83.35 `[+78.91, +87.38]` **WIN** (40W/0T/0L) | -63.48 `[-71.86, -54.48]` **LOSS** (2W/0T/38L) |
| `random_sampling` (upstream `95d5048`) | 7.38% / 8.69% (1,871) | 0.00% / 0.00% (0) | 0.00% / 0.00% (0) | +88.76 `[+84.75, +91.91]` **WIN** (40W/0T/0L) | -68.89 `[-76.99, -60.14]` **LOSS** (1W/0T/39L) |
| `stop_at_start` (upstream `95d5048`, floor) | 0.16% / 0.18% (40) | 0.16% / 0.18% (40) | 0.16% / 0.18% (40) | +95.98 `[+91.82, +99.33]` **WIN** (40W/0T/0L) | -76.11 `[-84.65, -66.84]` **LOSS** (0W/0T/40L) |

**Per-volume exception note:** On Full-40 at cap 50, `quadratic_line_search` outperforms `PCP-C3 -> polish` on 2 of 40 volumes (`vol_16`: `695/729 = 95.34%` vs `650/729 = 89.16%`; `vol_18`: `726/729 = 99.59%` vs `721/729 = 98.90%`), ties on 15 volumes, and loses on 23 volumes.

### 2.3 Cap-50 Outcome Breakdown on Test-14 (`10,206` starts)

| Upstream Method (`95d5048`) | Exact Success | Wrong Stop | Truncated | Left Area (OOB) | Mean Steps |
|---|---:|---:|---:|---:|---:|
| `quadratic_line_search` | 83.79% (8,552) | 12.45% (1,271) | 1.33% (136) | 2.42% (247) | 28.93 |
| `hill_climb` | 76.59% (7,817) | 13.81% (1,409) | 8.77% (895) | 0.83% (85) | 38.87 |
| `nelder_mead` | 29.37% (2,997) | 41.05% (4,190) | 2.81% (287) | 26.77% (2,732) | 26.64 |
| `coordinate_sweep` | 28.03% (2,861) | 71.97% (7,345) | 0.00% (0) | 0.00% (0) | 30.00 |
| `gpr_exploit` | 12.40% (1,266) | 73.28% (7,479) | 0.00% (0) | 14.32% (1,461) | 10.26 |
| `ong1997` | 12.35% (1,260) | 13.28% (1,355) | 74.00% (7,552) | 0.38% (39) | 40.34 |
| `random_sampling` | 6.44% (657) | 93.56% (9,549) | 0.00% (0) | 0.00% (0) | 50.00 |
| `stop_at_start` | 0.14% (14) | 99.86% (10,192) | 0.00% (0) | 0.00% (0) | 1.00 |

---

## 3. Cap-25 Equal-Footing Control — Upstream `--main-budget 25` (`methods_b25`)

Because upstream `scripts/run_benchmark.py:72` runs `run_baselines.py` separately for `--main-budget 25` (allowing per-fold hyperparameter re-selection tailored to cap 25, e.g. `w=1` for `coordinate_sweep`, `steps=[1]` for `hill_climb`, `k=10` for `random_sampling`), we ran the exact upstream `--main-budget 25` command across all 5 folds for the 6 fast classical baselines (`logs/upstream_b25/*/fold*/eval_val_final.csv`). Even with cap-25-specific per-fold selection, all classical baselines stay below **9%** on Test-14 (and below **12%** on Full-40) because axis-by-axis probing requires ~24–38 steps to reach the optimum from distant starts.

| Method (`methods_b25`, upstream `95d5048`, `development`) | Test-14 Cap 25 (`n/10206`) | Full-40 Cap 25 Micro / Macro (`n/25346`) | Test-14 Mean Steps | `PCP -> polish` minus Method (Test-14 Cap 25, 95% CI, Verdict) | Selected Config(s) Across 5 Folds |
|---|---:|---:|---:|---|---|
| `quadratic_line_search` (`b25`) | 8.99% (918) | 11.24% / 12.79% (2,850) | 23.86 | +83.56 `[+75.14, +89.02]` **WIN** | `polar_total`, `offsets=[-2, 2]` (5/5 folds; unchanged) |
| `coordinate_sweep` (`b25`) | 8.49% (866) | 11.65% / 14.36% (2,954) | 18.00 | +84.07 `[+75.36, +89.89]` **WIN** | `passes=2, w=1` (5/5 folds; vs `w=2` at cap 50) |
| `hill_climb` (`b25`) | 8.20% (837) | 8.47% / 9.63% (2,148) | 24.25 | +84.35 `[+75.01, +90.25]` **WIN** | `steps=[1]` with `polar_total` (4/5) or `variance` (1/5) |
| `nelder_mead` (`b25`) | 5.69% (581) | 6.66% / 8.25% (1,687) | 20.24 | +86.86 `[+77.97, +92.94]` **WIN** | `init_step=2, xatol=1.0` (5/5 folds; vs `0.5` at cap 50) |
| `random_sampling` (`b25`) | 1.36% (139) | 1.55% / 1.78% (392) | 11.00 | +91.19 `[+81.55, +97.33]` **WIN** | `k=10` (`w=1/2`, `polar_total/variance/tenengrad`) |
| `stop_at_start` (`b25`) | 0.14% (14) | 0.16% / 0.18% (40) | 1.00 | +92.42 `[+82.77, +98.56]` **WIN** | `{}` (5/5 folds) |

*(Note: `gpr_exploit` has a single fixed config `{"n_init": 5, "w": 2}`, so its cap-25 score is identically **12.39%** on Test-14 / **12.77%** on Full-40 under both cap-50 and cap-25 selection; `ong1997` cap-50-selected config scores **11.45%** on Test-14 / **15.96%** on Full-40 at cap 25.)*

---

## 4. Per-Method Configuration and Equal-Footing Disclosure Table

All methods were evaluated on the identical 40 volumes (`25,346` recorded starts; `729` per Test-14 volume = `10,206`), identical open-world boundary (`open_world_margin=2`), identical step accounting (start frame = 1, every acquired image = 1 step including revisits), and identical exact-optimum `(0, 0, 0)` success criterion. Known protocol differences are stated explicitly below:

| Method | Code Source & Commit | Split & Selection Protocol | RTB Wrapper | Starts / Vol (T14 / F40) | Selected Params (Cap 50, all 5 folds) | Disclosed Equal-Footing Differences |
|---|---|---|---|---|---|---|
| `PCP-C3 -> polish` | Team committed log (`92870fc`, `../pcp_fusion/logs/pervolume_pcp_fusion.csv.gz`) | Hand-off tuned on all starts of Train-26; PhysicsAFAS defaults chosen viewing all 40 vols (`controller.py:5-7`) | No (uses Stage-2 PhysicsAFAS polish) | 729 / 25,346 | Frozen `full_then_polish_r1_me6` | Train-26 hand-off (not 5-fold CV); PhysicsAFAS thresholds chosen on all 40 vols (`development` on every fold) |
| `RL+RTB OOS` | Team committed log (`92870fc`, `../larmor_hysteresis_v2/logs/per_volume_eval.csv.gz`) | Train-26 PPO bundle on Test-14; 5-day LODO PPO bundles on Train-26; trained at cap 50 | **Yes** (team RTB wrapper, 1-step reserve) | 729 / 25,346 | `plain47_64_64_32` PPO | Uses team RTB wrapper; Train-26/LODO split rather than upstream 5-fold × 3-seed RL; cap-15 not evaluated (`n/a`) |
| `quadratic_line_search` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV (`folds_cv5.json`); 70 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `measure=polar_total, offsets=[-2, 2]` (5/5) | Per-fold selection uses Test-14 volumes when in fold train split; no RTB wrapper; cap 25 also verified with `methods_b25` |
| `hill_climb` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 12 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `measure=polar_total, steps=[2, 1]` (5/5) | Same as above |
| `coordinate_sweep` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 8 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `w=2, passes=2` (5/5; uses `variance_med3`) | Same as above |
| `nelder_mead` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 6 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `init_step=2, xatol=0.5` (5/5) | Same as above |
| `ong1997` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 5,184 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `k=1, signs=[1,-1,1], t1_index=10, t2=0.1, t3=4.0, t4=2.0` (5/5) | Same as above |
| `gpr_exploit` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 1 fixed config (`heavy=True`) | **No** | 729 / 25,346 | `w=2, n_init=5` (5/5) | Same as above |
| `random_sampling` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 36 configs selected per fold on 96 starts/train vol at cap 50 | **No** | 729 / 25,346 | `measure=polar_total, w=2, k=49` (5/5) | Same as above |
| `stop_at_start` | Upstream `95d5048` unchanged (`run_baselines.py`) | Canonical 5-fold CV; 1 fixed config (reference floor) | **No** | 729 / 25,346 | `{}` (5/5) | Verified 25,346/25,346 identical to live `SEMSimulator` (`0` mismatches) |

---

## 5. Upstream `paper=True` Methods Not Run in This Side Study

| Upstream Method (`95d5048`) | Status Here | Exact Reason |
|---|---|---|
| `imitation_dagger`, `imitation_dagger_aug` | **Not run** | Requires building three additional upstream caches (`outputs/feature_tables/lmin_ptot`, `outputs/feature_tables/oob_beam_lmin_ptot/raw`, `outputs/synthetic_tables/cv5_lmin_ptot/fold{0..4}`) plus 5-fold PyTorch MLP DAgger CPU training across 2 arms; did not fit safely ahead of the 12:30 CET go/no-go and 12:40–13:20 CET quiet window. |
| `beacon` | **Not run** | Marked `heavy=True` with 24 GP-BO configs (up to 42 GP refits/ep × 24 configs vs single-config `gpr_exploit`, which took 44 min across 5 folds). Previously evaluated on Track 3.25 in `../logs/pervolume_beacon.csv.gz` (see `docs/valency-ledger.md`). |
| `mapfost` | **Not run** | Separate image-pair table pipeline (`baselines.mapfost_tables`); previously evaluated on Track 3.25 in `../logs/pervolume_all_configs.csv.gz` (see `docs/valency-ledger.md`). |
| `deepfocus_pair` | **Not run** | Requires 5-fold CNN training (`baselines.deepfocus_style`, ~7 h/fold on GPU; GPU unavailable); 7-fold LOSO 5-crop DeepFocus5 was evaluated separately in `../deepfocus5_loso/`. |
| 5-fold × 3-seed PPO RL (`run_cv5.py`) | **Not run** | Excluded per design blueprint §3; existing Train-26 / 5-day LODO `RL+RTB OOS` row is carried in Section 2 with its split/wrapper difference disclosed in Section 4. |

---

## 6. Execution Log & Verbatim Proofs

### 6.1 Upstream Git Integrity (Remote GPU Host, Before and After All Runs)
```text
$ git rev-parse HEAD
95d5048c8623050ba747a8a16940952c23c87350
$ git diff 95d5048 --stat
(empty)
$ git status --short
(empty)
```

### 6.2 Upstream Cache Build & Timed Runs (Remote GPU Host, CPU Only, Thread-Pinned)
1. **Single-volume timing (`vol_01`, 1 worker):** `baselines.tables` `10.9 s`, `baselines.tables_open` `53.3 s`, `baselines.frames_open` `14.6 s`, `baselines.tables_open --add-median` `8.7 s` (`87.5 s` total).
2. **Full 40-volume cache build (`--workers 10`, detached):** completed `rc=0` in `17m43s` (`09:00:43Z`–`09:18:38Z`).
3. **`stop_at_start` simulator parity (`baselines/episode.py` vs live `SEMSimulator`, 40 vols):**
   ```text
   PARITY DONE: vols=40 starts=25346 mismatches=0 wall=34.55s
   ```
4. **Timed fold 0 (`--main-budget 50`, 6 primary classical methods, `--workers 8`):** `selection done in 20s`, `all done in 32s` (`real 0m33.038s`).
5. **All 5 folds (`--main-budget 50`, 6 primary classical methods, `--workers 8`):** `selection done in 80s`, `all done in 135s` (`real 2m15.265s`).
6. **`ong1997` (`--main-budget 50`, 5,184 configs/fold, `--workers 10`):** fold 0 `selection done in 459s`, `all done in 468s`; folds 1–4 `selection done in 1480s`, `all done in 1496s`.
7. **Cap-25 control (`--main-budget 25`, 6 fast classical methods, `--workers 6`):** `selection done in 96s`, `all done in 164s` (`real 2m44.839s`).
8. **`gpr_exploit` (`--main-budget 50`, `--workers 5`):** 20-episode probe across all 8 budgets measured `mean_steps=10.2` (`0.034–0.061 s/ep`); all 5 folds `selection done in 203s`, `all done in 2650s` (`10:11:42Z`–`10:55:53Z`, `rc=0`).

### 6.3 Offline Replay Command
```bash
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/3.25-sem-fastgym/organizer_baselines/replay_orgbase.py --replay
```
Verifies SHA-256 hashes of all pinned raw logs (`eval_val_final.csv`, `budget_curve.json`, `selection.json`, `stop_at_start_parity.json`, `pervolume_pcp_fusion.csv.gz`, `per_volume_eval.csv.gz`, `folds_cv5.json`, `PREREG_ORGBASE.md`, `RESULTS.md`, `orgbase_results.json`), recomputes every metric and 10,000-resample paired bootstrap CI from scratch, asserts every quoted value in `RESULTS.md`, and exits `1` on any 1-byte tamper.
