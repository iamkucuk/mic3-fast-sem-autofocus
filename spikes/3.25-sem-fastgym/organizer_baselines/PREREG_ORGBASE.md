# Pre-registration: Organizer Paper Baselines on Canonical 5-Fold CV (`PREREG_ORGBASE.md`)

Side study for Track 3.25 SEM-FASTGym (`side-325-organizer-baselines`, branched from anchor `larmor-hysteresis-325` @ `92870fc`). This document is committed **before** any scored run of the organizer baseline suite. Every downstream results commit and report cites this commit SHA.

## 1. Objective and Question

Run the organizer's own unchanged `scripts/run_baselines.py` at upstream SEM-FASTGym commit `95d5048c8623050ba747a8a16940952c23c87350` on its canonical 5-fold cross-validation split (`configs/folds_cv5.json`: 40 volumes, 8 validation / 32 training per fold), and place every completed organizer paper baseline row on equal footing alongside:

1. Team H0 controller `PCP-C3 -> PhysicsAFAS polish` (`../pcp_fusion/logs/pervolume_pcp_fusion.csv.gz`, method `pcp_phys_polish`, `subset=all`, `stratum=all`, committed at `92870fc`; not re-run).
2. Existing organizer out-of-sample RL comparator `RL+RTB OOS` (`../larmor_hysteresis_v2/logs/per_volume_eval.csv.gz`, `ctrl=rl_rtb_oos`, `cond=H0`, committed at `92870fc`; not re-run).

The open fairness question is whether any unchanged organizer classical baseline (notably `quadratic_line_search`, labeled in upstream `baselines/methods.py` as per-axis parabolic fit cf. AutoRASOR) outperforms `RL+RTB OOS` (78.89% on Test-14, 76.27% on Full-40 at cap 50), which would change the strongest organizer comparator.

## 2. Evidence Level and Test-14 Disclosure (Fixed Before Runs)

- **Evidence level: `development` for every number.** No untouched Track 3.25 volumes exist (Zenodo record `25042491` v1.0.0 contains 40 volumes, all previously scored). Nothing in this study is called held out, blind, or confirmatory.
- **Test-14 authorization:** Granted at `development` level only. Every organizer 5-fold validation fold contains Test-14 volumes (`vol_18..vol_31`), and each fold's training split uses other Test-14 volumes for per-fold hyperparameter selection (the organizer's protocol).
- **Zero feedback into team methods:** No team controller, weight, threshold, or hand-off rule is changed or selected using these results.
- **Ledger update:** Appending one row to `BLIND_LOOKS.md` (row #16, level `development`, method commit = upstream `95d5048`) upon scoring Test-14.

## 3. Upstream Protocol and Execution Order

All compute runs on the remote GPU host (CPU only, GPU unused, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, at most 10 worker processes, 1-min load monitored under 24, zero processes during the 12:40-13:20 CET quiet window).

1. **Upstream checkout (unchanged):** Fresh git clone of `SEM-FASTGym` checked out at `95d5048c8623050ba747a8a16940952c23c87350`, symlinked to the local 40-volume `sem_fastgym_v1` dataset under `data/sem_fastgym_v1` (gitignored). Verified before and after runs: `git diff 95d5048 --stat` must be empty.
2. **Upstream cache construction (unchanged commands):**
   - `python -m baselines.tables --workers 10`
   - `python -m baselines.tables_open --workers 10`
   - `python -m baselines.frames_open --workers 10`
   - `python -m baselines.tables_open --workers 10 --add-median`
3. **Timed single-fold check:** Run `fold 0` first to measure wall-clock time before launching all 5 folds.
4. **Environment parity check (`stop_at_start`):** Before quoting any comparison, verify that `stop_at_start` gives identical per-episode outcomes (exact match / wrong stop / steps) in upstream table-based episodes (`baselines/episode.py`) and in live `SEMSimulator` across all 40 volumes and starts.
5. **Run order (`scripts/run_baselines.py --main-budget 50 --workers 10 --no-plot`):**
   - **Primary classical batch (must complete before 12:30 CET go/no-go):** `stop_at_start`, `random_sampling`, `coordinate_sweep`, `hill_climb`, `quadratic_line_search`, `nelder_mead`.
   - **Stretch 1 (13:20-14:00 CET only if timed fold 0 shows it finishes safely before 13:50 CET, or before 12:30 CET if fast):** `ong1997` (5,184 configurations per fold).
   - **Stretch 2 (only if timed fold 0 fits within remaining wall-clock budget):** `gpr_exploit`, `imitation_dagger`, `imitation_dagger_aug`.
   - Any method that does not fit within the compute window is explicitly marked **not run** with the measured timing reason.

## 4. Keep Bar, Validity Bar, and Decision Rules

### 4.1 Validity Bar (Every Reported Row Must Pass All Checks)
1. **Unchanged upstream code:** `git -C <upstream> diff 95d5048 --stat` is empty (verbatim output recorded).
2. **All 5 folds complete:** All 5 folds (`fold0..fold4`) finish for every reported method, covering all 40 volumes with zero missing volumes or folds. Any incomplete method is marked **not run** with the reason.
3. **Start-count audit before reading scores:** Verify episode counts per volume directly from raw `eval_val_final.csv` before summarizing scores: expected `729` starts per Test-14 volume (`10,206` total on Test-14) and `25,346` total on Full-40. If any count differs, report the row with the exact count difference stated rather than dropping it.
4. **Simulator parity check:** `stop_at_start` outcomes in upstream `baselines/episode.py` match `SEMSimulator` across all 40 volumes / starts (0 mismatches).
5. **Deterministic offline replay & tamper check:** A pure-stdlib replay script (`replay_orgbase.py`) verifies SHA-256 hashes of every pinned raw log (`eval_val_final.csv` / `.csv.gz`, `budget_curve.json`, `selection.json`, committed comparator logs, and `stop_at_start` parity log), recomputes every reported metric and paired bootstrap CI from scratch, exits `0` from a fresh clone, and exits `1` under a 1-byte tamper test.

### 4.2 Result Bar
- **None.** Every valid baseline row is reported regardless of whether it wins, ties, or loses. No valid row may be dropped.

### 4.3 WIN / LOSS / TIE Rule
- **Paired volume bootstrap:** 10,000 resamples with replacement over the 14 volumes of Test-14 or the 40 volumes of Full-40 (`random.Random(0)`, matching `../larmor_hysteresis_v2/replay_larmor_v2.py`), computing the pooled exact-match percentage difference `(method_A - method_B)` on each resample.
- **95% percentile CI:** `[samples[250], samples[9749]]` (2.5th and 97.5th percentiles of 10,000 sorted draws).
- **Verdict:**
  - `WIN` if 95% CI lower bound `> 0.0` (excludes 0, strictly positive)
  - `LOSS` if 95% CI upper bound `< 0.0` (excludes 0, strictly negative)
  - `TIE` otherwise (95% CI includes 0)
- Both **micro-pooled** exact-match rate (sum of successes / sum of starts, matching the team's primary tables; on Test-14 all 14 volumes have 729 starts so micro == macro) and **volume-macro** mean exact-match rate (matching upstream `episode.summarize()`) are reported for Full-40.

### 4.4 Headline Comparator Rule
- If any valid organizer baseline row achieves a higher Test-14 exact-match rate at cap 50 than `RL+RTB OOS` (`8,052 / 10,206 = 78.89%`), state this prominently in the first lines of `RESULTS.md` and the worker report, noting that the headline organizer comparator in downstream judge documents (`README.md`, `SUMMARY_2PAGE.md`, `VIDEO_SCRIPT_120S.md`) would change in the subsequent merge step.

## 5. Equal-Footing Disclosure Matrix (Planned Config Table Fields)

Every reported method row will carry an explicit configuration table stating:
- **Upstream source / commit** (e.g., upstream `95d5048` unchanged vs committed team log)
- **Split & hyperparameter selection protocol** (organizer 5-fold CV selecting on 96 starts/vol of 32 training volumes at cap 50; vs `PCP-C3 -> polish` hand-off tuned on all starts of Train-26 with PhysicsAFAS defaults chosen on all 40 volumes; vs `RL+RTB OOS` Train-26 / 5-day LODO PPO bundle trained at cap 50)
- **Return-to-best (RTB) wrapper** (`no` for unchanged upstream classical methods vs `yes` for committed `RL+RTB OOS`)
- **Starts per volume** (expected 729 per Test-14 volume; 25,346 total on Full-40)
- **Cap 25 and Cap 15 evaluation provenance** (upstream `run_baselines.py --main-budget 50` evaluates the cap-50-selected configuration at all budgets `(5, 10, 15, 20, 25, 30, 50, 100)` into `budget_curve.json`, and writes per-episode `eval_val_final.csv` at cap 50; cross-checked against cap-50 `eval_val_final.csv` truncation steps where methods are budget-agnostic).
