# Pre-Registration: `side-325-next4` — Neural-Physics `CNN-pm2` Reach-Clipped Warm-Start inside Submitted `Unified` (Train-26 5-Fold CV Only)

- **Branch:** `side-325-next4` (branched from `final-325` @ `fa92cd880548f753266fe55064f2cd0ec3cca90c`; anchor branches `final-325` and `fix-325-gate4` @ `7481b50b5c82368e2725015e5ea369f94f22ead7` untouched).
- **Evidence level:** **`development`** (Train-26 5-fold acquisition-session CV ONLY; **`0` Test-14 volumes opened; `0` new `BLIND_LOOKS.md` rows**). Note: as in submitted `Unified` (Table 1), `cnn_pm2` uses its existing frozen 7-fold LOSO ONNX weights (strictly out-of-session on each Train-26 volume, with the disclosed second-order stacking caveat that Test-14 acquisition days participate in the 6-session training folds of Train-26 volumes).
- **Scope:** Does not alter tonight's submission (`SUMMARY_2PAGE.md`, `VIDEO_SCRIPT_120S.md`, `FORM_BLURB.md`, `README.md`, and figures are untouched); decides whether `README.md` lists this method as a side study.

## 1. Selection Rationale (Why This Option Has the Largest Expected Gain Inside `Unified`)

Prior side studies tested pure Stage-1 physics tweaks (`Search-Before-Poll` in `promote-325-searchpoll` and `C3 LambdaMin-RichSharper` in `side-325-next2`/`next3`) that were `DO NOT KEEP` inside `Unified`. Diagnostic analysis of the committed Train-26 `Unified` log (`unified_3regime/logs/unified_3regime_episodes.csv.gz`, `vol not in 18..31`) shows why:
- **Cap 50 (`System-1`):** `15,009 / 15,140` (`99.13%`), leaving only `131` failures (`109` on `vol_16` where `stop_no_seam` flags `0/109`).
- **Cap 25 (`PCP-C3 -> PhysicsAFAS`):** `14,593 / 15,140` (`96.39%`), `547` failures — **`255` (`46.6%`) are `left_area` inside `PCP-C3`** (`vol_14: 243`, `vol_16: 6`, `vol_12: 3`, `vol_13: 3`) caused by astigmatic saddles and false direction bounds.
- **Cap 15 (`PCP-C3 -> PhysicsAFAS`):** `13,334 / 15,140` (`88.07%`), `1,806` failures — **`180` `left_area`** plus **`1,483` `budget_reserve`** (`pcp_steps = 14`, `731` within `L1 <= 2`).

In submitted `Unified`, the `< 38`-frame branch (`Caps 25 & 15`) ignores the frozen 7-fold LOSO `CNN-pm2` model that `Unified` already loads for Cap 50. Conversely, standalone `CNN-pm2 -> PhysicsAFAS` (inside `System-1`) lacks `PCP-C3`'s analytical blur-matrix refinement and loses at Caps 25 & 15.

**Chosen mechanism (`UnifiedCNNReachJumpController`, zero retraining, zero new weights, zero new hyperparameters):**
- **Cap 50 (`total_budget >= 38`):** Identical unchanged `System-1` (`b2a1ae4`), guaranteeing `0` regressions on Cap 50.
- **Caps 25 & 15 (`total_budget < 38`):** Warm-start frozen `PCP-C3` (`vendor_pcp_c3_065f6f2.py`) with `Unified`'s already-loaded 3-frame `CNN-pm2` jump:
  1. Opening queue acquires `(0,0,0) -> (-2,0,0) -> (+2,0,0)` (the exact symmetric `(-2, 0, +2)` z-bracket `System-1` already uses; `3` frames total, `1` fewer than `PCP-C3`'s `4` opening probes whenever `f0.K < 8`).
  2. Each frame enters `PCP-C3`'s normal `_add()`, running exact `_evidence()` over the symmetric z-bracket to certify `self._reach(0..2)` before jumping.
  3. On completion of the 3-frame z-bracket, `cnn_predict_fn([img(-2,0,0), img(0,0,0), img(+2,0,0)], sim)` predicts a 3D offset `(dz, dx, dy)`, which is rounded and clipped strictly inside `PCP-C3`'s certified `self._reach(a)` (`[-2, +2]` on uncertified axes, avoiding uncertified OOB jumps) and appended to `self.queue` if unvisited.
  4. All `4` frames (`0, -2z, +2z, cnn_jump`) remain in `PCP-C3`'s blur-matrix model `_fit()` and `PhysicsAFAS`'s shared `prior` cache (`FROZEN_POLISH_CONFIG`: `full_then_polish`, `min_polish_rem=1`, `phys_max_excursion=6`), combining the neural 1-shot 3D jump (breaking astigmatic Z-saddles and cutting step count) with exact Fourier blur-matrix refinement and worst-axis `lambda_min` peak verification.

## 2. Exact Comparison (Equal Footing, Train-26 Only)

- **Split:** Strictly **Train-26** (`vol_01..vol_17`, `vol_32..vol_40`; `26` volumes across `5` acquisition sessions: `2026-03-29`, `2026-04-03`, `2026-08-24`, `2026-08-27`, `2026-10-31`; `15,140` lattice starts × `3` caps `{50, 25, 15}` = `45,420` episodes per arm). **`0` Test-14 volumes (`vol_18..vol_31`) opened.**
- **Control arm (`unified_baseline`):** Unchanged `UnifiedThreeRegimeController` (`final-325` @ `fa92cd8`), anchored with `0` differing episodes against committed `unified_3regime/logs/unified_3regime_episodes.csv.gz` across all `45,420` Train-26 episodes (`99.13 / 96.39 / 88.07%`, 3-cap `94.53%`, `15,009 / 14,593 / 13,334`).
- **Candidate arm (`unified_cnn_reachjump`):** `UnifiedCNNReachJumpController` (frozen `System-1` at Cap 50; `PCPCNNReachJumpController -> PhysicsAFAS` at Caps 25 & 15, using frozen `vendor_pcp_c3_065f6f2.py` SHA-256 `9727b78b92205df25e9c325e4dd2b0f5c64a02d71fc952ce96d5947a73f2e8ac`, frozen `jev_system1_loso.json.gz` SHA-256 `bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b`, and frozen `bundle/cnn_pm2_{sess}.fp16.onnx`).
- **Evaluator & Parity:** Unchanged `FastSim` (`frames_v1` + `pcp_phys_cache` + `pred_cnn_pm2.csv` + `ideac_dir`, `open_world_margin=2`) plus live un-memoized `SEMSimulator` parity (`--oob-cache-strict`, using live ONNX `cnn_pm2_{sess}.fp16.onnx` and `idea_c_enc_{sess}.fp16.onnx`) across `5` Train-26 volumes (`vol_01, vol_12, vol_14, vol_16, vol_39`) × `4` starts × `3` caps (`60` baseline + `60` candidate) plus up to `3` differing starts per volume and cap (`0` mismatches required) and `8/8` fail-loud `ValueError` checks.

## 3. Paired 95% Confidence Interval Method

1. **Primary (Train-26 5-fold session CV):** Unweighted mean across the `5` Train-26 acquisition sessions; `10,000`-resample session-stratified volume-cluster bootstrap (`random.Random(0)`), percentile 95% CI `[boots[250], boots[9749]]` rounded to 2 decimal places, per cap and 3-cap mean.
2. **Table-1 volume bootstrap (sensitivity):** Unweighted mean per-volume exact-rate difference across all `26` Train-26 volumes; `10,000`-resample paired volume bootstrap (`random.Random(0)`), percentile 95% CI `[means[250], means[9749]]`.
3. **Episode-level paired bootstrap:** Paired episode W/L/net and `10,000`-resample episode bootstrap 95% CI (`random.Random(0)`).

## 4. Pre-Registered Keep Bar (`KEEP` vs `DO NOT KEEP`, Train-26 `development`)

Verdict is **`KEEP`** (candidate passes Train-26 5-fold CV inside `Unified` and is eligible for README side-study listing / optional future Test-14 check) if and only if **all** gates pass simultaneously on unrounded raw metrics:

1. **Train-26 5-fold CV 3-cap gain:** CV5 3-cap mean diff `> 0.00 pts` **and** session-stratified CV5 95% CI lower bound `> 0.00 pts`.
2. **Train-26 pooled & 26-vol 3-cap gain:** Pooled 3-cap mean diff `> 0.00 pts` **and** 26-volume paired bootstrap 95% CI lower bound `> 0.00 pts`.
3. **Cap 50 exact parity:** `0` differing episodes at Cap 50 (`cap50_cand_vs_base_diffs == 0`).
4. **Max single-cap loss (`<= 0.10 pts`):** Both Cap 25 and Cap 15 have pooled diff `>= -0.10 pts` **and** CV5 diff `>= -0.10 pts`.
5. **Cross-session breadth:** At least `2` of `5` Train-26 acquisition sessions improve (`diff > 0.00 pts`) on 3-cap CV5, and no single acquisition session drops by more than `0.50 pts` on 3-cap CV5.
6. **Integrity, parity, and split isolation:** `0` anchor diffs vs committed `unified_3regime_episodes.csv.gz` across all `45,420` Train-26 episodes; `0` live un-memoized `SEMSimulator` mismatches; `8/8` fail-loud checks; `0` Test-14 volumes opened; `0` new `BLIND_LOOKS.md` rows; pure-stdlib replay + 1-byte tamper + fresh `git archive` replay verified.

If any gate fails, the verdict is **`DO NOT KEEP`**.
