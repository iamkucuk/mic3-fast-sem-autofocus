# Pre-Registration: `side-325-next5` — Out-of-Sample Check of Frozen Cap-25-Only `CNN-pm2` Reach-Clipped Warm-Start inside Submitted `Unified` (Test-14 & Full-40, `development`)

- **Branch:** `side-325-next5` (branched from `side-325-next4` @ `bca178f719fb5c5eab753c6c8f35ca6f211c7ae4`; anchor branches `final-325` @ `fa92cd880548f753266fe55064f2cd0ec3cca90c` and `fix-325-gate4` @ `7481b50b5c82368e2725015e5ea369f94f22ead7` untouched).
- **Evidence level:** **`development`** (Test-14 has 18 prior scorings across Track 3.25; Stage-2 `PhysicsAFAS` defaults were designed viewing all 40 volumes; `cnn_pm2` uses its existing frozen 7-fold LOSO ONNX weights with the same second-order stacking caveat as Table 1). No number from this study is called blind or held out.
- **Authorization & Ledger:** Single authorized Test-14 scoring (plus Full-40) of the exact frozen Cap-25-only 3-regime splice observed post-hoc in `side-325-next4` (`bca178f`), zero modifications or tuning on Test-14. Appends exactly one row (`#19`) to `BLIND_LOOKS.md` with date, method commit, result file, and full SHA-256. README side study only; does not change tonight's submission (`SUMMARY_2PAGE.md`, `VIDEO_SCRIPT_120S.md`, `FORM_BLURB.md`, `README.md`, and figures untouched).

## 1. Exact Comparison (Equal Footing, Frozen Candidate)

Both arms use the identical causal observation interface (`sim.image`, `sim.rel_pos`, `sim.steps_remaining`, `sim.done`), identical budgets (`50`, `25`, `15` frames), identical unchanged evaluator (`FastSim` over `frames_v1` + `pcp_phys_cache` + `pred_cnn_pm2.csv` + `ideac_dir`, `open_world_margin=2`), and identical Table-1 episodes:
- **Test-14:** `vol_18..vol_31` (`14` volumes, `10,206` lattice starts × `3` caps = `30,618` episodes per arm).
- **Full-40:** `vol_01..vol_40` (`40` volumes, `25,346` lattice starts × `3` caps = `76,038` episodes per arm).

| Arm | Implementation (Frozen) | Pinned SHA-256 |
|---|---|---|
| Control (`unified_baseline`) | Unchanged submitted Table-1 `UnifiedThreeRegimeController` (`final-325` @ `fa92cd8`): `total_budget >= 38` -> `System-1` (`b2a1ae4`), `< 38` -> `PCP-C3 -> PhysicsAFAS`. Must reproduce committed `unified_3regime/logs/unified_3regime_episodes.csv.gz` with `0` diffs across all `76,038` episodes. | `unified_3regime_episodes.csv.gz`: `ade831e272138c16134e942e8c7955ce1fd5ce89ffa14da0c79039508e8e82b0`<br>`jev_system1_loso.json.gz`: `bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b`<br>`vendor_pcp_c3_065f6f2.py`: `9727b78b92205df25e9c325e4dd2b0f5c64a02d71fc952ce96d5947a73f2e8ac` |
| Candidate (`unified_cnn_reachjump_cap25`) | Exact frozen Cap-25-only 3-regime controller (`UnifiedCNNReachJumpCap25Controller`) reading ONLY `total_budget = sim.steps + sim.steps_remaining` at episode start:<br>- `total_budget >= 38` (Cap 50): unchanged `System-1` (`b2a1ae4`).<br>- `20 <= total_budget < 38` (Cap 25): verbatim frozen `PCPPolishCNNReachJumpController` imported from `side_325_next4/unified_cnn_reachjump.py` (symmetric `(-2,0,+2)` z-bracket -> `CNN-pm2` jump clipped strictly inside `PCP-C3`'s certified `_reach(a)` -> `PCP-C3` -> `PhysicsAFAS`; zero edits).<br>- `total_budget < 20` (Cap 15): unchanged `PCPPolishEscapeController(escape=None)` (`PCP-C3 -> PhysicsAFAS`). | `side_325_next4/unified_cnn_reachjump.py`: `d0be5fd2e300dab161db345a57efe521bf5fae95b6f2b217efba47492ddbfafc` |

- **Anchor Baseline Reference (`unified_3regime/logs/unified_3regime_episodes.csv.gz`):**
  - Test-14 (`10,206` starts): Cap 50 `97.06%` (`9,906`), Cap 25 `92.55%` (`9,446`), Cap 15 `79.39%` (`8,103`), 3-cap mean `89.67%` (`27,455 / 30,618`).
  - Full-40 (`25,346` starts): Cap 50 `98.30%` (`24,915`), Cap 25 `94.84%` (`24,039`), Cap 15 `84.58%` (`21,437`), 3-cap mean `92.57%` (`70,391 / 76,038`).

## 2. Paired 95% Confidence Interval Method (Table-1 Match)

Matches `spikes/3.25-sem-fastgym/unified_3regime/replay_unified_3regime.py:158-165`:
1. For a given split (`k = 14` for Test-14; `k = 40` for Full-40) and budget (`cap = 50`, `cap = 25`, `cap = 15`, or `3-cap mean`), compute per-volume exact-rate difference `d_v = 100 * (ok_cand(v) - ok_base(v)) / n(v)` in percentage points.
2. Draw `10,000` paired volume bootstrap resamples with `random.Random(0)` (`rng.randrange(k)`), sort resample means, and report percentile 95% CI `[means[250], means[9749]]` rounded to 2 decimal places, alongside unweighted mean, volume W/T/L counts, pooled delta, episode W/L & paired Wald 95% CI, and `10,000`-resample 7-day acquisition-date cluster bootstrap on Full-40.

## 3. Pre-Registered Keep Bar (`KEEP` vs `DO NOT KEEP`)

Verdict is **`KEEP`** (eligible for README listing as a side study) if and only if **all** of the following gates pass simultaneously on unrounded raw metrics:

1. **Test-14 Cap 25 gain with CI above 0:** Test-14 Cap 25 pooled diff `> 0.00 pts` **and** 14-volume paired bootstrap 95% CI lower bound `> 0.00 pts`.
2. **No loss at Caps 50 and 15:** Exact `0` differing episodes between candidate and baseline at Cap 50 (`cap50_diffs == 0`) **and** exact `0` differing episodes at Cap 15 (`cap15_diffs == 0`) across all `40` volumes (implying `0.00 pts` loss on both Test-14 and Full-40).
3. **Full-40 Cap 25 & 3-cap gain with CI above 0:** Full-40 Cap 25 pooled diff `> 0.00 pts`, Full-40 Cap 25 40-volume bootstrap 95% CI lower bound `> 0.00 pts`, and Full-40 3-cap mean 40-volume bootstrap 95% CI lower bound `> 0.00 pts`.
4. **Anchor parity:** `0` differing episodes between re-executed `unified_baseline` and committed `unified_3regime/logs/unified_3regime_episodes.csv.gz` across all `76,038` episodes (`50 / 25 / 15`).
5. **Live un-memoized `SEMSimulator` + real fp16 ONNX parity:** `0` mismatches across all `14` Test-14 + `4` Train-26 (`vol_01, vol_12, vol_16, vol_39`) volumes × `4` sampled starts × `3` caps for both arms (`216` baseline + `216` candidate) plus up to `3` Cap-25 differing starts per volume (`--oob-cache-strict`).
6. **Fail-loud, replay, and ledger integrity:** `8/8` fail-loud `ValueError` checks (`all_zero`, `constant_128`, `nan_frame`, `undersized (8,8)` on both `pcp.describe` and `compute_physics_metrics`), `BLIND_LOOKS.md` row `#19` committed with full SHA-256, and pure-stdlib replay + 1-byte tamper + fresh `git archive` replay verified.

If any gate fails, the verdict is **`DO NOT KEEP`**.
