> **Evidence level** (all numbers below are **development**, not blind: Test-14 has 19 recorded looks in `BLIND_LOOKS.md` (last look 2026-12-17 19:47 CET), `PhysicsAFAS` thresholds were chosen on all 40 volumes [`controller.py:5-7`], and 7-fold LOSO trains across Test-14's two days).

# Unified 3-regime controller and zero-weight escape probe (Challenge 3.25)

**Read first.** The Test-14 (not blind) numbers of both arms used here were already on record (README, `../pcp_fusion/RESULTS.md`) before this track started. The per-cap arm choice below is made mechanically from Train-26 counts only, so Test-14 is a **development** split, not blind. The other inherited caveats are listed in [Disclosures](#disclosures).

## 1. Result (development)

Exact-optimum success at step caps 50 / 25 / 15. Test-14 = `vol_18..vol_31`, 10,206 starts (development, not blind — excluded from hand-off tuning only). Full-40 = all 25,346 starts.

| Controller (all numbers: **development**) | Test-14 | Full-40 |
|---|---|---|
| **Unified 3-regime (this track)** | **97.06 / 92.55 / 79.39%** (9,906 / 9,446 / 8,103) | **98.30 / 94.84 / 84.58%** (24,915 / 24,039 / 21,437) |
| RegimeFusion (hand-set switch at < 20 steps) | 97.06 / 92.13 / 75.22% | 98.30 / 93.00 / 82.89% |
| System-1 typed head (b2a1ae4) | 97.06 / 92.13 / 66.19% | 98.30 / 93.00 / 72.31% |
| PCP-C3 → PhysicsAFAS polish (0 neural weights) | 94.54 / 92.55 / 79.39% | 96.14 / 94.84 / 84.58% |
| Polish + escape probe `ring_r3_xy_ee` (0 neural weights) | 94.57 / 92.55 / 79.39% | 96.43 / 94.84 / 84.58% |

- **Unified 3-regime** is one controller. Before its first move it reads `steps + steps_remaining` (the total step budget). Below 38 it runs the polish arm; at 38 or more it runs System-1.
- On Test-14 it gains 43 cap-25 successes and 426 cap-15 successes over RegimeFusion, and loses none at cap 50.
- Interior starts (start focus at least 2 steps inside the grid; Test-14 5,670, Full-40 13,730): unified 97.92 / 93.92 / 85.78% and 98.71 / 95.64 / 87.25%.

Paired volume bootstrap (10,000 resamples of volumes, seed 0). Each value is the mean over volumes of the per-volume exact-rate difference, in points. The 95% interval must stay above 0 to count as better.

| Comparison | Cap | Test-14 (14 volumes) | Full-40 (40 volumes) |
|---|---|---|---|
| Unified − RegimeFusion | 25 | +0.42 (−1.51 to +2.54), not shown better | +1.67 (+0.25 to +3.42), better |
| Unified − RegimeFusion | 15 | +4.17 (+0.00 to +12.48), not shown better | +1.46 (+0.00 to +4.38), not shown better |
| Unified − System-1 | 15 | +13.21 (+3.95 to +22.11), better | +11.43 (+7.10 to +16.09), better |
| Unified − polish | 50 | +2.52 (+0.09 to +6.34), better | +1.39 (+0.00 to +3.21), not shown better |
| Escape − polish | 50 | +0.03 (+0.00 to +0.08), not shown better | +0.26 (+0.00 to +0.75), not shown better |

The Test-14 cap-15 gain over RegimeFusion is the same 426 episodes as the existing polish gain, and 424 of them come from vol_25 (see [Disclosures](#disclosures)).

## 2. How the per-cap arm was chosen (Train-26 only)

Script `select_switch_train26.py` (standard library only) reads two committed parent episode logs. It drops Test-14 rows while reading, before it counts anything.

| Cap | Polish successes | System-1 successes | Chosen | Margin |
|---|---|---|---|---|
| 15 | 13,334 / 15,140 | 11,573 / 15,140 | polish | 1,761 |
| 25 | 14,593 / 15,140 | 14,169 / 15,140 | polish | 424 |
| 50 | 14,718 / 15,140 | 15,009 / 15,140 | System-1 | 291 |

- **The rule:** for each cap, serve the arm with more Train-26 successes. It was written before the script read the counts. The counts themselves were visible in the committed logs.
- **The cut value 38 is not chosen from data.** No cap between 25 and 50 is evaluated, so every cut from 26 to 50 gives the same choice. The controller reuses System-1's own existing `total_budget >= 38` cap-bucket boundary unchanged.
- **The cap-50 choice depends on one volume.** Leaving out vol_14 flips cap 50 to polish (13,711 vs 13,694 successes). vol_14 holds 324 of polish's 422 Train-26 cap-50 misses (287 of them leave the area, 37 stop at a wrong setting). Leaving out any other single volume changes no cap's choice (`logs/train26_switch_selection.json`).

- **With the escape arm in place of polish**, the same rule still picks System-1 at cap 50 (14,790 vs 15,009 Train-26 successes).

## 3. Zero-weight local-trap escape probe

**Protocol.** The protocol was committed in `escape_prereg.json` (commit 06da9c7) before any run. The Train-26 tuning log was committed (ed1aff4) before any Test-14 run of an escape candidate. Between those two commits the tuning script changed only by an optional scratch-dump argument. Two earlier launches of the tuning script stopped on file errors (a missing parent log in the remote copy, then a missing output folder) before printing any result.

- **Trigger:** PhysicsAFAS polish has converged and at least 15 steps remain. At most one escape per episode.
- **Move:** probe the axis points at radius r around the sharpest frame. Each point is clipped to the box spanned by frames already acquired in the episode, so a probe cannot leave the open area. Then rerun PhysicsAFAS with all frames as prior, and stop on the sharpest frame seen.
- **Inputs:** the PhysicsAFAS sharpness score (fine-scale structure-tensor λmin), episode-relative positions and the step counter. It uses no neural weights and no privileged inputs.
- **Astigmatism signal not used:** the escape uses the sharpness score only. A trigger gated on beam ellipticity was not tested. (At the four Train-26 trap positions ellipticity is higher than at the optimum: vol_16 0.120 vs 0.107, vol_15 0.107 vs 0.031, vol_32 0.051 vs 0.026, vol_14 0.036 vs 0.006.) It was not added after the Test-14 run, because a design made after seeing Test-14 would not be Train-26-only.

**Train-26 tuning** (`tune_escape_train26.py`, 15,140 starts per cap). The escape-off candidate reproduces all 45,420 committed Train-26 polish rows with 0 differences.

| Candidate | Cap-50 successes | Extra over off | Hit→miss | Passes gate |
|---|---|---|---|---|
| off (frozen polish) | 14,718 | — | — | — |
| ring r=2, axes z,x,y | 14,785 | +67 | 0 | yes |
| ring r=3, axes z,x,y | 14,786 | +68 | 0 | yes |
| ring r=4, axes z,x,y | 14,786 | +68 | 0 | yes |
| **ring r=3, stigmator axes x,y (`ring_r3_xy_ee`)** | **14,790** | **+72** | **0** | **yes, selected** |
| ring r=3, axes z,x,y, no early exit | 14,782 | +64 | 0 | yes |

At caps 25 and 15 the escape never fired on any Train-26 start, so every cap-25 and cap-15 episode is unchanged.

**Test-14, one run after the freeze (development, not blind):** cap 50 rose from 9,649 to 9,652 (+3: vol_21 +2, vol_23 +1). Caps 25 and 15 did not change, and 0 episodes went from hit to miss. Full-40 cap 50 rose from 24,367 to 24,442 (+75).

**What it means**
- The escape passed its pre-registered gate with 0 success regressions, at a step cost. It fired on 14,712 of 15,140 Train-26 and 9,854 of 10,206 Test-14 cap-50 episodes, and only 80 of those 24,566 firings found a sharper frame. Cap-50 acquisitions rose by 1.77 per episode on Train-26 (308,462 to 335,325) and 2.10 on Test-14 (230,843 to 252,261).
- Its gain does not transfer: 71 of the 72 Train-26 gains are on vol_16, and it rescues 3 of 557 Test-14 cap-50 misses.
- The escape did not rescue the main Test-14 traps (vol_21 at (−1,−4,1) and (−2,−3,1), vol_24 at (4,0,0)). Why was not analysed.
- Leaving vol_16 out changes the best candidate (to `ring_r3_zxy_ee`), so the radius and axis choice rests on one volume.
- On all 40 volumes the escape fires 0 times at caps 25 and 15. The unified controller sends cap 50 to System-1. Adding the escape to the unified controller would therefore change no episode, and it is not added.

## 4. Verification

| Check | Result |
|---|---|
| Unified table run (76,038 episodes, one controller object, `FastSim`) vs parent logs: cap 50 vs System-1, caps 25 / 15 vs polish | 0 differing episodes at each cap |
| Escape run, episodes where the escape did not fire vs polish log | 0 differing |
| Live un-memoized `SEMSimulator` on raw uint8 micrographs (live FFT, OpenCV, CPU ONNX): unified, 14 Test-14 + 4 Train-26 volumes × 4 starts × 3 caps | 0 of 216 mismatches |
| Live un-memoized, escape: same starts + up to 3 escape-firing starts per volume and cap | 0 of 270 mismatches; 123 of the 270 fired the escape |
| `replay_unified_3regime.py --replay` under `env -i /usr/bin/python3` | exit 0, about 6 s CPU |
| Tamper test: one byte flipped in each of the 20 SHA-256-checked files, one copy each | exit 1 in 20 of 20 |

- **Live CPU time per acquisition (logged, one thread):** unified 18.4 ms (includes the System-1 neural branch at cap 50); escape controller 10.3 ms.
- **Two feature caches:** the unified table run takes PhysicsAFAS features from the frame cache used by System-1. The parent polish log used a separate PCP/physics cache. The two caches differ by up to 0.0055 in a feature value, yet no decision changed in the 50,692 polish-branch episodes.

**What the replay covers.** It checks the hashes of:
- this track's code, pre-registration and logs;
- the three parent episode logs (`../logs/jev_episodes.csv.gz`, `../pcp_fusion/logs/pcp_polish_episodes.csv.gz`, `../pcp_fusion/logs/regime_fusion_episodes.csv.gz`), plus `../logs/volumes_meta.csv` and `../pcp_fusion/logs/train26_handoff_tuning.json`;
- the frozen code: `../controller.py`, `../jev_system1.py`, `../pcp_fusion/controllers.py`, `../pcp_fusion/vendor_pcp_c3_065f6f2.py` and `../models/jev_system1_loso.json.gz`.

It then re-derives the Train-26 selection and the escape gate, and recomputes every table and interval above. The live check and the CPU times are logged values in `logs/eval_unified_3regime.json`; the replay does not re-run them.

## Disclosures

- **Test-14 numbers are development, not blind.** Both arms' Test-14 results were public before this track (15 looks total across the project). The routing target was stated from them when the task was set. The per-cap choice is a mechanical Train-26 rule, so Test-14 is not blind.
- **PhysicsAFAS design.** PhysicsAFAS (the polish stage, and inside System-1) was designed while viewing all 40 volumes (`controller.py:5-7`, not blind). Test-14 was excluded from hand-off tuning only.
- **vol_25 concentration (inherited).** 424 of the 426 Test-14 cap-15 successes that polish adds over PCP-C3 come from vol_25. Holding vol_25 at plain PCP-C3, the Test-14 cap-15 intervals against the neural baselines span 0 (`../pcp_fusion/RESULTS.md` §2b).
- **vol_14 decides cap 50.** Without vol_14, Train-26 would send cap 50 to polish.
- **The cut value 38** is a convention reused from System-1, not selected.
- **The escape designer saw Test-14 trap coordinates.** Those coordinates are listed in `../pcp_fusion/RESULTS.md` §4b. The escape was kept to a 5-candidate family fixed in advance; its Test-14 gain is +3 episodes.
- **Scope.** One instrument (Hitachi SU7000), recorded volumes only; nothing ran on a live microscope.

## Reproduce

```bash
cd spikes/3.25-sem-fastgym/unified_3regime
env -i /usr/bin/python3 replay_unified_3regime.py --replay      # offline check, standard library only
/usr/bin/python3 select_switch_train26.py                         # Train-26 arm selection, standard library only
python3 run_headline_live.py --self-test                          # verify all 7 committed fold bundles (~1.3 s, no dataset)

# Live headline run via unmodified sem_fastgym.evaluate_controller (zero derived caches required):
python3 run_headline_live.py --data-root $DATA --semfg-root $REPO --volumes vol_01 --caps 50 25 15 --compare-log

# Regenerate derived caches (280.5 MB total; not committed) from the Zenodo dataset + committed ONNX weights:
python3 build_headline_caches.py --data-root $DATA --semfg-root $REPO --out-dir $CACHE_DIR --workers 8

# Full table runs using the regenerated caches (NumPy, OpenCV, onnxruntime, upstream sem_fastgym; CPU only):
python3 tune_escape_train26.py --pcp-cache $CACHE_DIR/pcp_phys_cache --workers 8
python3 eval_unified_3regime.py --data-root $DATA --semfg-root $REPO --frames-v1 $CACHE_DIR/frames_v1 \
  --ideac-dir $CACHE_DIR/ideac --cnn-pred $CACHE_DIR/pred_cnn_pm2.csv --pcp-cache $CACHE_DIR/pcp_phys_cache --oob-cache $OOB_CACHE --workers 8
```

All 7 `../bundle_ideac/pair_head_<session>.npz` files (1.76 MB total, bit-identical to committed `idea_c_head_<session>.fp16.onnx`) are committed. `build_headline_caches.py` regenerates `pair_head_<session>.npz` (0.36 s), `frames_v1`, `pcp_phys_cache`, `emb_cache`, and `pred_cnn_pm2.csv` (measured on CPU: 91.5 s for `vol_01` [1,331 points] on 1 thread; ~12 min estimated for all 40 volumes / 78,978 points on 8 workers).

## Files

| File | What it is |
|---|---|
| `controllers_u3.py` | `UnifiedThreeRegimeController`, `PCPPolishEscapeController`, and the stop-holding sim proxy |
| `build_headline_caches.py` | Regenerates `pair_head_<session>.npz` (from committed ONNX), `frames_v1`, `pcp_phys_cache`, `emb_cache`, and `pred_cnn_pm2.csv` |
| `run_headline_live.py` | Runs `UnifiedThreeRegimeController` live via unmodified `sem_fastgym.evaluate_controller` with zero derived caches |
| `select_switch_train26.py` | Train-26-only per-cap arm selection (standard library) |
| `escape_prereg.json` | Escape candidates, gate and selection rule, committed before tuning |
| `tune_escape_train26.py` | Train-26-only escape tuning; asserts no Test-14 file is loaded |
| `eval_unified_3regime.py` | Full-40 table runs, parity with the parent logs, live un-memoized checks |
| `replay_unified_3regime.py` | Offline SHA-256-checked replay of everything above |
| `logs/train26_switch_selection.json` | Selection counts and leave-one-volume-out flips |
| `logs/train26_escape_tuning.json` | Per-candidate Train-26 counts, flips, gates, decision |
| `logs/unified_3regime_episodes.csv.gz` | 76,038 unified episodes |
| `logs/escape_ring_r3_xy_ee_episodes.csv.gz` | 76,038 escape-controller episodes |
| `logs/eval_unified_3regime.json` | Parity counts, live verification, CPU times |
