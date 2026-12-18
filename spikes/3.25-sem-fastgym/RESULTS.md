> **Disclosed open limits & superseded-headline note:** This file is the Day-1/Wave-4 historical spike report (all numbers are **development**, not blind); the current track headline (including `PCP-C3 -> PhysicsAFAS polish`, out-of-sample `RL+RTB`, `DeepFocus5`, and the disclosed lag side study) is in the root [`../../README.md`](../../README.md) and [`submission_pack/SUMMARY_2PAGE.md`](submission_pack/SUMMARY_2PAGE.md). Open limits: (1) `PhysicsAFAS` thresholds and structure were chosen on all 40 volumes (`controller.py:5-7`), not fully blind. (2) The RL row in this file (`0.8782 / 0.8138 / 0.5195`) uses upstream's in-sample `all40` checkpoint (see root README for out-of-sample `78.89%` Test-14 / `76.27%` F40). (3) All 40 volumes were scored across multiple Waves here (see [`../../BLIND_LOOKS.md`](../../BLIND_LOOKS.md), which records why these numbers are not blind); single Hitachi SU7000, DAC ticks only (no µm/mA), unmodeled charging/contamination.

# Challenge 3.25 SEM-FASTGym: results (Day-1 rigor + Wave 3 closest-SOTA + pre-kickoff kill-tests + Wave 4 unified controller)

**Headline (leave-session-out (development) by acquisition session; Wave 4, 2026-12-15):** one controller, whose configuration is chosen for each step cap by leave-session-out selection from a single pool of 61 candidates, reaches **0.9830 / 0.9084 / 0.7229 exact-optimum success** at step caps 50 / 25 / 15 over all 25,346 recorded start points. The pool holds the 40 bounded-jump candidates of commit `979b1fe` (coarse-jump CNN → PhysicsAFAS search → CNN re-check and restart, first jump limited to 2–4 grid steps per axis) and the 21 Idea C candidates of commit `028c3f8` (a C4-symmetric pair network that turns every acquired frame into a vote for the optimum → PhysicsAFAS). For each left-out session the candidate with the most exact successes on the other 6 sessions is used; the left-out session never takes part in its own choice (§13, replay §14).

- **Cap 50:** the bounded-jump CNN is picked in all 7 folds, so the result equals `979b1fe` (0.9830).
- **Cap 15:** Idea C is picked in all 7 folds (3 close variants). 0.7229 is +4.35 points of per-volume success above `66c8736` (95% interval +1.76 to +6.81) and +1.76 above `979b1fe` (interval −0.48 to +3.91, spans 0, so not shown to be better).
- **Cap 25: the unified choice is worse than either part alone.** 0.9084, against 0.9238 for `979b1fe` and 0.9154 for Idea C alone. The difference to `979b1fe` is −1.23 points (interval −3.55 to +0.56, spans 0). The 7 folds pick 4 different candidates; in 2 sessions (2026-08-27, 2026-10-08) the candidate that won on the other 6 sessions did worse on the left-out one (§13). The pool and tie rule were fixed before this number was seen, and it is reported as it came out.

Only strict leave-session-out numbers are quoted here. The Idea C figures 0.9311 (cap 25), 0.9685 (cap 50) and 0.7241 (cap 15) in the first version of `GPU_SOTA_RESULTS.md` were one configuration picked on all 40 volumes (in-sample); that file now carries a correction.

**Against the closest published methods, on the same 7-fold leave-session-out split and episode rules** (§10, §13; every row printed by replay §14a):

| Method (all 25,346 starts) | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| MAPFoSt (Binding, Mikula & Denk 2013), upstream baseline design, calibrated on the other 6 sessions | 0.0418 | 0.0418 | 0.0418 |
| MAPFoSt + the same return-to-best wrapper | 0.1858 | 0.1858 | 0.1494 |
| BEACON GP-BO (Pattison et al. 2025), upstream baseline, settings chosen on the other 6 sessions | 0.2262 | 0.1221 | 0.0314 |
| BEACON + return-to-best on our focus score (its best variant) | 0.2432 | 0.1382 | 0.0359 |
| Iterated pure CNN, DeepFocus-style (our 7 left-out CNNs, no PhysicsAFAS), best of 8 variants chosen on the other sessions | 0.3219 | 0.3080 | 0.2413 |
| RL policy (upstream, trained on all 40 volumes) + return-to-best wrapper | 0.8782 | 0.8138 | 0.5195 |
| PhysicsAFAS alone, thresholds chosen leave-session-out | 0.9047 | 0.8754 | 0.5740 |
| Ours as of `66c8736`: left-out CNN → PhysicsAFAS → CNN re-check and restart (10 candidates) | 0.9739 | 0.9233 | 0.6827 |
| `979b1fe`: same, start-time CNN jump limited to 2–4 steps per axis (40 candidates) | 0.9830 | 0.9238 | 0.7003 |
| `028c3f8`: Idea C pair network → PhysicsAFAS (21 candidates) | 0.9667 | 0.9154 | 0.7229 |
| **Unified controller: one leave-session-out choice over all 61 candidates (the headline)** | **0.9830** | **0.9084** | **0.7229** |

The paired bootstrap over the 40 volumes puts the unified controller above MAPFoSt, BEACON, our CNNs iterated alone (DeepFocus-style loop, not DeepFocus's own network) and RL + return-to-best at every cap, on all 4 start sets (all 95% intervals above 0; replay §14d). Against PhysicsAFAS alone it is better at caps 50 and 15; at cap 25 the interval spans 0 on all starts (+2.47, −0.11 to +5.06) and on interior starts. On the 13,730 interior starts, where every start-time CNN frame is a real micrograph, it reaches 0.9871 / 0.9168 / 0.7326. The CNNs iterated without PhysicsAFAS reach at most 0.32: the PhysicsAFAS search is what turns a coarse estimate into exact focus.

**DeepFocus:** a purpose-trained 5-crop DeepFocus baseline (`colab_train_deepfocus5.py`) is being run on a Colab A100 (reported running on 2026-12-15; its first run stopped when the VM was reclaimed at fold 5 of 7). No DeepFocus result is committed, so this file makes no claim of beating DeepFocus.

Every headline success rate, bootstrap interval, leave-session-out choice and validation count below is recomputed by `python3 spikes/3.25-sem-fastgym/replay.py --replay` from `logs/` (standard library only; about 2–9 s of CPU, no dataset download), except where explicitly noted as recorded or from an independent read-only verification re-run. `python spikes/3.25-sem-fastgym/live_demo.py` runs the `979b1fe` bounded-jump controller itself on real micrographs with the committed FP16 CNN bundle (§10e); it does not run Idea C (§13). Some numbers are only recorded or reported from independent read-only verification re-runs, not recomputed by `replay.py`: the stigmator map (`logs/pd_loso_fit.json`), CNN ONNX parity and training times (`logs/cnn_colab_run.json`, `logs/onnx_bundle.json`), the MAPFoSt calibrations (`logs/mapfost_calibration.json`), the kill-test A2 and B results (`logs/failure_anatomy.json`, from `failure_anatomy.py`), the B1/B2 image-registration and live-simulator logs printed verbatim in replay §15–§16 (`logs/seam_forensics.json`, `logs/seam_b2_ablation.json`), the 34 px crop-margin split sensitivity figures (`+0.393` / `−0.040`, §14c) and same-session shuffle sensitivity figures (`+55` to `+57`, §15c) from independent read-only verification re-runs, and the feature-cache timing (§7, H6). The Day-0 write-up this file replaces is in this branch's git history (commit `1fb9a35`); a fresh one-commit public history (§11) will not contain it.

**Read these caveats first:**
- PhysicsAFAS's *structure* was designed while looking at all 40 volumes: the score, the three escape moves, and which thresholds exist. Leave-session-out selection re-chooses only threshold *values*. It is not a blind or held-out design.
- Most results run on a table-driven copy of the simulator (`fastsim.py`) for speed. On the real `SEMSimulator` it matched every episode in 47,360 checked without the CNN (outcome, step count and final position), including the leave-session-out physics thresholds. Live checks of the CNN paths (all 3 composites in the `66c8736` headline) gave 10 differences in 6,400 episodes, all at rounding-boundary starts: the CNN outputs 2.4998 on the Colab GPU vs 2.5000005 on the local CPU (details in §6). The 4 bounded-jump configurations of the current headline added 2,560 live episodes with 2 differences, both at that same vol_15 start (§12a). The CNN tables use the Colab GPU outputs.
- **MAPFoSt is weak here because of the calibration upstream's baseline uses, not because its estimate is noise.** Within a volume its defocus estimate tracks the true offset (median correlation 0.88 over the 40 volumes, pair spacing 2 grid steps), but the scale differs about 4× between volumes (slope 0.85 to 3.93), and upstream's design fits one affine calibration pooled over all training volumes. A calibration per session or per volume would need calibration frames from the left-out session; we did not add such a step. Upstream ships no MAPFoSt result numbers, so this port is checked against the real simulator (0 differences in 2,560 live episodes, §6) but not against the challenge authors' own MAPFoSt results.
- **The pure-CNN baseline uses our CNNs, not DeepFocus's own network or training recipe.** Our CNNs were trained as one-shot coarse jumps on a single 320 px centre crop; upstream's DeepFocus re-implementation (`baselines/deepfocus_style.py`) averages 5 crops per prediction (`N_CONSENSUS = 5`) and trains its own network for this loop. A purpose-built DeepFocus network would likely do better than 0.32; its training (`colab_train_deepfocus5.py`) is running on a Colab A100 and no result is committed yet.
- The CNN outputs at points outside the recorded lattice (needed when the iterated CNN or the restart queries a margin point) come from the local CPU run of the same ONNX files; lattice starts use the Colab GPU outputs (§6).
- The CNN alone is a weak estimator: 67% of its jumps land more than 2 grid steps from the optimum. It helps because it cuts the mean remaining distance from 6.56 to 3.64 grid steps (L1, averaged over all 25,346 starts), and PhysicsAFAS then finishes the search (§5).
- **Clock audit & B2 ablation (§14–§15):** 27 of 40 volumes (`vol_14–40`) were recorded shell-by-shell outward, creating recording-time drift seams at shell boundaries. Removing inter-frame drift shifts with zero-blur integer phase registration changes residual L1 on shifts ≥ 10 px (`n=73`) by `+0.452` (`+0.137 to +0.767`) for the 3-frame stacked CNN (`cnn_pm2`, consistent with partial clock reading; within the 34 px crop margin `n=61`: `+0.393`, start-bootstrap `+0.033 to +0.738`, volume-bootstrap `−0.021 to +0.943`) vs `−0.110` (`−0.247 to +0.027`) for Idea C, and on shifts ≥ 15 px (`n=37`) by `+0.297` (`−0.162 to +0.757`) for `cnn_pm2` vs `−0.243` (`−0.460 to −0.054`) for Idea C — where 8 of Idea C's 9 steps of improvement come from 12 rows exceeding the 34 px crop margin (35–72 px, where `BORDER_REFLECT_101` mirrored pixels enter the 320 px crop) while the 25 within-margin rows change by `−0.040` (`−0.240 to +0.160`), showing no measurable loss for Idea C when shift is removed. The B2 seam-aware restart (§15) is a **labelled ablation only** (does not replace the `ee85bc8` headline): its mechanism was designed on all 40 volumes, it reads recording order indirectly through drift shifts, it missed the pre-registered ≤ 5.00% successful-stop trigger bar at 5.28% due to `vol_14`, and it fails strict 7-fold LOSO bars 1–2 because the thin `2026-10-08` fold picks `k=2` instead of `k=3`.

## 1. Benchmark rules, checked in the upstream code (pinned commit `95d5048c8623050ba747a8a16940952c23c87350`)

| Question | Answer (from `sem_fastgym/simulator.py`) |
|---|---|
| What does a step cost? | **1 step per acquisition, whatever the distance.** `move_to(rz, rx, ry)` calls `step(dz, dx, dy)` once, and `step` adds 1 to `_steps` for any `(dz, dx, dy)`. A jump of L1 = 9 on all three axes costs 1, the same as a unit move. |
| The start frame | Counts as step 1, so a cap of N allows N − 1 moves. |
| Budget end | A move requested when `steps >= max_steps` ends the episode as `truncated` without moving. |
| Out of bounds (OOB) | A target beyond the recorded half-extent + 2 on any axis ends the episode as `left_area`. Points within that 2-step margin are synthesised from the fitted Gaussian beam model. |
| Success | `stop()` at offset (0, 0, 0) exactly. |
| What a controller can read | Episode-relative position, the image, `steps_remaining`, `done`. Nothing about grid size, volume or optimum. |

Because moves of any length cost the same, tables report both **Steps** (acquisitions) and **Path L1** (unit lattice moves travelled). PhysicsAFAS and the CNN jump use long moves (Path L1 about 33–42 at cap 50); RL moves at most 2 units per action (Path L1 about 25).

## 2. Fair comparison, all 25,346 starts (audit findings H1, H2, H3)

Cells in **bold** are the best value in their column at that cap. "Exact" is weighted by episode. "Macro" is the mean of the 40 per-volume rates.

| Method | Cap 50 exact | Cap 25 exact | Cap 15 exact | Cap 15 macro | Cap 15 trunc | Cap 15 OOB |
|---|---:|---:|---:|---:|---:|---:|
| RL ONNX, Day-0 loop (runs until the budget ends) | 0.8634 | 0.7080 | 0.1950 | 0.2226 | 0.775 | 0.010 |
| RL ONNX, upstream `run_rl_pipeline` loop | 0.8708 | 0.7459 | 0.3294 | 0.3564 | **0.000** | 0.010 |
| RL ONNX + reserve-1 / return-to-best wrapper | 0.8782 | 0.8138 | 0.5195 | 0.5598 | **0.000** | 0.010 |
| Quad line search (polar_total), classical | 0.7843 | 0.7492 | 0.4064 | 0.4159 | **0.000** | 0.014 |
| PhysicsAFAS, Day-0 thresholds (designed on all 40) | 0.8833 | 0.8365 | 0.5114 | 0.5737 | **0.000** | 0.002 |
| PhysicsAFAS, thresholds chosen leave-session-out | 0.9047 | 0.8754 | 0.5740 | 0.6304 | **0.000** | **0.000** |
| Phase diversity (3 frames) → PhysicsAFAS (Day-0 thresholds) | 0.8992 | 0.8545 | 0.5193 | 0.5781 | **0.000** | 0.007 |
| LOSO CNN, 2 frames → PhysicsAFAS (Day-0 thresholds) | 0.9245 | 0.9027 | 0.6775 | 0.7173 | **0.000** | 0.012 |
| LOSO CNN, 3 frames → PhysicsAFAS (Day-0 thresholds) | 0.9394 | 0.9149 | **0.6827** | **0.7190** | **0.000** | 0.010 |
| LOSO CNN, 3 frames → PhysicsAFAS, threshold set chosen leave-session-out | 0.9476 | 0.9219 | **0.6827** | **0.7190** | **0.000** | 0.010 |
| Same + CNN re-check and restart (H4), threshold set or gate chosen leave-session-out (Day-1) | 0.9674 | 0.9219 | **0.6827** | **0.7190** | **0.000** | 0.010 |
| Same, with the restart also offered at `max_excursion = 3` (Wave 3, `66c8736`; 10 candidates chosen leave-session-out) | 0.9739 | 0.9233 | 0.6827 | 0.7190 | **0.000** | 0.010 |
| **Same 10, plus each with the start-time jump limited to 2, 3 or 4 steps (kill-test A1; 40 candidates chosen leave-session-out, §12)** | **0.9830** | **0.9238** | **0.7003** | **0.7449** | **0.000** | 0.008 |

Where others win (H3; full columns in replay §2):
- **Acquisitions used.** At cap 50 the Wave-3 restart row uses 28.67 acquisitions on average (Day-1 restart row 28.73), against 19.78 without the restart and 20.26 for PhysicsAFAS with leave-session-out thresholds. At cap 25 it uses 22.07 against 19.26. It spends spare budget to buy success.
- **Distance when a run fails.** When the Wave-3 restart row (`66c8736`) fails at cap 50, it stops 7.61 grid steps from the optimum on average (6.85 without the restart: the restart fixes the nearer failures). RL with return-to-best stops 5.00 away, quad line search 3.72. A stop-confidence flag for these failures is in §10d.
- **Ending within 1 step.** At cap 15, the Wave-3 restart row ends within 1 step of the optimum on 0.7819 of starts. The same CNN with `max_excursion = 3` ends within 1 step more often (0.7910) but is exactly right less often (0.6156).
- **Out of bounds.** OOB is lowest for PhysicsAFAS with leave-session-out thresholds (0.000). The CNN rows without a jump limit leave the area on 0.9–1.2% of starts, because a bad jump can land past the margin; with the limit (§12) it is 0.04% / 0.4% / 0.8% at caps 50 / 25 / 15 (11 / 100 / 207 episodes).

**Paired bootstrap over the 40 volumes.** Each row is the difference in per-volume exact success, in points, with a 95% interval from 10,000 resamples. It must stay above 0 to count as better.

| Cap | Comparison | Mean difference | 95% interval | Better? |
|---|---|---:|---:|---|
| 50 | CNN composite + restart (LOSO) − CNN composite without restart (LOSO) | +1.35 | +0.22 to +2.84 | yes |
| 50 | CNN composite + restart (LOSO) − PhysicsAFAS (LOSO) | +4.42 | +1.46 to +7.96 | yes |
| 50 | CNN composite (LOSO) − PhysicsAFAS (LOSO) | +3.07 | +0.76 to +5.85 | yes |
| 25 | CNN composite (LOSO) − PhysicsAFAS (LOSO) | +3.31 | +0.93 to +6.18 | yes |
| 15 | CNN composite (LOSO) − PhysicsAFAS (LOSO) | +8.86 | +4.57 to +13.36 | yes |
| 15 | CNN composite (LOSO) − RL + return-to-best | +15.92 | +10.36 to +21.57 | yes |
| 50 | PhysicsAFAS Day-0 − RL + return-to-best | +2.31 | −2.18 to +7.62 | **no**: spans 0 |
| 25 | PhysicsAFAS Day-0 − RL + return-to-best | +4.01 | −0.49 to +9.32 | **no**: spans 0 |
| 15 | PhysicsAFAS Day-0 − RL + return-to-best | +1.39 | −3.37 to +6.63 | **no**: spans 0 |
| 15 | PhysicsAFAS Day-0 − RL, Day-0 loop | +35.11 | +29.32 to +40.98 | yes |

**Retraction of the Day-0 headline.** "Ours wins all 5 of 5 folds at cap 25" and the cap-15 gap over RL (0.5785 vs 0.2137) came mostly from the wrapper difference flagged in audit finding H2, as the audit suspected. With the same reserve-1 / return-to-best wrapper, PhysicsAFAS with Day-0 thresholds is *not* significantly better than RL at any cap.

**Seeded 64-starts-per-volume subsets** (the Day-0 protocol, macro exact; replay §3):

| Cap | Method | Seed 0 (Day-0 starts) | Seed 1 | Seed 2 |
|---|---|---:|---:|---:|
| 50 | PhysicsAFAS Day-0 thresholds | 0.9043 | 0.8984 | 0.9184 |
| 50 | LOSO CNN 3 frames → PhysicsAFAS | 0.9496 | 0.9457 | 0.9566 |
| 15 | PhysicsAFAS Day-0 thresholds | 0.5785 | 0.5660 | 0.5645 |
| 15 | RL + return-to-best | 0.5758 | 0.5559 | 0.5906 |
| 15 | LOSO CNN 3 frames → PhysicsAFAS | 0.7168 | 0.7117 | 0.7387 |

Seed 0 reproduces the Day-0 log exactly: 0.9043, 0.8695 and 0.5785 for PhysicsAFAS; 0.8688, 0.7371 and 0.2137 for RL with the Day-0 loop.

## 3. RL baseline run three ways (audit finding H2)

- **Day-0 loop** (`rl_raw`): calls `sim.step` until the policy chooses STOP. If the budget runs out first, the episode is truncated.
- **Upstream loop** (`rl_upstream`): `afas_rl_v2.run_rl_pipeline(sim, grab_image_fn=sim.grab_image)`, configured as upstream's own test `test_simulator_drives_afas_rl_v2_directly` is.
  - DAC steps come from each volume's `volumes.csv` row. X and Y stigmator steps are equal on all 40 volumes, which the pipeline requires.
  - `MAX_STEPS_TO_TAKE = cap − 1` and zero settle delay.
  - At the budget the pipeline returns without stopping, and `evaluate_controller` then calls `stop()`. So it never truncates; it is scored where it ended.
  - On every episode where the policy itself chose STOP, the upstream loop and the Day-0 loop agree exactly: 23,660 of 23,660 at cap 50, 19,210 of 19,210 at cap 25, 5,447 of 5,447 at cap 15 (replay §1b).
- **RL + wrapper** (`rl_rtb`): keeps 1 step in reserve, returns to the best frame and stops.
  - "Best" means the policy's own first input feature (`steer_lmin_s2`). That choice was fixed before any result was seen.
  - The policy's own STOP decisions are respected.
- The RL bundle's `deploy_meta.json` gives `max_episode_steps = 50` and model id `plain47_64_64_32_all40`: it was trained at cap 50 on all 40 volumes.

## 4. PhysicsAFAS under leave-session-out, sensitivity and ablation (audit finding H1)

The table simulator ran 109 configurations on all starts at all 3 caps:
- the Day-0 default;
- ±50% on each of 11 thresholds, one at a time (22 configurations);
- 4 ablations (each escape off, then all three off);
- 2 alternative scores;
- an 80-point grid (0.5×, 1× and 1.5× on the 4 constructor thresholds; the 81st point is the default).

All 11 thresholds, including the 7 that were hard-coded constants, are now constructor arguments. The literal 0.10 that the code used in place of `coarse_pull_thresh` (audit finding N1) is now that argument, so default behaviour is unchanged.

**Leave-one-session-out (LOSO) selection.** For each of the 7 sessions, I picked the configuration with the most exact successes on the other 6 sessions, then scored it on the left-out session. At every cap and in all 7 folds, it picked `max_excursion = 3`, down from 6. That is the longest run allowed along one axis before the other axes are searched.

| Cap | Day-0 default | LOSO-selected | Largest effect of any single ±50% threshold edit |
|---:|---:|---:|---|
| 50 | 0.8833 | 0.9047 | 2.20 points (`coarse_pull_thresh` +50%); all others ≤ 2.14 |
| 25 | 0.8365 | 0.8754 | 3.89 points (`max_excursion` −50%) |
| 15 | 0.5114 | 0.5740 | 6.26 points (`max_excursion` −50%) |

- 20 of the 22 ±50% edits change exact success by at most 1.1 points at cap 50. The two exceptions are `coarse_pull_thresh` +50% (−2.20) and `max_excursion` −50% (+2.14). The Day-0 value 6 for `max_excursion` was not the best one.

**Ablations at cap 50:**

| Variant | Exact | Change |
|---|---:|---:|
| Day-0 default | 0.8833 | |
| No diagonal escape | 0.8142 | −6.92 points |
| No coarse-pyramid escape | 0.8569 | −2.64 points |
| No shoulder escape | 0.8821 | −0.12 points (does almost nothing) |
| All three escapes off | 0.7793 | −10.41 points |

At cap 15 the three escapes together are worth 0.50 points; there is little budget left to use them.

**Score choice.** The single-scale score (σ = 2.0) loses 3.24 points at cap 50; RL's `polar_total` loses 13.40. The 40-volume argmax scan from Day-0 is now reproduced from the feature cache (`logs/argmax_scan.json`, replay §1a):
- `lmin_ms`: 40 of 40 volumes peak at the optimum;
- single-scale: 39 of 40;
- `polar_total`: 37 of 40.

That scan uses the known optimum, so it is a design-time check, not a held-out result.

## 5. Coarse-jump initializers in front of PhysicsAFAS

Both initializers acquire frames at fixed focus offsets from the start point p. They then jump once, clipped to ±6 per axis, and hand every acquired frame to the frozen PhysicsAFAS as prior information. PhysicsAFAS then searches around the best frame seen so far, so a bad jump costs steps but is not followed uncritically.

### 5a. Phase diversity, the scout's idea #8 (Mocoeur 2009 / Yu 2016 / Reiser 2023)

- **Method.** Frames at p − 2z, p and p + 2z. Power spectra are binned into 11 rings × 8 sectors, with the white-noise floor subtracted. The log ratios log(P±/P₀) are fitted with the Gaussian-probe quadratic form, where the object cancels. This gives:
  - the signed focus error e, in lattice units, with no calibration;
  - the astigmatism (b, c).
- **Stigmator map.** (b, c) is mapped to stigmator steps by a 2×2 matrix fitted in DAC units on the 6 training sessions (`logs/pd_loso_fit.json`; recorded, not recomputed by the replay). In 6 of 7 folds the diagonal is 1.37 to 1.56 and −1.44 to −1.68, and the off-diagonal is at most 0.15 in size. The fold without session 2026-04-03 gives [[1.10, −0.28], [−0.27, −1.18]]. So the stigmator axes rotate little between sessions, with one outlier.
- **Range gate, added after the first run.** The ungated estimator missed by more than 2 on 89% of its jumps over all 40 volumes, with raw estimates in the tens. A gate |e|, |b|, |c| ≤ 6 (the largest lattice half-extent, 5, plus 1) was then added and not tuned further. All numbers below are with the gate.
- **Offline accuracy fails the scout's own kill rule.**
  - The fit is rejected (no jump) on 16,027 of 25,346 starts.
  - In session 2026-10-08, 80.0% of the jumps it makes miss by more than 2 grid steps. The kill threshold is 30%.
- **Closed loop vs PhysicsAFAS on the same starts and thresholds:**
  - **cap 15:** 0.5193 vs 0.5114 exact. The per-volume difference is +0.43 points, with bootstrap interval −1.64 to +2.65, so not significant. With LOSO thresholds it is **worse**: 0.4901 vs 0.5740.
  - **caps 50 and 25:** +1.6 and +1.8 points (significant with Day-0 thresholds, not with LOSO thresholds).
- **Verdict: not kept.** It fails the scout's kill rule (80.0% of jumps miss by more than 2 in one left-out session, against a 30% limit). Its cap-15 gain over frozen PhysicsAFAS is small and not significant (+0.43 points, interval spans 0), and it turns negative with LOSO thresholds.

### 5b. Leave-session-out coarse-jump CNN (the new result)

- **Data.** For every recorded start p, frames at p + {−2, 0, +2}·z ("3 frames"; same cost as phase diversity) or p + {0, +2}·z ("2 frames", DeepFocus-style pair). Frames beyond the lattice face come from the upstream synthesiser, exactly as the benchmark renders them.
- **Model.** A compact ResNet with 1,990,627 parameters. Input: a 320×320 centre crop, standardised jointly across the frames. Output: regressed (dz, dx, dy) in lattice units. Exported as fp32 ONNX, 7.96 MB per model.
- **Training.** Fixed 24-epoch schedule, with no early stopping and no model selection. Augmentations: crop shift, 180° rotation (which leaves an elliptical probe unchanged), gain, offset, noise.
- **Splits.** Strictly session-disjoint: 7 models per variant, one per left-out acquisition session.
- **Compute.** Google Colab session `mic3-325-afas`, NVIDIA A100-SXM4-40GB. 14 models in 2,229 s wall time, of which 388 s was frame loading; about 108–153 s per model. Record in `logs/cnn_colab_run.json`.
- **Offline the CNN alone is weak**, but it moves the start closer:
  - mean distance left after the jump: 3.64 grid steps, against 6.56 at the start;
  - jumps missing by more than 2: 66.8% (3 frames), 70.6% (2 frames);
  - the best left-out session is 2026-10-31, with 43.6% missing by more than 2.
- **Closed loop it is the best method at every cap** (§2). The gain is largest from far starts. At cap 15, from start distance 9 or more, it reaches 0.5334, against 0.1894 for PhysicsAFAS and 0.1640 for RL + return-to-best (replay §9).
- **Failures by session.** At cap 15, the failure rate in the fine-DAC session 2026-10-08 drops from 0.611 to 0.442. In 2026-10-31 it drops from 0.411 to 0.122.
- **Threshold set for the composite.** Chosen leave-session-out between the Day-0 thresholds and `max_excursion = 3`:
  - caps 50 and 25: `max_excursion = 3` in all 7 folds;
  - cap 15: the Day-0 thresholds in all 7 folds.
  The bold row in §2 uses these choices.
- **Model files are not committed.** 14 files total 111 MB (7.96 MB each). They are kept next to this file in `models/`, which git ignores, and size and SHA-256 of each are in `logs/cnn_colab_run.json`. The replay does not need them.

### 5c. CNN re-check after PhysicsAFAS stops (audit finding H4)

- **Method.** When PhysicsAFAS decides to stop at q, acquire the CNN frames around q and ask the CNN again. If it predicts a jump of L1 ≥ gate, jump there and run PhysicsAFAS again, centred on the new point, with 1 step held in reserve. Then stop at whichever end point has the higher focus score. If the CNN agrees with q, or there is not enough budget left, return to q and stop.
- **Gate choice.** Gates 2, 3, 4 and 6 were run, all chosen before seeing results. Leave-session-out selection among them (plus "no restart" and the two threshold sets) picks:
  - cap 50: gate 2 in all 7 folds;
  - caps 25 and 15: no restart in any fold. (Wave 3, §10: when the restart is also offered with `max_excursion = 3`, it is chosen at caps 50 and 25.)
- **Result at cap 50** (replay §7b). The failure rate drops from 0.061 to 0.033. The biggest drops are in sessions 2026-08-24 (0.195 to 0.035) and 2026-10-08 (0.136 to 0.083). Session 2026-08-27 is unchanged (0.116).
- **Result at caps 25 and 15.** There is no budget left for a second search, so nothing changes. At cap 15, 11% of starts still end 3 or more grid steps away.
- **Wave 3: restart with `max_excursion = 3` (audit HIGH-ROI-2).** The Day-1 restart ran PhysicsAFAS with the Day-0 `max_excursion = 6`. Adding the 4 restart gates with `max_excursion = 3` as candidates (10 in total), the leave-session-out choice picks gate 2 with `max_excursion = 3` in all 7 folds at caps 50 and 25, and no restart (Day-0 thresholds) at cap 15. Exact success: 0.9739 at cap 50 (+0.62 points per volume over the Day-1 restart row, interval +0.07 to +1.33) and 0.9233 at cap 25 (+0.12, interval +0.01 to +0.30). Cap 15 is unchanged at 0.6827.
- **Limit.** The restart itself is not a detector. The stop-confidence flag added in Wave 3 (§10d) reports unreliable stops to the operator.

## 6. How the table simulator was validated (`logs/validate.json`)

| Check (real `SEMSimulator`, Day-0 seed-0 starts) | Episodes | Differing |
|---|---:|---:|
| PhysicsAFAS, RL Day-0 loop, RL upstream loop, RL + wrapper, quad line search; caps 50/25/15 | 15 × 2,560 = 38,400 | 0 |
| Phase diversity live on real frames, caps 50 and 15, 16 starts per volume | 2 × 640 | 0 |
| PhysicsAFAS with leave-session-out thresholds (`max_excursion = 3`), caps 50/25/15 | 3 × 2,560 | 0 |
| CNN live: local CPU ONNX on real frames, 2 variants × caps 50 and 15 | 4 × 640 | 4 |
| CNN 3 frames live with `max_excursion = 3` (caps 50, 25), and with Day-0 thresholds at cap 25 | 3 × 640 | 3 |
| CNN re-check / restart, gate 2, live, caps 50/25/15 | 3 × 640 | 3 |
| Wave 3: restart, gate 2, `max_excursion = 3`, live, caps 50 and 15 | 2 × 640 | 2 |
| Wave 3: MAPFoSt with `est_aberr` run live on real frames, 2 configurations × caps 50 and 15 | 4 × 640 | 0 |
| Wave 3: iterated pure CNN, live CPU ONNX, 2 variants × caps 50 and 15 | 4 × 640 | 9 |

- **Wave 3 differences (11).** All traced to the same cause: a CNN output within 0.003 of a .5 rounding boundary (e.g. vol_14: −1.4997 on the Colab GPU vs −1.5001 on the CPU; vol_28: −1.5 vs −1.4998). The iterated CNN calls the CNN up to about 10 times per episode, so it meets such boundaries more often. The 2 restart differences are the vol_15 start (−2, −2, 5) below.
- **Cause of the 10 differences.** Each is one start where a CNN output sits on a rounding boundary, so local CPU and Colab GPU round it to different grid points. Examples: vol_15 gives 2.4998 vs 2.5000005; vol_28 gives −1.5 vs −1.49976. The 6 differences in the new runs are all the same start (vol_15 at (−2, −2, 5)).
- **ONNX parity.** On 84 sampled left-out starts, local ONNX outputs on real frames differ from the Colab prediction table by at most 0.0043 grid units.
- **A bug the live check caught.** The first live phase-diversity check differed on 278 of 640 episodes. The jump wrapper was reading the "centre" frame after it had already moved to p − 2z. All jump results were re-run after the fix (`logs/day1_commands.md`).

## 7. Other audit findings

| Finding | Status |
|---|---|
| B1: no replay path | **Closed.** `replay.py --replay` (standard library; about 2 s of CPU, 8.6 s wall measured with machine load near 240) recomputes every table from `logs/`: `episodes_headline.csv.gz` (1.81 MB, one cell per start × cap × headline method) and `pervolume_all_configs.csv.gz` (0.11 MB, all 125 methods/configs; the 4 restart gates are here only, to keep `logs/` under 2 MB). Upstream commit pinned in §1. Wave 3 adds `pervolume_strata.csv.gz` (interior and seed-0 counts), `stopflag_pervolume.csv.gz` and `mapfost_calibration.json`; the kill-tests (§12) add 30 bounded-jump configurations to the two per-volume files and `failure_anatomy.json`; `logs/` is now 2.49 MB. The full real volume (31 MB) is not shipped; the frames that the live-demo episodes visit are (§10e). |
| H1: tuned on test, "zero-leak" label | **Closed** (§4). "Zero-leak" and "5-fold CV" labels removed from code and text. The Day-0 console log keeps them verbatim, renamed `logs/day0_eval_run_SUPERSEDED.txt`. The upstream 5 folds are **not** session-disjoint (each holds volumes from 4–6 sessions), so all left-out claims use leave-session-out. No specimen-to-volume map exists, so session splits may not be specimen-disjoint. |
| H2: unfair RL | **Closed** (§3). |
| H3: bold-every-cell, no intervals | **Closed** (§2): bold only per-column winners, losses listed, paired bootstrap. |
| H4: far failures, no detection | **Closed in Wave 3.** A CNN re-check after the stop, with a restart, cuts the cap-50 failure rate from 0.061 to 0.026 (§5c, §10). A stop-confidence flag reports unreliable stops at every cap, with precision and recall in §10d. |
| H5: citations | **Closed, then corrected in Wave 3.** The Day-1 withdrawal of Binding et al. 2013 (MAPFoSt) and Batten 2000 was wrong; both are restored with verified records, and the 2024–2026 closest-SOTA papers are added (`valency_notes.md`, "Closest-SOTA ledger"; §10 here). Guan et al. 2026 is background only. |
| H6: unlogged numbers / commands | **Closed** for this run: `logs/day1_commands.md` lists the exact commands, and the argmax scan is reproduced. Claims from Day-0 without logs ("<2 ms/frame", vol_16 score values, before/after numbers for each heuristic) are withdrawn. The cache build measured about 23 ms per frame for all features together on 1 core. |
| H7: `THIRD_PARTY.md` empty | **Closed (Wave 3).** The root `THIRD_PARTY.md` now holds the 3.25 rows (code MIT; dataset CC BY 4.0 with attribution to Kevin Zhang, Jane Howe, Jason Hattrick-Simpers et al., University of Toronto OCCAM; `mapfost` MIT). |
| N1 dead parameter | Closed (§4). |
| N2 units | The archive is 2,688,527,958 bytes = 2,688.5 MB (decimal) = 2,564.0 MiB. |
| N3 hygiene | The working tree has no private host name, local path or e-mail address (grep in §11). The already-committed, unpushed `1fb9a35` still contains the private host name in its text, and the earlier commits carry a personal e-mail in their author field. **Before any public push, publish a fresh one-commit history instead of this branch** (commands in §11). |

## 8. Reproduce

`logs/day1_commands.md` has the full sequence (Day-1 and Wave 3). Short version:

```bash
python3 spikes/3.25-sem-fastgym/replay.py --replay      # judges: every table, no data, standard library
python spikes/3.25-sem-fastgym/live_demo.py             # judges: live CPU run on real frames (numpy, opencv-python, onnxruntime)
# full re-run (needs the 2.69 GB dataset + upstream clone at the pinned commit):
python spikes/3.25-sem-fastgym/fastsim.py --workers 6
python spikes/3.25-sem-fastgym/sota_baselines.py --workers 6   # MAPFoSt estimates + CNN outputs at margin points (pip install mapfost)
python spikes/3.25-sem-fastgym/experiments.py run --specs phys:ALL rl_raw rl_upstream rl_rtb quadls_polar ...
python spikes/3.25-sem-fastgym/experiments.py run --specs restart_me3:ALL cnniter:ALL mapfost:ALL
python spikes/3.25-sem-fastgym/experiments.py export
```

Files in this folder:
- `controller.py`: PhysicsAFAS; logic unchanged from Day-0 except exposed thresholds, escape switches and an optional `prior`.
- `eval_benchmark.py`: the Day-0 runner; labels fixed.
- `fastsim.py`: feature cache and table simulator.
- `experiments.py`: every experiment, the stop-confidence signals and the log export.
- `sota_baselines.py`: MAPFoSt and the iterated pure CNN, and the precompute of their tables.
- `cnn_jump.py`: shared CNN preprocessing.
- `colab_train_cnn.py`: leave-session-out CNN training.
- `replay.py`: judge replay (standard library).
- `live_demo.py`: judge live demo on real frames.
- `bundle/`: 7 FP16 CNNs (27.9 MB) and the demo frames (6.6 MB).
- `bundle_ideac/`: 7 FP16 Idea C encoders + pair heads (14.67 MB; from `028c3f8`).
- `colab_train_idea_c.py`, `eval_gpu_sota.py`, `ideac_killtest.py`: Idea C training, table-simulator evaluation and zero-training kill-test (from `028c3f8`; record in `GPU_SOTA_RESULTS.md`).
- `beacon_baseline.py`: upstream BEACON GP-BO baseline (from `028c3f8`).
- `colab_train_deepfocus5.py`: purpose-trained 5-crop DeepFocus baseline (from `028c3f8`; no result committed).
- `ideac_stopflag.py`: stop-flag counts for the bounded-jump and Idea C candidates (§13).
- `failure_anatomy.py`: kill-tests A2 and B (§12).
- `logs/`: committed evidence.
- `THIRD_PARTY_3.25.md`: licenses and attribution.

## 9. What is still open
- **Stop-confidence flag at cap 50.** For `66c8736` the precise rule caught 38% of failures (§10d). For the unified controller (bounded jump at cap 50) no rule works: the leave-session-out rule catches 3.2% of failures (§13c).
- **A purpose-built DeepFocus network.** The pure-CNN baseline uses our coarse-jump CNNs (§10a), not a network trained with DeepFocus's own recipe.
- **MAPFoSt with a per-session calibration step.** Upstream's pooled calibration limits it here (caveats at the top).
- **Choosing the CNN design leave-session-out.** The frame offsets (±2z), crop and epoch count were set once, before any result, and not tuned.
- **A specimen-disjoint split** (needs a specimen map the dataset does not provide), and **running live on a microscope** (not done).
- **Why 4 volumes hold 418 of the 429 cap-50 wrong stops.** Their score landscapes have large false-maximum basins (§12b), but none of the 3 tested physical causes explains it, and no gate on paid frames recognises them (§12c).
- **Cap 25 of the unified controller** is below `979b1fe` alone (§13). A pool of 61 candidates gives the training-session choice more room to pick a candidate that does not carry over; nothing here was tuned to fix that.
- **Idea C stop flag is from an approximate re-run.** The Idea C embedding cache behind the committed success counts was not kept; the flag counts come from a re-run with embeddings rebuilt from the FP16 ONNX bundle, which differs slightly (§13c).
- **DeepFocus 5-crop baseline:** running on Colab; no result yet, no claim.

## 10. Wave 3: closest-SOTA baselines on the same split (audit BLOCKER-1, BLOCKER-2, HIGH-ROI-2/3/4)

All rows below use the 7-fold leave-session-out split, the benchmark's own episode rules (start frame = step 1; every move costs 1 step whatever its length; `stop()` succeeds only at the optimum) and every recorded start. Replay §11 prints every table here, for 4 sets of starts: all 25,346; the Day-0 seed-0 subset (64 per volume, 2,560); the 13,730 interior starts; and the 1,393 interior starts of the seed-0 subset.

### 10a. The two published baselines (`sota_baselines.py`)

- **Iterated pure CNN (DeepFocus-style; Schubert, Saxena & Kornfeld, Nat. Commun. 15:948, 2024).** Upstream's `baselines/deepfocus_style.py` closed loop: acquire the CNN frames at the current point, jump by the rounded prediction, repeat (upstream `MAX_ITER = 3`). It uses our 7 + 7 left-out CNNs and **no PhysicsAFAS**. 8 variants: 3-frame (`pm2`) or DeepFocus pair (`p2`); 3 iterations or until the CNN predicts no move; plain (stop at the CNN's last answer) or with the return-to-best wrapper. The leave-session-out choice is `pm2`, iterate until no move, return-to-best, in all 7 folds at all caps.
- **MAPFoSt (Binding, Mikula & Denk, Microsc. Microanal. 19(1):38–55, 2013).** The authors' `mapfost` package (`est_aberr`) run exactly as upstream's `baselines/mapfost_tables.py` runs it: a focus pair (z − k, z + k), 384 px centre crop, NA per grid step from (0.25, 0.5, 1, 2) chosen by calibration-fit error, and an affine map from the estimate to the lattice offset fitted on the training volumes (each volume weighted equally). The map is fitted on the 6 training sessions of each fold. Choices made on those same 6 sessions, as upstream makes them on each fold's training volumes: k ∈ {1, 2}, iterations ∈ {3, 5}, and step accounting. "direct" is upstream's accounting (only the two pair frames are charged; one final move to the answer); "visit" also acquires each new answer frame.
- **Checked on the real simulator** (`logs/validate.json`, rows below in §6): MAPFoSt with `est_aberr` run live on real frames, the iterated CNN with live CPU ONNX, and the new restart; see §6 for counts.

### 10b. Result (all 25,346 starts; exact-optimum success)

| Method | Cap 50 | Cap 25 | Cap 15 | Steps at cap 50 |
|---|---:|---:|---:|---:|
| MAPFoSt, upstream stop rule | 0.0418 | 0.0418 | 0.0418 | 8.85 |
| MAPFoSt + return-to-best | 0.1858 | 0.1858 | 0.1494 | 16.13 |
| Iterated pure CNN, DeepFocus pair, 3 iterations (upstream-faithful) | 0.0348 | 0.0348 | 0.0348 | 6.78 |
| Iterated pure CNN, best of 8 variants (leave-session-out) | 0.3219 | 0.3080 | 0.2413 | 32.09 |
| RL + return-to-best | 0.8782 | 0.8138 | 0.5195 | 21.81 |
| PhysicsAFAS, LOSO thresholds | 0.9047 | 0.8754 | 0.5740 | 20.26 |
| CNN → PhysicsAFAS (no restart) | 0.9476 | 0.9219 | 0.6827 | 19.78 |
| Ours (CNN → PhysicsAFAS → restart, Wave 3, `66c8736`) | 0.9739 | 0.9233 | 0.6827 | 28.67 |
| **Ours + bounded start-time jump (kill-test A1, §12)** | **0.9830** | **0.9238** | **0.7003** | 29.56 |

Other start sets (replay §11):

| Ours on | n | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|---:|
| Day-0 seed-0 subset | 2,560 | 0.9750 | 0.9375 | 0.7168 |
| Interior starts (\|z\| ≤ h_z − 2) | 13,730 | 0.9824 | 0.9315 | 0.6991 |
| Seed-0 subset, interior | 1,393 | 0.9849 | 0.9505 | 0.7322 |

These rows are `66c8736`. With the bounded jump (§12, replay §13e): seed-0 0.9859 / 0.9422 / 0.7516, interior 0.9871 / 0.9314 / 0.7109, seed-0 interior 0.9899 / 0.9497 / 0.7574.

On interior starts the baselines are: PhysicsAFAS LOSO 0.9182 / 0.8875 / 0.5736, RL + return-to-best 0.8921 / 0.8427 / 0.5934, best pure CNN 0.3347 / 0.3213 / 0.2551, MAPFoSt + return-to-best 0.2176 / 0.2176 / 0.1853. "Interior" is defined by the start: frames later in an episode can still come from the synthesised margin.

**Paired bootstrap over the 40 volumes** (difference of per-volume exact success, points; 95% interval from 10,000 resamples; it must stay above 0 to count as better):

| Cap | Ours minus | All starts | Interior starts |
|---:|---|---|---|
| 50 | best iterated pure CNN | +69.01 (+58.12 to +79.25) | +69.45 (+58.51 to +79.74) |
| 50 | MAPFoSt + return-to-best | +80.24 (+74.02 to +85.29) | +78.13 (+71.28 to +83.74) |
| 50 | PhysicsAFAS LOSO | +5.04 (+1.92 to +8.82) | +4.17 (+1.19 to +7.74) |
| 50 | RL + return-to-best | +8.90 (+4.90 to +13.84) | +8.48 (+4.43 to +13.48) |
| 25 | PhysicsAFAS LOSO | +3.42 (+1.00 to +6.32) | +2.70 (+0.19 to +5.54) |
| 15 | best iterated pure CNN | +50.47 (+41.36 to +59.68) | +52.32 (+43.23 to +61.46) |
| 15 | PhysicsAFAS LOSO | +8.86 (+4.57 to +13.36) | +8.72 (+3.70 to +14.01) |
| 15 | RL + return-to-best | +15.92 (+10.36 to +21.57) | +10.77 (+5.31 to +16.40) |

Every comparison in replay §11b (6 baselines × 3 caps × 2 start sets) has its interval above 0, except Ours vs the Day-1 restart row at cap 15, where the two are the same method (difference 0).

### 10c. What this says about the hybrid

- **PhysicsAFAS is what makes the CNN useful.** The same left-out CNNs iterated alone reach 0.32 at best; CNN → PhysicsAFAS reaches 0.95. The CNN's own fixed point is often not the optimum: on vol_01 it predicts a jump of (1, 0, 1) at the optimum itself, so iterating it can never stop there.
- **The CNN adds to PhysicsAFAS.** +5.04 points at cap 50 and +8.86 at cap 15 over PhysicsAFAS alone, and the gain holds on real-frame-only interior starts (+4.17 and +8.72).
- **The restart with `max_excursion = 3` adds a little.** +0.62 points at cap 50 and +0.12 at cap 25 over the Day-1 restart row; both intervals are above 0 but small.

### 10d. Stop-confidence flag for the operator (audit HIGH-ROI-4; replay §12)

Two signals, computed only from frames the episode paid for:
- **Peak not verified:** the stop point does not have all 6 axis neighbours acquired with a lower focus score (or the episode left the area).
- **CNN disagrees:** the stop point is ≥ g grid steps (L1) from the target of the last CNN prediction made in the episode (g = 2, 3 or 4).

The rules were defined before the full runs; one smoke test on vol_01 had been seen. For each left-out session, the rule with the best F1 for far failures (final L1 ≥ 2) on the other 6 sessions is used.

| Cap | Episodes that fail (not exact) | Rule chosen leave-session-out | Flagged | Precision (failures among flagged) | Recall (failures flagged) |
|---:|---:|---|---:|---:|---:|
| 50 | 661 of 25,346 (2.61%) | peak not verified (all 7 folds) | 1.2% | 0.846 | 0.375 |
| 25 | 1,944 (7.67%) | peak not verified (all 7 folds) | 12.0% | 0.324 | 0.505 |
| 15 | 8,042 (31.73%) | CNN disagrees, g = 4 (all 7 folds) | 42.4% | 0.511 | 0.683 |

- At cap 50 a flagged stop is a failure 85% of the time (base rate 2.6%), but the flag catches only 38% of failures.
- If the operator wants to miss fewer failures, "peak not verified OR CNN disagrees (g = 3)" catches 80.5% of cap-50 failures but flags 25% of all stops (precision 0.084).
- The CNN-disagreement signal alone is weak at caps 50 and 25: the CNN's own estimate is too coarse (§5b) to confirm a correct stop.

### 10e. Compact CNN bundle and live demo (audit HIGH-ROI-1)

- **`bundle/cnn_pm2_<session>.fp16.onnx`:** the 7 left-out 3-frame CNNs with weights stored as float16 and cast to float32 inside the graph (compute stays float32, so any `onnxruntime` CPU build loads it). 27.93 MB in total. SHA-256 and parity in `logs/onnx_bundle.json`.
- **Parity on real frames** (all lattice starts of one volume per session, 4,933 starts): the rounded jump differs from the Colab GPU table on 11 starts (local FP32: 5). An INT8 (dynamically quantised) copy changed 353 of 4,933 rounded jumps and is not shipped.
- **`bundle/demo_vol_25.npz` (6.60 MB; re-recorded for kill-test A1):** the 54 real micrographs (unchanged pixels, CC BY 4.0) that 9 demo episodes acquire on vol_25 (session 2026-10-29): 3 starts × caps 50 / 25 / 15, each running the method the leave-session-out choice picks for that cap with the jump limit (§12: limit 2 with restart at cap 50, limit 3 with restart at cap 25, limit 3 without restart at cap 15). The starts are the same as in `66c8736`: interior (\|z\| ≤ 2), at L1 distance 8 to 10 from the optimum, and no episode visits a synthesised margin frame (every frame in the file is a recorded micrograph). Two of them fail at cap 15 (one did before the jump limit), so the demo shows failures too. The full volume (31 MB as PNG) is over the 15 MB limit, so only the visited frames are included.
- **`python spikes/3.25-sem-fastgym/live_demo.py`** (needs numpy, opencv-python, onnxruntime; no dataset): runs the CNN on CPU and PhysicsAFAS on the real frames. Result: 9 of 9 episodes match the logged table-simulator outcome, steps and final distance; 7 of 9 reach the exact optimum; 0.8 s of CPU on the episodes, exit 0.

### 10f. Closest published work (each record checked on 2026-12-15 against Crossref, the arXiv API or OpenAlex; details and audit corrections in `valency_notes.md`)

| Work | Record | Used here |
|---|---|---|
| Binding, Mikula & Denk 2013, MAPFoSt | Microsc. Microanal. 19(1):38–55, doi:10.1017/S1431927612013852 | Baseline, §10a |
| Schubert, Saxena & Kornfeld 2024, DeepFocus | Nat. Commun. 15:948, doi:10.1038/s41467-024-45042-3 | Baseline loop, §10a |
| Batten 2000 | C. F. Batten, *Autofocusing and Astigmatism Correction in the Scanning Electron Microscope*, M.Phil. dissertation, University of Cambridge, August 2000 (title page checked) | Upstream sweep baseline; not run |
| Cho et al. 2024 | *Automatic beam optimization method for scanning electron microscopy based on electron beam Kernel estimation*, Commun. Eng. 3:82, doi:10.1038/s44172-024-00230-3 | Background |
| van Hulst et al. 2025 | *Calibration of Electron Microscopes Through Deep Learning and Bayesian Optimization*, IEEE Access 13:137291–137302, doi:10.1109/ACCESS.2025.3595430 | Background (closest learned + search precedent) |
| van Hulst, Heemels & Antunes 2026 | *Bridging the Simulation-to-Reality Gap in Electron Microscope Calibration via VAE-EM Estimation*, arXiv:2603.16549 | Background |
| Zhang et al. 2026 | *AutoRASOR: Autonomous Rapid Scanning Electron Microscope Operator*, arXiv:2609.22411 | Background (challenge authors) |
| Pattison et al., BEACON | arXiv:2410.14873; npj Comput. Mater. 11:274 (2025), doi:10.1038/s41524-025-01766-4 | Upstream baseline (developed for STEM); run here as `beacon_baseline.py` (§13) |
| Lv et al. 2026 | *Research on the Prediction of Out-of-Focus of SEM Images Based on Dual-Frame Input Deep Regression Model*, Designs 10(6):143, doi:10.3390/designs10060143 | Background (dual-frame CNN, like our `p2`) |
| Kamal, Nyaburi & Hailstone | *Optical point-spread function via defocus phase retrieval in scanning electron microscopy*, Micron 208:104097, doi:10.1016/j.micron.2026.104097; arXiv:2407.01439 | Background (phase diversity, §5a) |
| Ong, Phang & Thong 1997 | Scanning 19(8):553–563, doi:10.1002/sca.4950190805 | Upstream baseline; not run |

## 11. Repository hygiene and publishing (audit BLOCKER-3)

- **Working tree:** a case-insensitive grep of every file, tracked and untracked, for local home paths, the private host name, e-mail addresses and key or token patterns returns 0 hits (command and output in the Wave-3 commit report).
- **History:** the unpushed commits on this branch still contain the private host name (in the text of `1fb9a35`) and a personal e-mail (author field of every earlier commit, including the root commit `21ab7c6`). Rewriting only `1fb9a35` would not clean the root commit. **Do not push this branch.** Publish a fresh one-commit history instead:

```bash
git switch --orphan public-3.25                       # new branch with no history
git checkout spike-325-sem-fastgym -- .               # the current files only
git -c user.name="<public name>" -c user.email="<noreply address>" commit -m "Challenge 3.25: SEM-FASTGym AFAS spike"
git log -p public-3.25 | grep -ciE "<private host name>|@[a-z0-9.-]+\.[a-z]{2,}"   # must print 0 (apart from intended addresses)
```

- **Licenses:** the root `THIRD_PARTY.md` now lists the upstream code (MIT), the dataset (CC BY 4.0, attribution to Kevin Zhang, Jane Howe, Jason Hattrick-Simpers et al., University of Toronto OCCAM), the redistributed demo frames and derived CNNs, and `mapfost` (MIT). Wave 4 added the Idea C bundle (derived from the CC BY 4.0 data), the BEACON port (follows upstream MIT code; Pattison et al. 2025) and scikit-learn (BSD-3, used by `failure_anatomy.py` and `beacon_baseline.py`).


## 12. Pre-kickoff kill-tests (2026-12-15): bounded first jump, failure anatomy, field-suitability gate

Three 45-minute CPU tests proposed by the idea scout, each with a pass bar fixed before it ran. Only A1 passed in full; it is now the headline. A2 passed on 1 of 8 informative indices, and that index is an oracle (it needs the optimum's location). B failed.

| Test | Pass bar | Measured | Verdict |
|---|---|---|---|
| A1: limit the start-time CNN jump to 2, 3 or 4 grid steps per axis, limit chosen leave-session-out | Cap-50 left-area ≤ 60, net ≥ +100 successes, no cap-15 loss | Left-area 232 → 11; net +230; cap 15 +445 | **Pass** |
| A2: per-volume index vs failure, 40 volumes | Spearman rho ≥ 0.60 and AUC ≥ 0.90 (hard 4 vs other 36) | 1 of 8 informative indices: false-maximum catchment share, rho +0.617, AUC 0.965 | **Pass on 1 oracle index**; the 3 physical hypotheses fail |
| B: gate on frames the episode already paid for | ≤ 15% of episodes flagged, ≥ 80% of the 429 cap-50 wrong stops caught | Best: 17.6% flagged, 303 of 429 caught (70.6%) | **Fail** |

### 12a. A1: bounded start-time jump (replay §13)

- **Candidates (40):** the 10 committed CNN composites (jump limit 6), then the same 10 with the start-time jump limited to 2, 3 or 4 steps per axis. Restart jumps keep the limit 6. For each left-out session, the candidate with the most exact successes on the other 6 sessions is scored; ties go to the committed candidate.
- **Why it works:** any point within 2 steps of a recorded start is inside the legal area (the start is a recorded grid point; the margin is 2 steps). 201 of the 232 cap-50 left-area episodes were the first jump itself leaving that area.
- **Checked first:** the limit 6 through the new code path reproduces the committed episode files byte for byte (outcomes and stop flags, 2 specs × 3 caps).

| Cap | `66c8736` exact (successes) | Bounded jump exact (successes) | Left-area | Wrong stops | Paired bootstrap, points (95% interval) |
|---:|---|---|---|---|---|
| 50 | 0.9739 (24,685) | **0.9830 (24,915)** | 232 → 11 | 429 → 420 | +0.94 (+0.37 to +1.78) |
| 25 | 0.9233 (23,402) | 0.9238 (23,415) | 232 → 100 | 1,712 → 1,831 | +0.28 (−0.43 to +1.09), spans 0 |
| 15 | 0.6827 (17,304) | **0.7003 (17,749)** | 250 → 207 | 7,792 → 7,390 | +2.59 (+1.44 to +3.90) |

- **Chosen per cap (replay §13c):** cap 50: limit 2 with restart, in all 7 sessions. Cap 25: limit 3 (5 sessions) or 2 (2 sessions) with restart. Cap 15: limit 3 without restart, in all 7 sessions.
- **Cap 25 is a trade, not a gain:** 231 episodes gained and 218 lost; wrong stops rise by 119 while left-area falls by 132.
- **Limit 2 hurts at cap 15:** 0.5685 with restart and 0.6534 without, against 0.7003 for limit 3 (replay §13d). A short jump leaves far starts too far away for a 15-acquisition search. That is why the limit is chosen per cap.
- **Cost:** 0.89 more acquisitions per episode at cap 50 (28.67 → 29.56).
- **Live check on the real `SEMSimulator`** (16 starts per volume, 640 episodes per row, replay §1): limit 2 at caps 50 and 25: 0 differences; limit 3 at cap 25 and at cap 15: 1 difference each, both at the vol_15 start (−2, −2, 5) whose CNN output is 2.4998 on the Colab GPU and 2.5000005 on the CPU (§6).
- **Other start sets (replay §13e):** interior starts 0.9824 → 0.9871 / 0.9315 → 0.9314 / 0.6991 → 0.7109; Day-0 seed-0 subset 0.9750 → 0.9859 / 0.9375 → 0.9422 / 0.7168 → 0.7516 (caps 50 / 25 / 15).
- **Stop flag:** §10d and replay §12 describe `66c8736`. The flag for the current headline controller (which uses these bounded-jump candidates at cap 50) is in §13c and replay §14e.

### 12b. A2: why 4 volumes hold 418 of the 429 wrong stops (`failure_anatomy.py`, `logs/failure_anatomy.json`)

Index definitions and their expected sign were fixed in the script before they were computed. Target: each volume's cap-15 failure rate under `66c8736` (0% to 93.8%). Only recorded lattice points are used. Every index uses the optimum's location, so none of them can run inside a controller.

| Index | Expected sign | Spearman rho vs cap-15 failure (95% interval, 10,000 volume resamples) | AUC: vol_21, 16, 24, 13 vs the other 36 | Pass |
|---|---|---|---:|---|
| L1 false maxima of the score (count) | + | +0.540 (+0.26 to +0.75) | 0.819 | no |
| **L2 share of grid points whose steepest climb ends on a false maximum** | + | **+0.617 (+0.36 to +0.80)** | **0.965** | **yes** |
| L3 largest false-maximum prominence ÷ score range | + | +0.564 (+0.31 to +0.75) | 0.972 | no (rho) |
| L4 optimum's score below the volume's highest score | + | undefined: the optimum is the highest-scoring lattice point in 40 of 40 volumes | 0.500 | no |
| C1 structure-tensor coherence, best-focus frame (unobservable stigmator direction) | + | +0.481 (+0.16 to +0.74) | 0.771 | no |
| C2 mean local coherence, best-focus frame | + | −0.183 (−0.50 to +0.18) | 0.333 | no |
| N1 mid-frequency power ÷ noise floor, best-focus frame (low signal) | − | +0.262 (−0.07 to +0.56) | 0.681 | no |
| J1 weakest one-step score drop ÷ 4-quadrant standard error (low sensitivity) | − | +0.152 (−0.18 to +0.45) | 0.451 | no |
| J2 weakest axis drop ÷ 4-quadrant standard error | − | +0.135 (−0.17 to +0.42) | 0.507 | no |

- **What it means:** the hard volumes fail because their score landscape has large basins that climb to a false maximum (L2). In vol_21, 79% of grid points climb to a false maximum; in 18 of the 40 volumes, none do. This describes how the search fails, not why the specimen causes it.
- **Physical causes:** none of the three pre-registered physical hypotheses (directional field, low signal, low one-step sensitivity) reaches the bar. vol_21 has the highest one-step sensitivity in its session (J1 15.8). The cause stays unexplained by these indices.
- **Multiple testing:** 8 informative indices were tested; L2 clears rho 0.60 by 0.017 and its interval reaches down to +0.36. Treat it as a description of the failures, not a confirmed predictor.

### 12c. B: field-suitability gate and wobble check on paid frames (`failure_anatomy.py`)

Label: cap-50 wrong stop. Features: the CNN's 3 start frames (cached focus, ellipticity and spectrum features, and the CNN output) and, when the episode acquired both, the frames one focus step above and below the stop point. Each threshold is set in the training sessions at a 15% flag rate; the left-out session is scored. Each of the 3 sessions holding the 4 hard volumes is left out in turn, so a hard volume is never scored by a gate trained on its own session.

| Gate | Left-out flag rate (episodes flagged of 25,346) | Wrong stops caught (of 429) | vol_21 | vol_16 | vol_24 | vol_13 |
|---|---|---|---:|---:|---:|---:|
| B1 logistic regression, 3 start frames | 0.097 (2,464) | 13 (3.0%) | 0/238 | 0/112 | 1/56 | 5/12 |
| B2 boosted trees, start frames + wobble | 0.322 (8,168) | 276 (64.3%) | 238/238 | 0/112 | 17/56 | 12/12 |
| B3 wobble only: change of blur-ellipse direction between stop ± 1 focus step | 0.176 (4,449) | 303 (70.6%) | 236/238 | 0/112 | 56/56 | 7/12 |

- **The two models tried found no usable signal in the start frames (B1):** even with a threshold set on the left-out scores, which is not a valid gate, it catches 14 of 429.
- **B2 does not rank, it flags whole sessions:** with one threshold over all left-out scores it catches 16 of 429. Its 276 come from per-session score shifts.
- **The wobble check (B3) is the only real signal**, but not enough: it catches vol_21 and vol_24 wrong stops, and none of vol_16's 112. In vol_16 the median wobble of wrong stops (0.073) is below that of its successes (0.082). Catching 80% would need a 34.6% flag rate (hindsight threshold). Every success stops at the optimum, so a volume's successes share 1 or 2 wobble values; any threshold therefore flags whole volumes. With the hindsight threshold at a 12.3% flag rate, 2,815 of the 3,118 flagged episodes are successes, all of vol_06, vol_07, vol_24, vol_31 and vol_40.
- **On the bounded-jump controller** the result is the same: B3 flags 17.5% and catches 299 of 420 wrong stops (71.2%).
- **Not integrated:** no gate or wobble check is added to the controller. The committed stop-confidence flag (§10d) is unchanged.

## 13. Wave 4 (2026-12-15): one controller over the bounded jump and Idea C (replay §14)

Reality check Run 12 raised two points about the Idea C commit `028c3f8`: (a) some of its figures came from one configuration picked on all 40 volumes, and (b) "V3.5 at cap 50 + Idea C at cap 15" picked the better of two separately evaluated systems per cap. This section answers (b) by evaluating the combination as one controller, and quotes only strict leave-session-out numbers, which answers (a).

### 13a. What was combined, and how the choice is made

- **Files:** the 27 files of `028c3f8` (BEACON baseline, Idea C training and evaluation, 5-crop DeepFocus script, `bundle_ideac/`, their logs, `GPU_SOTA_RESULTS.md`) were taken unchanged; `git diff 028c3f8` on those paths was empty, and no file of `979b1fe` was modified or removed by the import. `GPU_SOTA_RESULTS.md` was then corrected (note at its top).
- **Pool (61 candidates, fixed before any unified number was computed):** the 40 bounded-jump candidates of `979b1fe` in their committed order (§12a), then the 21 Idea C → PhysicsAFAS candidates of `028c3f8` sorted by name. The 2 pure Idea C variants (no PhysicsAFAS) are not in the pool.
- **Choice:** for each of the 7 acquisition sessions and each step cap separately, the candidate with the most exact successes on the other 6 sessions; ties go to the earlier candidate. The left-out session is then scored with that candidate.

### 13b. Result (replay §14a–§14d)

| Start set | System | Cap 50 | Cap 25 | Cap 15 |
|---|---|---:|---:|---:|
| all 25,346 | **Unified, 61 candidates** | **0.9830** | **0.9084** | **0.7229** |
| | `979b1fe`, 40 candidates | 0.9830 | 0.9238 | 0.7003 |
| | `028c3f8` Idea C, 21 candidates | 0.9667 | 0.9154 | 0.7229 |
| | `66c8736`, 10 candidates | 0.9739 | 0.9233 | 0.6827 |
| seed-0 2,560 | Unified | 0.9859 | 0.9297 | 0.7570 |
| interior 13,730 | Unified | 0.9871 | 0.9168 | 0.7326 |
| seed-0 interior 1,393 | Unified | 0.9899 | 0.9375 | 0.7674 |

The other systems on the three smaller start sets are in replay §14a.

**Which candidate each fold picks (replay §14c):**

| Cap | Different picks over 7 folds | Picks |
|---:|---:|---|
| 50 | 1 | `restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2` (bounded-jump CNN with restart) in all 7 |
| 25 | 4 | `ideac:rst4j:pm2:g2:c2:me3` in 4 sessions; bounded-jump CNN (`...:clip2`) for 2026-08-24; `ideac:3j:pm2:g1:c4:def` for 2026-08-27; `ideac:rst4j:p2:g2:c3:me3` for 2026-10-08 |
| 15 | 3 | `ideac:6j:p2:g1:c4:def` in 5 sessions; `ideac:5j:p2:g1:c4:def` for 2026-08-24; `ideac:5j:p2:g1:c3:def` for 2026-10-29 |

**Why cap 25 drops.** In 2 of 7 folds the Idea C candidate that won on the other 6 sessions did worse on the left-out session than the bounded-jump CNN that `979b1fe` picks there: 2026-08-27, 0.6598 vs 0.7922 (2 volumes); 2026-10-08, 0.8033 vs 0.8622 (7 volumes). Gains in 2026-04-03, 2026-10-29 and 2026-10-31 do not make up for it. At cap 25 the two families are close on the training sessions (for 2026-08-27: 22,556 vs 22,316 successes), so the choice between them is not stable across folds.

**Paired bootstrap, all 25,346 starts** (per-volume exact success, unified minus the other, in points; 95% interval from 10,000 paired resamples of the 40 volumes; it must stay above 0 to count as better). All 4 start sets × 11 comparisons are in replay §14d.

| Unified minus | Cap 50 | Cap 25 | Cap 15 |
|---|---|---|---|
| `979b1fe` (40 candidates) | 0.00 (identical picks) | −1.23 (−3.55 to +0.56), spans 0 | +1.76 (−0.48 to +3.91), spans 0 |
| `028c3f8` Idea C (21) | +1.50 (+0.38 to +3.06) | −0.33 (−0.87 to +0.00), spans 0 | 0.00 (identical picks) |
| `66c8736` (10) | +0.94 (+0.37 to +1.78) | −0.95 (−3.34 to +1.07), spans 0 | +4.35 (+1.76 to +6.81) |
| PhysicsAFAS, LOSO thresholds | +5.98 (+2.74 to +9.87) | +2.47 (−0.11 to +5.06), spans 0 | +13.21 (+9.38 to +17.04) |
| RL + return-to-best | +9.84 (+5.68 to +14.88) | +9.78 (+5.55 to +14.82) | +20.27 (+14.78 to +25.87) |
| Iterated pure CNN, best of 8 | +69.95 (+58.92 to +80.26) | +65.63 (+55.38 to +75.56) | +54.81 (+45.02 to +64.52) |
| MAPFoSt + return-to-best | +81.19 (+74.96 to +86.29) | +75.45 (+68.54 to +81.54) | +62.43 (+53.84 to +70.51) |
| BEACON, plain | +74.34 (+69.44 to +79.43) | +80.09 (+75.33 to +84.50) | +72.86 (+65.16 to +79.91) |
| BEACON + return-to-best (normvar) | +73.30 (+68.47 to +78.39) | +78.85 (+74.10 to +83.29) | +72.77 (+65.04 to +79.82) |
| BEACON + return-to-best (lmin_ms) | +72.76 (+68.15 to +77.65) | +78.48 (+73.73 to +82.90) | +72.50 (+64.66 to +79.63) |

Two checks that the wiring is right: at cap 15 the unified picks equal the Idea C picks, and the interval against `66c8736` reproduces `028c3f8`'s +4.35 (+1.76 to +6.81); at cap 50 the picks equal `979b1fe`'s and the difference is exactly 0.

### 13c. Stop-confidence flag for the unified controller (replay §14e)

Same two signals as §10d, from frames the episode paid for: **peak not verified** (the stop point lacks 6 acquired axis neighbours with a lower focus score) and **model disagrees** (the stop point is ≥ g grid steps from the last model target: the last CNN jump target for CNN candidates, the last Idea C posterior estimate rounded to the grid for Idea C candidates). For each left-out session the rule with the best F1 for far failures (final L1 ≥ 2) is chosen using that session's own chosen candidate on the other 6 sessions only (stricter than §10d, which used each training volume's own pick).

**Read first:** the Idea C counts (cap 25: 38 of 40 volumes; cap 15: all 40) come from a re-run, not from the run behind the success rates. The Idea C embedding cache of `028c3f8` was not kept, so `ideac_stopflag.py` rebuilt it from the committed FP16 ONNX bundle. Per candidate and cap, the per-volume success counts differ by 1 to 45 episodes in total (sum of absolute per-volume differences, out of 25,346); the net change in successes is between −17 and +15 (`logs/stopflag_ideac_check.json`). The cap-50 counts come from the stored bounded-jump episodes and are exact (their success counts match `pervolume_all_configs` for all 3,600 candidate × cap × volume rows).

| Cap | Episodes that fail | Rule chosen leave-session-out | Flagged | Precision (failures among flagged) | Recall (failures flagged) |
|---:|---|---|---:|---:|---:|
| 50 | 431 of 25,346 (1.70%) | mixed: peak not verified, model disagrees g = 3, or both, by fold | 22.3% | 0.002 | 0.032 |
| 25 | 2,329 (9.19%; headline run 2,322) | peak not verified (6 folds), model disagrees g = 4 (2026-08-27) | 12.8% | 0.360 | 0.502 |
| 15 | 7,034 (27.75%; headline run 7,023) | model disagrees, g = 4 (all 7 folds) | 29.8% | 0.531 | 0.569 |

- **At cap 50 the flag does not work for this controller.** Peak not verified flags only 0.3% of stops (precision 0.328, recall 0.051). Under `66c8736` it flagged 1.2% with precision 0.846. Most likely reason (from the counts, not tested separately): this rule flags every episode that leaves the area, and under `66c8736` 232 of the 661 cap-50 failures were left-area episodes; the jump limit cuts those to 11. What remains are mostly wrong stops at verified local peaks (420; in `66c8736`, 418 of its 429 wrong stops sat in 4 volumes with large false-maximum basins, §12b). The model-disagreement rules either flag almost half of all stops (g = 2: recall 0.944 at 44.3% flagged) or catch almost none (g = 4: recall 0.039).
- **Per fold at cap 50 (replay §14f):** the fold whose rule is "peak not verified" (2026-10-08) holds 300 of the 431 failures and flags 33 stops, 6 of them failures; in 2026-08-27 the g = 3 rule flags 621 stops and catches 1 of 110 failures.
- **Cap 25:** a flagged stop is a failure 36% of the time (base rate 9.2%) and the flag catches 50% of failures.
- **Cap 15:** a flagged stop is a failure 53% of the time (base rate 28%) and the flag catches 57% of failures. The signal is the Idea C estimate: the stop point is ≥ 4 grid steps from where the last vote put the optimum. "Peak not verified" alone fires on 71% of cap-15 stops, because 15 acquisitions rarely leave room to acquire all 6 neighbours.
- **Bug fixed after the first Wave-4 commit (`bed499e`):** the first version of `ideac_stopflag.py` compared the Idea C estimate (start-relative coordinates) with the absolute stop position, which inflated every "model disagrees" count for Idea C. The counts above are from the corrected re-run.
- The `66c8736` flag tables (§10d, replay §12) are unchanged and still describe `66c8736` only.

### 13d. Live demo, bundle size and reproduction

- **`live_demo.py` runs the `979b1fe` controller, not Idea C.** For the demo volume's session (2026-10-29) the unified controller uses the same candidate at cap 50 (`...:clip2` with restart), but at cap 25 it uses `ideac:rst4j:pm2:g2:c2:me3` and at cap 15 `ideac:5j:p2:g1:c3:def`, which the demo does not run. A live Idea C demo would need its own recorded reference, because the FP16 re-run is not bit-identical to the logged Idea C episodes (§13c). Result on this commit: 9 of 9 episodes match the logged outcome, steps and final distance; exit 0.
- **Size:** `bundle/` 33.8 MB (7 CNNs + demo frames), `bundle_ideac/` 14.67 MB, `logs/` 3.1 MB.
- **Reproduce:** `python3 spikes/3.25-sem-fastgym/replay.py --replay` prints §14 (standard library only; 4.6 s wall). The flag logs are rebuilt with `python ideac_stopflag.py v35 --repo <checkout>` (seconds) and `python ideac_stopflag.py ideac --repo <checkout> --work <scratch> --workers 11` (31 min on 11 CPU cores; needs the dataset, numpy, scipy, onnx, onnxruntime, opencv).

## 14. Wave 4 B1 (2026-12-15): drift-seam forensics, failure classification & clock audit (replay §15)

**Post-hoc label:** every table in §14 uses the known optimum and/or the recording order (`dataset_labels.csv` row index). Neither is ever an input to any controller or model. `seam_cache.py` reads only raw micrograph PNGs via `GridImages` and never opens `dataset_labels.csv`.

### 14a. Full 40-volume seam map & cap-50 wrong-stop classification

Pairwise DoG band-pass (σ = 2.0 − σ = 12.0 px) Hann-windowed `cv2.phaseCorrelate` across all **67,326** recorded lattice neighbour pairs (`seam_cache.py --workers 6`, 321.2 s):
- **Reliable (`r >= 0.5`):** 8,041 pairs (11.94%); dropped (`r < 0.5`): 59,285 pairs.
- **Usable (`r >= 0.3`):** 22,874 pairs (33.97%); dropped (`r < 0.3`): 44,452 pairs.
- **Failed (non-finite):** 0 pairs.
- **E10 lattice false peaks (all 40 volumes):** 141 non-optimum 6-neighbour maxima (106 axis-only, 35 also 26-neighbour maxima).

Re-running the cap-50 headline (`restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2`, 24,915 exact successes, 420 wrong stops, 11 left-area) with stop positions logged (`logs/cap50_stop_positions.csv.gz`, recomputed in replay §15a–b):

| Wrong-stop class (post-hoc; uses optimum & recording order) | Count | Share | Notes |
|---|---:|---:|---|
| `seam_trap` (recorded neighbour shift ≥ 12 px, `r >= 0.3`, `\|dt\| >= 50`) | 407 | 96.9% | 395 at 3 main outer-shell traps: `vol_21 (-1,-4,1)` (232; 26.85 px, `r=0.871`, `dt=-269`), `vol_16 (1,4,-2)` (109; 26.80 px, `r=0.743`, `dt=-355`), `vol_24 (4,0,0)` (54; 33.88 px, `r=0.486`, `dt=-539`); plus `vol_14 (2,0,0)` (7; 78.94 px), `vol_21 (-2,-3,1)` (3; 16.95 px), `vol_22 (0,-1,4)` (2; 16.87 px) |
| `axis_only_peak` (6-nb peak, not 26-nb peak, non-seam) | 8 | 1.9% | `vol_21 (1,-1,-1)` (6), `vol_24 (3,0,-4)` (2) |
| `other` (not 6-nb peak / budget exhausted) | 5 | 1.2% | All 5 in `vol_13` (budget problem, mean 46.98 steps) |
| **Total cap-50 wrong stops** | **420** | **100.0%** | Verified exact match against `pervolume_all_configs.csv.gz` |

Unmodified 8-bit micrographs (`vmin=0, vmax=255`, zero contrast stretch or pixel overlays) showing the true optimum, inner neighbour across the seam, and trap for `vol_21`, `vol_16`, and `vol_24` are saved in `figures/seam_traps_unmodified.png`.

### 14b. B1 Claims 1–3 (pass bars: Spearman ρ ≥ 0.60 and AUC ≥ 0.90 over the 27 shell-ordered volumes)

| Claim (post-hoc; uses optimum & recording order) | Verdict | Measured value |
|---|---|---|
| Claim 1: traps sit on seams | **PASS** | 395 of 420 wrong stops at the 3 main traps (407 total `seam_trap`); inner-neighbour shifts 26.8–33.9 px (`dt` −269 to −539 frames) vs 0.1–7.7 px at 7 reference optima |
| Claim 2 (K2): outer-shell score inversion predicts failures (27 shell-ordered vols) | **FAIL** | Spearman ρ = +0.5662 (95% CI +0.223 to +0.778; bar 0.60), AUC = 0.9028 (bar 0.90) |
| Claim 3: median outer-shell shift (`r >= 0.5`, full seam map) predicts failures | **FAIL** | 11 of 27 measurable (16 volumes have 0 outer-boundary pairs with `r >= 0.5`); ρ = +0.0421 (95% CI −0.548 to +0.619), AUC = 0.6250. Sensitivity at `r >= 0.3` (18/27 measurable): ρ = +0.1580 (CI −0.242 to +0.558), AUC = 0.6667 |

**Plain conclusion for Claim 3:** **the traps sit on seams; seams are common; the cause is not shown.** Volumes `vol_18` (49.6 px median shift), `vol_20` (40.9 px), and `vol_33` (40.2 px) have larger outer-shell shifts than all three trap volumes and zero cap-50 wrong stops.

### 14c. Clock Audit of every learned component (`cnn_pm2` and Idea C pair network)

To test whether learned models exploit inter-frame specimen drift as a recording-order ("clock") shortcut:
- **Part A (all 25,346 starts, matched start distance on raster `vol_01–13` vs shell-ordered `vol_14–40`):**
  - `cnn_pm2` (3-frame stacked CNN): equal-weighted `d0 = 1..9` mean residual L1 is `3.781` on raster vs `2.974` on shell-ordered (`−0.807` steps); shells 1–3 interior `3.769` vs `2.686` (`−1.083`).
  - `ideac_pm2` (Idea C C4 single-frame encoder + pair head on the same 3 frames): `d0 = 1..9` mean residual L1 is `2.857` on raster vs `2.729` on shell-ordered (`−0.129`); shells 1–3 interior `2.781` vs `2.425` (`−0.356`).
- **Part B (causal phase-registration intervention on all 2,560 Day-0 seed-0 starts):** register `p − 2z` and `p + 2z` to `p` via DoG band-pass Hann-windowed `cv2.phaseCorrelate` whenever `r >= 0.3` (`451` of `2,560` triplets have ≥ 1 registered frame: `301` with 1, `150` with 2; `2,109` dropped at `r < 0.3`). Frames are shifted by **exact integer pixels** (`round(dx), round(dy)`, `INTER_NEAREST`) before taking the 320×320 centre crop so zero bilinear interpolation blur is introduced (a preliminary sub-pixel bilinear test dropped `log(Laplacian)` by −0.78 on a 0.4 px shift, mimicking defocus blur). Positive delta (`reg − raw`) means error gets *worse* when drift shift is removed:

| Model | Subset (2,560 seed-0 starts; integer-pixel registration) | n | Res L1 (raw → reg) | Δ Res L1 (95% CI) | Δ Cont L1 (95% CI) |
|---|---|---:|---|---:|---:|
| `cnn_pm2` | All seed-0 | 2,560 | 3.620 → 3.645 | +0.0242 (+0.008 to +0.041) | +0.0151 (+0.002 to +0.029) |
| `cnn_pm2` | Raster registered (`r >= 0.3`, control) | 73 | 2.959 → 2.959 | +0.0000 (−0.041 to +0.041) | −0.0095 (−0.024 to +0.006) |
| `cnn_pm2` | Shell-ordered registered (`r >= 0.3`) | 378 | 3.722 → 3.886 | **+0.1640 (+0.056 to +0.275)** | **+0.1039 (+0.015 to +0.197)** |
| `cnn_pm2` | Shift < 3 px | 244 | 3.811 → 3.840 | +0.0287 (−0.025 to +0.078) | −0.0034 (−0.039 to +0.030) |
| `cnn_pm2` | Shift ≥ 10 px | 73 | 3.164 → 3.616 | **+0.4521 (+0.137 to +0.767)** | **+0.2919 (+0.015 to +0.562)** |
| `cnn_pm2` | Shift ≥ 15 px | 37 | 3.730 → 4.027 | +0.2973 (−0.162 to +0.757) | +0.1749 (−0.253 to +0.587) |
| `cnn_pm2` | Shell-crossing registered | 264 | 3.947 → 4.129 | **+0.1818 (+0.049 to +0.318)** | **+0.1184 (+0.007 to +0.230)** |
| `ideac_pm2` | All seed-0 | 2,560 | 3.209 → 3.209 | −0.0004 (−0.006 to +0.005) | −0.0036 (−0.006 to −0.001) |
| `ideac_pm2` | Raster registered (`r >= 0.3`, control) | 73 | 3.822 → 3.836 | +0.0137 (+0.000 to +0.041) | +0.0002 (−0.001 to +0.002) |
| `ideac_pm2` | Shell-ordered registered (`r >= 0.3`) | 378 | 3.611 → 3.606 | −0.0053 (−0.045 to +0.032) | **−0.0245 (−0.041 to −0.009)** |
| `ideac_pm2` | Shift ≥ 10 px | 73 | 2.986 → 2.877 | −0.1096 (−0.247 to +0.027) | **−0.0816 (−0.149 to −0.015)** |
| `ideac_pm2` | Shift ≥ 15 px | 37 | 3.865 → 3.622 | **−0.2432 (−0.460 to −0.054)** | −0.1112 (−0.234 to +0.014) |

**What this shows honestly:**
- **The 3-frame stacked CNN (`cnn_pm2`) is consistent with partial clock reading.** Removing pixel displacement between its 3 stacked channels changes residual L1 by **+0.452** (start-bootstrap 95% CI `+0.137 to +0.767`) on shifts ≥ 10 px (`n=73`), `+0.297` (`−0.162 to +0.757`, spans 0) on shifts ≥ 15 px (`n=37`), and `+0.182` (`+0.049 to +0.318`) on shell-crossing triplets, while leaving raster (`+0.000`) and `< 3 px` (`−0.003` cont L1) controls unchanged. In an independent read-only verification re-run (not recomputed by `replay.py`), restricting shifts ≥ 10 px to the `n=61` rows whose shift stays inside the 34 px crop margin gives `+0.393` (start-bootstrap `+0.033 to +0.738`, volume-bootstrap `−0.021 to +0.943`, which spans 0); on shifts ≥ 15 px, the `n=25` within-margin rows change by `+0.080` (`−0.480 to +0.640`) vs `+0.750` on the `n=12` beyond-margin rows. Over all 2,560 starts the mean shift is modest (`+0.024` L1) because only 73 starts have shifts ≥ 10 px at `r >= 0.3`, so most of `cnn_pm2`'s accuracy still comes from defocus/astigmatism blur rather than clock reading.
- **Idea C (`ideac_pm2`) shows no measurable loss when shift is removed.** Because Idea C encodes each frame independently into a C4-equivariant embedding (never stacking channels pixel-aligned), removing drift shift changes residual L1 by `−0.110` (`−0.247 to +0.027`, spans 0) on shifts ≥ 10 px (`n=73`) and `−0.243` (`−0.460 to −0.054`) on shifts ≥ 15 px (`n=37`). However, in the same independent read-only verification re-run (not recomputed by `replay.py`), 8 of those 9 steps of improvement on shifts ≥ 15 px come from 12 rows whose shift exceeds the 34 px crop margin (35–72 px from `vol_14`, `vol_18`, `vol_20`, where `BORDER_REFLECT_101` mirrored pixels enter the 320 px crop in `seam_forensics.py:958–971`; mean `−0.667`), while the 25 within-margin rows change by `−0.040` (`−0.240 to +0.160`). The data therefore supports that Idea C suffers no measurable loss when shift is removed, rather than proving a pure shift-removal gain inside the crop margin.

### 14d. Drift-aware reporting (next to official scores; never replacing them)

- **Cap-50 sharpness regret** `(score(0,0,0) − score(q)) / score_range` across the 25,335 stopped episodes (11 `left_area` episodes excluded): all stops mean **0.00288**; 420 wrong stops mean **0.1735** (median 0.1419); 395 main traps mean **0.1697** (median 0.1419).
- **Exact success by start shell** (`979b1fe` LOSO; equals unified headline at cap 50):
  - Cap 50: official all starts **0.9830** (24,915/25,346) | shells 0–3 **0.9930** (13,624/13,720) | outer shells 4–5 **0.9712** (11,291/11,626).
  - Cap 25: official all starts **0.9238** (23,415/25,346) | shells 0–3 **0.9713** (13,326/13,720) | outer shells 4–5 **0.8678** (10,089/11,626).
  - Cap 15: official all starts **0.7003** (17,749/25,346) | shells 0–3 **0.8022** (11,006/13,720) | outer shells 4–5 **0.5800** (6,743/11,626).

### 14e. Pre-registered B2 go/no-go gate disclosure

Checking the B2 stop audit (`r >= 0.3`, `tau in {12, 18}` px, acquired axis neighbours only) on the cap-50 headline trace:
- **Traps fired:** **395 / 395 (100.0%)** (`54` in `0.3 <= r < 0.5`, all `vol_24` at `r = 0.486`).
- **Successful stops fired:** **1,315 / 24,915 = 5.28% episode-weighted** (identical for `tau = 12` and `tau = 18`; **2.50% macro** across volumes), **missing the pre-registered `<= 5.00%` episode-weighted gate by 0.28% (70 episodes)**.
- **Cause:** **0 / 23,600 (0.00%)** false triggers across 39 of 40 volumes; all **1,315** come from one 11×11×11 volume (`vol_14`), whose true optimum `(0,0,0)` has **20.00 px** real drift to `(-1,0,0)` across 22 frames (`r = 0.497`).
- By coordinator decision, B2 was run as a labelled ablation with **zero post-hoc threshold edits** (`r >= 0.3`, `tau in {12, 18}`, `k in {2, 3}` untouched) and this 5.28% miss is disclosed verbatim here and in replay §15.

---

## 15. Wave 4 B2 (2026-12-15): seam-aware stop audit & inward restart — labelled ablation only (replay §16)

**Status: NAMED ABLATION ONLY — DOES NOT REPLACE THE `ee85bc8` HEADLINE (0.9830 / 0.9084 / 0.7229).** B2 **fails** strict 7-fold LOSO pass bars 1 and 2 (3 of 5 bars pass, 2 fail).

**Required caveats:**
1. The seam-audit mechanism was designed after inspecting all 40 volumes; only `tau in {12, 18}` px and `k in {2, 3}` steps are chosen leave-session-out.
2. Although the `seam:` wrapper uses ONLY frames already acquired in the episode's own image store (zero hidden frames, zero wall/synthesised-frame detector, zero recording-order or lattice-size inputs), large neighbour shifts occur primarily at shell-recording seams, so B2 reads recording order indirectly through specimen drift shifts.
3. The 4 pre-registered candidate spec names (`seam:t{12,18}:k{2,3}:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2`) were committed in `f1fa3e0` (2026-12-15 17:40:49 +0100) before any B2 run or result file existed.

### 15a. 44-candidate 7-fold LOSO (`40` bounded-jump + `4` `seam:`) vs 40-candidate pool (replay §16a–c)

| Cap | 40-cand LOSO exact (succ) | 44-cand LOSO exact (succ) | Net | Wrong stops | Left-area | Steps | Bootstrap diff pts (95% CI) |
|---:|---|---|---:|---|---|---|---:|
| 50 | 0.9830 (24,915) | **0.9833 (24,923)** | **+8** | 420 → 413 | 11 → 10 | 29.56 → 29.78 | +0.03 (−1.38 to +1.28) |
| 25 | 0.9238 (23,415) | **0.9249 (23,443)** | **+28** | 1,831 → 1,859 | 100 → 44 | 22.23 → 22.48 | +0.14 (−0.13 to +0.47) |
| 15 | 0.7003 (17,749) | **0.7003 (17,749)** | **+0** | 7,390 → 7,390 | 207 → 207 | 14.52 → 14.52 | +0.00 (0.00 to 0.00) |

**Why strict LOSO fails despite a strong in-sample candidate (`seam:t18:k3` = 0.9938 all-40, NOT held-out):**
- In-sample across all 40 volumes (not held-out): `t12:k2` = 0.9834 (24,925), `t12:k3` = 0.9903 (25,101), `t18:k2` = 0.9869 (25,013), `t18:k3` = **0.9938** (25,189; `+274`, rescuing `vol_21` 241→124, `vol_16` 109→2, `vol_24` 56→2, worst volume `vol_18` −5). Running the seam audit before the CNN re-check preserves `vol_21`'s step budget, allowing `k=3` to escape `vol_21`'s trap basin.
- **Per-fold picks at cap 50:** 6 of 7 folds pick `seam:t18:k3`, including thin fold `2026-08-27` (`vol_16, vol_17`; training `23,734`, left-out exact `0.9979`, `vol_16` wrong stops **109 → 2**).
- **Thin fold `2026-10-08` (`vol_18..24`, holding out BOTH `vol_21` and `vol_24`):** only `vol_16` remains as a trap volume in training, where `seam:t12:k2` wins by +2 successes over `k=3` (109 vs 107 on `vol_16`; training `20,221`). Scored on left-out `vol_21`, jumping only `k=2` steps inward lands inside `vol_21`'s trap basin and skips the CNN re-check, raising `vol_21` wrong stops from **241 → 392 (−151 successes)** and holding the fold to `0.9218` (4,704/5,103). That single thin-fold selection flip cancels nearly all of the `+162` gains on `vol_16` (+107) and `vol_24` (+55).

### 15b. Key per-volume cap-50 counts, `vol_14` impact, and trigger rate by shell (replay §16d–e)

| Volume | Session | Cap-50 LOSO pick | Successes (delta) | Wrong stops | Mean steps |
|---|---|---|---:|---:|---:|
| `vol_21` | 2026-10-08 (thin) | `seam:t12:k2` | 488 → 337 (−151) | 241 → 392 | 39.27 → 34.36 |
| `vol_16` | 2026-08-27 (thin) | `seam:t18:k3` | 620 → 727 (+107) | 109 → 2 | 40.17 → 41.65 |
| `vol_24` | 2026-10-08 (thin) | `seam:t12:k2` | 672 → 727 (+55) | 56 → 2 | 25.29 → 24.79 |
| `vol_13` | 2026-04-03 | `seam:t18:k3` | 338 → 338 (+0) | 5 → 5 | 46.98 → 46.98 |
| `vol_14` | 2026-08-24 | `seam:t18:k3` | 1,315 → 1,315 (+0) | 7 → 7 | 31.71 → 37.73 (+6.02) |
| `vol_01–13` (raster) | 3 sessions | `seam:t18:k3` | fails 5 → 5 (+0) | — | — |

On `vol_14` (the sole contributor to the 5.28% successful-stop false trigger), B2 loses **0 successes** (1,315 → 1,315; the `s1 >= s2` comparison returns to the unique global optimum `(0,0,0)`) at a cost of **+6.02 mean acquisitions** (`31.71 → 37.73`).

**Trigger rate by start shell (cap-50 LOSO; total 1,688 / 25,346 = 6.66%, restarted 1,681 = 6.63%, 0 failed registrations):**
- Shell 0: `1 / 40` (2.50%) | Shell 1: `29 / 1,040` (2.79%) | Shell 2: `131 / 3,920` (3.34%) | Shell 3: `349 / 8,720` (4.00%) | Shell 4: `787 / 10,422` (7.55%) | Shell 5: `391 / 1,204` (32.48%, driven by `vol_14`).
- By response band: **1,187** triggers fell in `0.3 <= r < 0.5` and **501** in `r >= 0.5`.

### 15c. All 5 B2 pass bars, shuffled-cache mutation test & 640-episode live `SEMSimulator` check (replay §16f)

| Check | Verdict | Measured value |
|---|---|---|
| Bar 1: Cap-50 44-cand LOSO ≥ 24,995 (98.62%, +80) | **FAIL** | 24,923 (0.9833, net +8; below abort threshold +40) |
| Bar 2: `vol_24 <= 10`, `vol_16 <= 70`, `vol_21 <= 241`, max vol loss ≤ 5 | **FAIL** | `vol_24 = 2`, `vol_16 = 2`, **`vol_21 = 392`**, worst loss **`vol_21` (−151)** |
| Bar 3: No loss at caps 25 & 15 (95% CI not entirely < 0) | **PASS** | Cap 25: +28 (CI −0.13 to +0.47 pts); Cap 15: +0 (CI 0.00 to 0.00) |
| Bar 4: `vol_01–13` cap-50 failures ≤ 10 | **PASS** | 5 failures (baseline 5) |
| Bar 5: Live real `SEMSimulator` (640 eps/spec, on-the-fly registration) diffs ≤ 1% | **PASS** | **0 / 640 (0.00%)** mismatches on all 4 specs (`t12:k2` 0.9906, `t12:k3` 0.9953, `t18:k2` 0.9906, `t18:k3` 0.9953; 0 differing starts in 2,560 live episodes) |
| Mutation test: cross-volume shuffled seam cache (`vol_i -> vol_{(i+13)%40}`) | **PASS** (for this shuffle) | All 4 specs drop to exact baseline **24,915 (0.9830, delta +0)** under the committed `+13` cross-volume shuffle; in an independent read-only verification re-run (not recomputed by `replay.py`), a same-session shuffle (`+1` volume within session) retains `+55` to `+57` in-sample successes (`t12:k2` `+57`, `t12:k3` `+57`, `t18:k2` `+55`, `t18:k3` `+55`; primarily `vol_24` `+55` receiving `vol_18`'s map at the shared shell-4 edge `(4,0,0)–(3,0,0)`), which further supports the label that B2 reads shell-boundary recording order indirectly |

**Reproduce §14–§15:** `python spikes/3.25-sem-fastgym/seam_cache.py --workers 6` (321 s), `python spikes/3.25-sem-fastgym/seam_forensics.py --workers 6` (234 s), `python spikes/3.25-sem-fastgym/experiments.py run --workers 6 --caps 50 25 15 --specs seam:ALL` (152 s), `python spikes/3.25-sem-fastgym/experiments.py export` (123 s), `python spikes/3.25-sem-fastgym/seam_b2_eval.py --workers 6` (1,387 s including 2,560 live `SEMSimulator` episodes), and `python3 spikes/3.25-sem-fastgym/replay.py --replay` (stdlib only, < 10 s).

## 16. System-1 typed decision head (commit `b2a1ae4`; replay: `replay_jev.py --replay`)

**What it is.** One controller that, at each step cap, routes every start either to the bounded-jump CNN controller (`979b1fe`) or to the Idea C pair network → PhysicsAFAS (`028c3f8`), and then reports a calibrated probability that its own stop is wrong. Routing is a gradient-boosted tree over start-frame features (55 features with 3 start frames, 31 with 2). The stop-confidence heads are a blend of logistic regression and boosted trees, calibrated inside the training sessions. All models are fitted with the same strict 7-fold leave-session-out split as §13: each left-out session is scored by models that never saw it. The bundle (`models/jev_system1_loso.json.gz`) is 74.4 KB for all 7 folds × 3 caps. No model reads the optimum, the grid size or the recording order directly.

**Scope of claim (verbatim from `logs/jev_system1_results.json`):** "Matches the better static controller at every cap with one unified routing mechanism; fixes ee85bc8 cap-25 dip without claiming statistically significant gains over per-cap static oracles."

### 16a. Exact-optimum success, all 25,346 starts (every episode executed; replay §1)

| System (strict 7-fold leave-session-out) | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| `979b1fe` bounded-jump CNN (40 candidates) | 0.9830 (24,915) | 0.9238 (23,415) | 0.7003 (17,749) |
| `028c3f8` Idea C (21 candidates) | 0.9667 (24,502) | 0.9154 (23,202) | 0.7229 (18,323) |
| `ee85bc8` unified static choice (61 candidates; §13) | 0.9830 (24,915) | 0.9084 (23,024) | 0.7229 (18,323) |
| **System-1 typed head (`b2a1ae4`)** | **0.9830 (24,915)** | **0.9300 (23,572)** | **0.7231 (18,328)** |

- **Cap 50:** the head routes 0.01% of starts to Idea C, so it equals `979b1fe` exactly (difference 0).
- **Cap 25:** +548 successes over `ee85bc8` (+1.67 points per volume, 95% interval +0.37 to +3.38), so the §13 cap-25 dip is removed. Against `979b1fe` alone it is +0.44 points (−0.38 to +1.21, spans 0).
- **Cap 15:** level with Idea C and `ee85bc8` (+5 successes, +0.01 points, −0.95 to +0.97, spans 0); +1.77 points over `979b1fe` (+0.17 to +3.34).
- On the 14 volumes of sessions 2026-10-08 and 2026-10-29 (10,206 starts, the Test-14 development set of `pcp_fusion/RESULTS.md`) the head reaches 0.9706 / 0.9213 / 0.6619.
- Idea C runs from the committed FP16 bundle (`bundle_ideac/`), which differs from the FP32 log of `028c3f8` by 1 to 12 episodes in 8 of 21 fold × cap cells; the replay reports both.

### 16b. Stop confidence: with and without the drift-seam features (replay §4)

Failure = the stop is not the exact optimum. Each row is strict leave-session-out over all 25,346 episodes of that cap.

| Cap | Failures | AUROC, full head (45 features, includes 5 seam features) | AUROC, no-seam head (40 features) | AUROC, one-feature seam-shift rule | Full head: flagged / precision / recall |
|---:|---:|---:|---:|---:|---|
| 50 | 431 (1.7%) | 0.984 | 0.697 | 0.918 | 6.9% / 0.246 / 0.993 |
| 25 | 1,774 (7.0%) | 0.911 | 0.761 | 0.473 | 5.0% / 0.907 / 0.652 |
| 15 | 7,018 (27.7%) | 0.900 | 0.826 | 0.433 | 14.0% / 0.945 / 0.478 |

- **Read the seam features with §14–§15 in mind.** The 5 seam features are phase-correlation shifts between acquired neighbour frames. On these shell-recorded volumes large shifts sit at recording-order seams, so the features read recording order indirectly and may not exist on a live microscope. At cap 50 a single seam-shift threshold already reaches AUROC 0.918; most of the full head's 0.984 at cap 50 comes from that signal. Without seam features the head reaches 0.697 / 0.761 / 0.826.
- **Flag rate is pooled.** The ≤ 15% flag-rate limit holds for rates pooled over all sessions. Inside one session it does not: at cap 50 the full head flags 1,302 of 2,662 episodes (48.9%) of session 2026-08-24 (replay §4b).
- **Latency:** the head alone takes 0.37 ms mean per call on 1 CPU thread (logged, not re-timed by the replay). It does not include the CNN / Idea C ONNX encoders and the phase-correlation features (about 300–400 ms per call, mostly paid by the arms anyway).

### 16c. Checks and reproduction

- `python3 spikes/3.25-sem-fastgym/replay_jev.py --replay` (standard library only, about 2 s of CPU, CPU cap 15 s): verifies the SHA-256 of 5 files (bundle, `logs/jev_episodes.csv.gz`, two per-volume logs, `logs/jev_system1_results.json`), recomputes every count and stop-confidence metric from the 76,038 executed episodes, and exits 1 on any mismatch or failed bar.
- Executed parity: running the one routed controller end to end over all 76,038 episodes gives the same route, outcome, step count and final distance as the chosen arm run alone, with 0 differences at every cap (`unified_execution_parity` in the results JSON; recorded, not re-run by the replay).
- Full re-run: `python3 spikes/3.25-sem-fastgym/jev_system1.py build-cache`, then `train-eval`, `bench-latency` and `live-check` (needs the dataset, the upstream clone, numpy, scikit-learn, OpenCV and onnxruntime; arguments in the script's docstring).

## 17. Unified 3-regime controller and fairness controls (2026-12-16; replays listed per row)

This section only adds rows; no earlier number changes. Test-14 = vol_18..vol_31 (2 sessions, 10,206 starts), development, not blind — excluded from hand-off tuning only. Full-40 = all 25,346 starts. Exact-optimum success at caps 50 / 25 / 15.

### 17a. New rows

| Method | Test-14 | Full-40 | Replay |
|---|---|---|---|
| BEACON GP-BO + return-to-best (its best variant, §13) | 25.15 / 14.83 / 3.65% | 24.32 / 13.82 / 3.59% | `replay.py` §14a; Test-14 by `submission_pack/make_figures.py` |
| Upstream RL + return-to-best (trained on all 40 volumes) | 88.17 / 80.69 / 47.22% | 87.82 / 81.38 / 51.95% | `replay.py` §14a |
| Upstream RL → same PhysicsAFAS polish (pre-registered control) | 90.74 / 82.51 / 47.49% | 92.07 / 84.34 / 53.05% | `fairness_rl_polish/replay_rl_polish.py` |
| PCP-C3 → PhysicsAFAS polish (0 neural weights) | 94.54 / 92.55 / 79.39% | 96.14 / 94.84 / 84.58% | `pcp_fusion/replay_pcp_fusion.py` |
| **Unified 3-regime controller** | **97.06 / 92.55 / 79.39%** | **98.30 / 94.84 / 84.58%** | `unified_3regime/replay_unified_3regime.py` |

- **Unified 3-regime controller** (`unified_3regime/`): one controller that reads the total step budget before its first move; below 38 it runs the polish, at 38 or more System-1. Each cap's arm is the one with more successes on the 26 training volumes. Disclosures: the regime target was stated after the Test-14 results of both arms were known; dropping vol_14 from the 26 training volumes flips the cap-50 choice to polish; the 38-step cut is System-1's existing cap-bucket boundary, a convention, not chosen from data.
- **RL + same polish** (`fairness_rl_polish/`, pre-registered in `PREREG.md`, one run): same polish, hand-off rule and 1-step reserve as PCP-C3 → polish. RL minus PCP-C3 → polish on Test-14: −3.80 / −10.04 / −31.90 points (14-volume bootstrap, intervals −7.10 to −1.12, −15.79 to −5.64, −38.94 to −24.76; all below 0). The polish adds +2.57 / +1.82 / +0.27 points after RL and +9.19 / +8.33 / +4.17 after PCP-C3. RL's return-to-best re-run with PhysicsAFAS's `lmin_ms` score gives the same Test-14 counts as the committed `rl_rtb` (8,999 / 8,235 / 4,819). The RL policy was trained on all 40 volumes (Test-14 is not held out for it) with a 50-step episode limit (caps 25 and 15 are outside its training budget).

### 17b. Recording-day cluster bootstrap (`day_cluster/day_cluster_bootstrap.py --replay`)

The volume bootstraps above treat volumes as independent. Volumes recorded on the same day share conditions, so this resamples the 7 recording days (10,000 resamples, seed 0). Statistic: pooled exact-rate difference over all episodes of the resampled days, in points (it equals the difference of the table rates; the volume-mean statistic of the other bootstraps differs, e.g. −1.39 instead of −2.16 at cap 50 for polish minus System-1).

| Full-40, A minus B | Cap 50 | Cap 25 | Cap 15 |
|---|---|---|---|
| Polish − System-1 | −2.16 (−5.49 to +0.27) | +1.84 (+0.24 to +4.81) | +12.27 (+7.12 to +19.10) |
| Polish − RL + same polish | +4.06 (+1.23 to +8.13) | +10.51 (+5.38 to +18.33) | +31.53 (+26.42 to +34.76) |
| Polish − RL + return-to-best | +8.32 (+5.65 to +12.44) | +13.47 (+9.22 to +19.78) | +32.63 (+26.84 to +36.66) |
| Unified − RL + same polish | +6.23 (+1.29 to +13.15) | +10.51 (+5.38 to +18.33) | +31.53 (+26.42 to +34.76) |
| Unified − RL + return-to-best | +10.48 (+6.02 to +16.84) | +13.47 (+9.22 to +19.78) | +32.63 (+26.84 to +36.66) |

- Polish against System-1 at cap 50 spans 0; at caps 25 and 15 it stays above 0. Every interval against either RL row stays above 0.
- Test-14 has only 2 recording days, so no interval is formed. Polish minus System-1 per day (2026-10-08 / 2026-10-29): cap 50 −5.04 / +0.00, cap 25 +1.63 / −0.78, cap 15 +21.20 / +5.21.

### 17c. Lens travel (from `fairness_rl_polish/RESULTS.md` §3)

Mean unit lattice moves per episode, Full-40: PCP-C3 → polish 56.24 / 48.85 / 32.03; RL + return-to-best 25.23 / 22.41 / 15.96; RL + same polish 31.17 / 26.18 / 16.48 (caps 50 / 25 / 15). So the polish travels 2.2x and 2.0x the distance of RL + return-to-best at caps 50 and 15, and 1.8x and 1.9x that of RL + same polish, for a similar number of acquisitions. The simulator charges one step per acquisition and zero settling time, so the extra travel costs nothing in the benchmark score; on a column where long focus or stigmator moves need settling time, a time-based budget would be needed to compare them.

## 18. DeepFocus5: purpose-trained 7-fold, 5-crop DeepFocus baseline (2026-12-16; replay: `deepfocus5_loso/replay_deepfocus5.py --replay`)

This section only adds rows. It supersedes 5 sentences above that say no DeepFocus result exists: the "**DeepFocus:**" paragraph under the headline table, the caveat "The pure-CNN baseline uses our CNNs, not DeepFocus's own network…", the §8 entry "`colab_train_deepfocus5.py` … no result committed", and the §9 entries "A purpose-built DeepFocus network" and "DeepFocus 5-crop baseline: running on Colab". Those sentences stay as they were written; the result now exists and is below. Full detail: `deepfocus5_loso/RESULTS.md`.

Upstream's `baselines/deepfocus_style.py` network (`StackedConv2D(n_z=2)`, focus pair p ± 1z, 384 px, 5-crop consensus) was trained once per left-out session on the other 6 sessions (one RTX 3090, 80,000 steps × batch 32 per fold = 32% of upstream's sample schedule; final weights, no left-out selection). Each volume is scored only with its own session's network.

### 18a. Left-out lattice 5-crop MAE per fold (grid steps per axis), next to predicting zero

| Left-out session | DeepFocus5 | Predict-zero | DeepFocus5 vs zero |
|---|---:|---:|---|
| 2026-03-29 | 1.642 | 1.714 | better |
| **2026-04-03** | **1.998** | **1.714** | **worse** |
| 2026-08-24 | 2.399 | 2.727 | better |
| 2026-08-27 | 1.991 | 2.222 | better |
| 2026-10-08 | 2.014 | 2.222 | better |
| 2026-10-29 | 1.824 | 2.222 | better |
| 2026-10-31 | 1.714 | 2.222 | better |

DeepFocus5 is worse than predicting zero in 1 of 7 folds, **2026-04-03 (1.998 vs 1.714)**.

### 18b. Closed loop, exact-optimum success at caps 50 / 25 / 15

| DeepFocus5 arm | Test-14 | Full-40 |
|---|---|---|
| Upstream loop (3 iterations, stop at last answer) | 2.20 / 2.20 / 2.20% | 3.05 / 3.05 / 3.05% |
| Leave-session-out choice of 4 loop arms (picks until-no-move + return-to-best in all 7 folds) | 28.45 / 23.19 / 12.99% | 25.85 / 22.65 / 13.57% |
| 3 iterations → the same PhysicsAFAS polish (equal-footing control) | 79.10 / 72.83 / 33.85% | 80.10 / 73.19 / 33.61% |

- On the same split and rules, our coarse-jump CNNs in the same loop reach 32.19 / 30.80 / 24.13% (Full-40, §10b), PhysicsAFAS alone 90.47 / 87.54 / 57.40%, and the unified 3-regime controller 98.30 / 94.84 / 84.58% (§17a).
- All 6 arms (also 3 iterations + return-to-best, until-no-move plain, until-no-move → polish) are in `deepfocus5_loso/RESULTS.md` §2. The 3-iteration → polish arm in this table was added after a 1-volume smoke run on vol_25 (a Test-14 volume) showed the until-no-move loop spends the budget before the hand-off; it was fixed before the 40-volume run and gives DeepFocus5 the more favourable of the two polish arms. Each polish arm skips the acquisition when a jump lands on the current point, as the loop arms do.
- Table-driven simulator only; the harness re-ran the committed `cnniter:p2:3:plain` row with 0 of 120 volume × cap rows differing. The loop reads the GPU FP32 prediction table, not the committed FP16 ONNX files (max difference 0.0048 on 16 samples per fold).
