> **Evidence level — all numbers are DEVELOPMENT (not blind):** Every reported number on Test-14 and Full-40 is a development result because Test-14 was scored 19 times, `PhysicsAFAS` thresholds were chosen on all 40 volumes (`controller.py:5-7`), and 7-fold LOSO trains across Test-14's two days.
> **Disclosed open limits:** (1) `PhysicsAFAS` design and default thresholds were chosen on all 40 volumes (`controller.py:5-7`), not fully blind. (2) Sections 1–6 evaluate upstream's in-sample `plain47_64_64_32_all40` RL checkpoint (not held out); Section 7 adds out-of-sample 5-day LODO `RL -> PhysicsAFAS polish` strictly on Train-26 (`15,140` starts); Section 8 adds the pre-registered Option 2 Test-14 out-of-sample `RL -> PhysicsAFAS polish` control (`PREREG_RLPOLISH_T14.md`, Train-26 bundle, `10,206` starts, `BLIND_LOOKS.md` row #16, `development`) plus combined Full-40 (`25,346` starts). (3) RL was trained at `max_episode_steps = 50` (caps 25 and 15 lie outside its training budget); `DeepFocus5` ran at 32% sample schedule (`~7 h/fold` needed for full schedule). (4) In the separate lag side study (`larmor_hysteresis_v2`), Test-14 was scored by v2.0 (`53e6d56`) and re-scored by v2.1 (`15b2f1d`) -> second look, not blind (`KT-1`/`KT-2`/`KT-9 = KILL`; full 19-look ledger in [`../../../BLIND_LOOKS.md`](../../../BLIND_LOOKS.md), which records why these numbers are not blind). (5) Single Hitachi SU7000, DAC ticks only (no µm/mA), unmodeled charging/contamination.

# Fairness control: RL coarse stage + the same PhysicsAFAS polish (equal-footing control; development)

**Result in one line:** with the exact same polish stage, hand-off rule and 1-step reserve, the
upstream RL policy scores 3.80 / 10.04 / 31.90 points below `PCP-C3 -> PhysicsAFAS Polish` on
Test-14 at caps 50 / 25 / 15 (all three 95% intervals below 0). Bolting the polish onto another
coarse stage does not reproduce our controller's numbers; the same polish adds far more after PCP-C3
than after RL (§5).

**Read this first: what "Test-14" means here, and two caveats that pull in opposite directions.**
- The RL policy was trained on all 40 volumes (`plain47_64_64_32_all40`) and PhysicsAFAS defaults
  were chosen while viewing all 40 volumes. So Test-14 is **not held out and not blind** for this control. It is
  reported only so the rows line up with the PCP polish track (`../pcp_fusion/RESULTS.md`). This
  favours the RL arm.
- The RL policy was trained with `max_episode_steps = 50` (`../RESULTS.md` §3). Caps 25 and 15,
  where the gaps are largest, are outside its training budget. This works against the RL arm.

## 1. Protocol

- **Pre-registered** in `PREREG.md`, committed with the controller, eval and replay code in
  `f517ed0` **before** the full run. `controllers_rl.py` and `eval_rl_polish.py` are byte-identical
  to that commit (their SHA-256 values are checked by the replay).
- **Single run**, no tuning, no re-run: one invocation of `eval_rl_polish.py`, 190 s wall on a local
  CPU (8 worker processes, `CUDA_VISIBLE_DEVICES=""`; no remote machine used).
- **Everything run before it** (none printed a success rate of a new arm):
  - Before writing `PREREG.md`: the committed `rl_rtb` re-run on `vol_01` and `vol_25` at caps 50
    and 15 to check the harness (printed only "0 diffs" for 2,144 episodes).
  - After `f517ed0`: the mechanics-only smoke test (`--smoke`: `vol_01`, all 3 caps, 12 live
    episodes), invoked twice. The first invocation crashed before any live episode because the
    first Python interpreter tried lacked `gymnasium`; the second, with the upstream clone's
    environment, printed "anchor 0 diffs of 1,029, live 0 mismatches of 12, SMOKE PASS".
- **Edits after the run:** `replay_rl_polish.py` changed after `f517ed0` only by filling in the 9
  expected SHA-256 values and one comment line; `RESULTS.md` was written after the run.
- **Arms** (full definitions in `PREREG.md`):
  - `rl_phys_polish` (the control): RL action loop as in `../experiments.py::rl_rtb`; hands off when
    `steps_remaining <= 1` or when the policy chooses STOP; every acquired frame goes to
    `PhysicsAFASController(max_excursion=6)(sim, prior=prior)`. Line for line the Stage 2 of
    `../pcp_fusion/controllers.py::PCPPhysicsPolishController.run` with `full_then_polish_r1_me6`.
  - `rl_rtb_lminms` (same-score check): `rl_rtb` with "best" = highest `lmin_ms` score (PhysicsAFAS multi-scale
    worst-axis curvature, the score the other baselines' return-to-best uses) instead of the
    policy's own `steer_lmin_s2` feature.
- **One difference that cannot be removed:** when PCP-C3 converges with budget left, it spends one
  move returning to its own best frame before the hand-off; RL's STOP has no such move.
- **Data:** all 40 volumes, all 25,346 recorded lattice starts, caps 50 / 25 / 15, on the
  table-driven simulator `FastSim` (shown identical to the real simulator in `../RESULTS.md` §6).
  Comparator rows are read from committed logs, not re-run.
- **Source of the request:** an internal fairness review asked for this control. The review text is
  not in the repository; the protocol follows the written request that cites it. `PREREG.md` (unchanged
  since its commit) calls the same-score check "G4", the review's label for it.

## 2. Exact match

"Exact match" = the episode stops at the true optimum `(0, 0, 0)`.

#### Test-14 (`vol_18..vol_31`, 10,206 starts; development, not held out, see the top)

| Method | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| **RL -> PhysicsAFAS Polish** (new control) | 0.9074 (9,261/10,206) | 0.8251 (8,421/10,206) | 0.4749 (4,847/10,206) |
| RL + return-to-best by `lmin_ms` (same-score check, new) | 0.8817 (8,999/10,206) | 0.8069 (8,235/10,206) | 0.4722 (4,819/10,206) |
| PCP-C3 -> PhysicsAFAS Polish (ours, committed) | 0.9454 (9,649/10,206) | 0.9255 (9,446/10,206) | 0.7939 (8,103/10,206) |
| RL + return-to-best by `steer_lmin_s2` (committed) | 0.8817 (8,999/10,206) | 0.8069 (8,235/10,206) | 0.4722 (4,819/10,206) |
| PhysicsAFAS alone (committed) | 0.8493 (8,668/10,206) | 0.8026 (8,191/10,206) | 0.4336 (4,425/10,206) |

#### Full-40 (25,346 starts)

| Method | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| **RL -> PhysicsAFAS Polish** (new control) | 0.9207 (23,337/25,346) | 0.8434 (21,376/25,346) | 0.5305 (13,445/25,346) |
| RL + return-to-best by `lmin_ms` (same-score check, new) | 0.8815 (22,343/25,346) | 0.8214 (20,818/25,346) | 0.5269 (13,356/25,346) |
| PCP-C3 -> PhysicsAFAS Polish (ours, committed) | 0.9614 (24,367/25,346) | 0.9484 (24,039/25,346) | 0.8458 (21,437/25,346) |
| RL + return-to-best by `steer_lmin_s2` (committed) | 0.8782 (22,259/25,346) | 0.8138 (20,626/25,346) | 0.5195 (13,167/25,346) |
| PhysicsAFAS alone (committed) | 0.8833 (22,389/25,346) | 0.8365 (21,202/25,346) | 0.5114 (12,962/25,346) |

The three committed rows match their published values exactly (`../pcp_fusion/RESULTS.md` §2–3,
`../RESULTS.md` headline table).

## 3. OOB, steps and Manhattan path length

Each cell: **OOB rate** (episode left the open-world area) / **mean steps** (acquisitions, the
benchmark's budget unit) / **total path L1** (sum over all episodes of unit lattice moves travelled;
mean per episode in brackets). No arm truncated any episode (truncated rate 0 everywhere).

#### Test-14

| Method | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| RL -> PhysicsAFAS Polish (new control) | 0.0191 / 25.22 / 315,508 (30.91) | 0.0143 / 21.91 / 268,478 (26.31) | 0.0089 / 14.49 / 167,799 (16.44) |
| RL + return-to-best by `lmin_ms` (same-score check, new) | 0.0191 / 21.82 / 258,399 (25.32) | 0.0143 / 19.62 / 231,284 (22.66) | 0.0089 / 14.18 / 163,280 (16.00) |
| PCP-C3 -> PhysicsAFAS Polish (ours, committed) | 0.0090 / 22.62 / 590,263 (57.83) | 0.0090 / 19.86 / 489,114 (47.92) | 0.0082 / 14.32 / 328,457 (32.18) |
| RL + return-to-best by `steer_lmin_s2` (committed) | 0.0191 / 21.82 / 258,400 (25.32) | 0.0143 / 19.62 / 231,286 (22.66) | 0.0089 / 14.18 / 163,293 (16.00) |
| PhysicsAFAS alone (committed) | 0.0003 / 21.43 / 374,916 (36.73) | 0.0003 / 20.43 / 355,022 (34.79) | 0.0003 / 14.58 / 242,226 (23.73) |

#### Full-40

| Method | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| RL -> PhysicsAFAS Polish (new control) | 0.0193 / 25.37 / 790,103 (31.17) | 0.0150 / 21.79 / 663,451 (26.18) | 0.0095 / 14.51 / 417,769 (16.48) |
| RL + return-to-best by `lmin_ms` (same-score check, new) | 0.0193 / 21.81 / 639,492 (25.23) | 0.0150 / 19.41 / 567,985 (22.41) | 0.0095 / 14.15 / 404,593 (15.96) |
| PCP-C3 -> PhysicsAFAS Polish (ours, committed) | 0.0154 / 21.28 / 1,425,430 (56.24) | 0.0137 / 19.25 / 1,238,087 (48.85) | 0.0104 / 13.88 / 811,848 (32.03) |
| RL + return-to-best by `steer_lmin_s2` (committed) | 0.0193 / 21.81 / 639,496 (25.23) | 0.0150 / 19.41 / 567,994 (22.41) | 0.0095 / 14.15 / 404,574 (15.96) |
| PhysicsAFAS alone (committed) | 0.0020 / 20.94 / 918,574 (36.24) | 0.0020 / 19.95 / 866,465 (34.19) | 0.0020 / 14.59 / 605,419 (23.89) |

**Path length is where our controller pays.** `PCP-C3 -> PhysicsAFAS Polish` travels about 1.9x
the lattice distance of `RL -> PhysicsAFAS Polish` (Test-14 cap 50: 57.83 vs 30.91 unit moves per
episode) for a similar number of acquisitions. The benchmark charges one step per acquisition
whatever the move length, so this costs nothing in its scoring; on an instrument where long focus
or stigmator moves cost settle time, the comparison would need a time-based budget.

## 4. Paired volume bootstrap

10,000 resamples of volumes with replacement (`random.Random(0)`); "mean diff" = unweighted mean
over volumes of the per-volume exact-rate difference, in percentage points; interval = 2.5th to
97.5th percentile. "Volumes" counts per-volume rates higher / equal / lower for the first method.
An interval reported as "+0.00 to ..." has its lower end at exactly 0 and counts as spanning 0.

| Split | Cap | Comparison | Mean diff (pts) | 95% CI | Volumes better / equal / worse |
|---|---:|---|---:|---:|---:|
| Test-14 | 50 | RL polish minus PCP polish | -3.80 | -7.10 to -1.12 | 2 / 1 / 11 |
| Test-14 | 25 | RL polish minus PCP polish | -10.04 | -15.79 to -5.64 | 0 / 1 / 13 |
| Test-14 | 15 | RL polish minus PCP polish | -31.90 | -38.94 to -24.76 | 0 / 0 / 14 |
| Test-14 | 50 | RL polish minus RL rtb | +2.57 | +1.08 to +4.52 | 12 / 2 / 0 |
| Test-14 | 25 | RL polish minus RL rtb | +1.82 | +0.78 to +3.08 | 11 / 3 / 0 |
| Test-14 | 15 | RL polish minus RL rtb | +0.27 | +0.10 to +0.48 | 6 / 8 / 0 |
| Test-14 | 50 / 25 / 15 | RL rtb `lmin_ms` minus RL rtb | +0.00 | +0.00 to +0.00 | 0 / 14 / 0 |
| Full-40 | 50 | RL polish minus PCP polish | -3.78 | -6.10 to -1.80 | 3 / 13 / 24 |
| Full-40 | 25 | RL polish minus PCP polish | -10.11 | -14.87 to -6.01 | 0 / 7 / 33 |
| Full-40 | 15 | RL polish minus PCP polish | -30.68 | -35.91 to -25.67 | 0 / 0 / 40 |
| Full-40 | 50 | RL polish minus RL rtb | +4.67 | +1.83 to +8.45 | 31 / 9 / 0 |
| Full-40 | 25 | RL polish minus RL rtb | +3.02 | +1.21 to +5.62 | 29 / 11 / 0 |
| Full-40 | 15 | RL polish minus RL rtb | +1.03 | +0.20 to +2.52 | 17 / 23 / 0 |
| Full-40 | 50 | RL rtb `lmin_ms` minus RL rtb | +0.29 | +0.00 to +0.86 | 1 / 39 / 0 |
| Full-40 | 25 | RL rtb `lmin_ms` minus RL rtb | +0.66 | +0.00 to +1.98 | 1 / 39 / 0 |
| Full-40 | 15 | RL rtb `lmin_ms` minus RL rtb | +0.65 | +0.00 to +1.94 | 1 / 39 / 0 |

(RL polish = `rl_phys_polish`; PCP polish = `pcp_phys_polish`; RL rtb = committed `rl_rtb`.)
Test-14's 14 volumes come from 2 acquisition sessions, so the volume bootstrap treats volumes, not
sessions, as independent.

## 5. What this means

- **Equal footing, main question.** Giving RL the same polish raises it by 2.57 / 1.82 / 0.27
  points on Test-14 (all intervals above 0, no volume worse), but it stays far below
  `PCP-C3 -> PhysicsAFAS Polish`: lower on 13 of 14 Test-14 volumes at cap 25 and on all 14 at
  cap 15. Of all 40 volumes, RL with polish is higher on only 3 at cap 50 (`vol_19` 729 vs 727,
  `vol_20` 729 vs 723, `vol_32` 726 vs 725 successes of 729; the first two are Test-14) and on none
  at caps 25 and 15. The gap grows as the budget shrinks. RL moves at most 2 units per action, and
  at cap 15 it is still moving when the 1-step reserve is reached in 22,193 of 25,346 starts (88%),
  so the polish gets 1 step; PCP-C3 reaches the optimum's neighbourhood with long model jumps.
- **Context from committed tables (not part of the pre-registered comparisons).** Standalone PCP-C3
  scores 0.8535 / 0.8422 / 0.7522 on Test-14 (`../pcp_fusion/RESULTS.md` §2), against
  0.8817 / 0.8069 / 0.4722 for RL + return-to-best. So at cap 50 the PCP-C3 coarse stage alone is
  2.82 points **below** RL, and the lead appears only after the polish. The same polish adds
  +9.19 / +8.33 / +4.17 points after PCP-C3 and +2.57 / +1.82 / +0.27 after RL. Our controller's
  advantage therefore comes from the pairing: PCP-C3's frames give the polish more to correct than
  RL's do. At cap 15, PCP-C3 alone already leads RL by 28.00 points. Most of the PCP polish gain on
  Test-14 is concentrated in one volume, `vol_25` (cap 50: 0 to 729 of 729); see the parent
  track's disclosure in `../pcp_fusion/RESULTS.md` §1 and §2b.
- **The polish adds steps for RL.** At cap 50 RL hands off on its own STOP in 23,598 of 25,346
  starts; PhysicsAFAS then verifies the 6-neighbour peak, raising mean steps from 21.82 to 25.22 on
  Test-14. Hand-off counts per cap are in `logs/rl_polish_results.json` (`handoff_reasons`).
- **Same-score check (`lmin_ms` for RL's return-to-best).** Same success counts on Test-14 at every
  cap (8,999 / 8,235 / 4,819). The episodes are not all identical: 1 / 7 / 40 episodes differ, all
  of them wrong stops under both scores that returned to a different wrong frame (total path length
  differs by 1 / 2 / 13 unit moves). On Full-40 the whole gain (+84 / +192 / +189 successes at caps
  50 / 25 / 15) comes from one volume, `vol_35` (cap 50: 506 vs 422 of 729); the intervals touch 0.
  The committed `rl_rtb` row is therefore not handicapped by its score choice on Test-14.
- **OOB.** RL leaves the area more often than either PhysicsAFAS-based controller (Test-14 cap 50:
  1.91% vs 0.90%). All of these episodes end during the RL stage (Full-40: 488 / 381 / 241 at caps
  50 / 25 / 15, equal to the `sim_done_in_rl` hand-off counts), so the polish adds 0 OOB episodes
  and cannot remove any.

## 6. Verification and reproduction

| Check | Result |
|---|---|
| Anchor: re-run `rl_rtb` vs committed `../logs/episodes_headline.csv.gz` (outcome, steps, path L1, final L1, harness-stop flag) | 0 diffs of 76,038 cells |
| Live un-memoized `SEMSimulator`, raw micrographs, real RL features, real PhysicsAFAS metrics: 18 volumes (all 14 Test-14 + `vol_01, vol_12, vol_16, vol_39`) x 4 starts x 3 caps x 2 new arms | 0 mismatches of 432 in (outcome, steps, final offset, Stage-1 steps) |
| Live CPU per acquisition (RL features + PhysicsAFAS metrics + policy, 1 thread, machine under load) | 10.5 ms |
| Pure-stdlib replay, `env -i /usr/bin/python3` (Python 3.9.6) | exit 0, 1.84 s CPU; 9 of 9 SHA-256 digests match; 5 methods x 2 splits x 3 caps and 18 bootstrap rows recomputed and equal |
| Tamper test: one flipped byte in each of the 9 checked files, on a copy | exit 1 in 9 of 9 cases |

```bash
# offline check (no dataset, standard library only)
env -i /usr/bin/python3 spikes/3.25-sem-fastgym/fairness_rl_polish/replay_rl_polish.py --replay

# full re-run (needs the upstream clone at commit 95d5048 with data/sem_fastgym_v1, cache/frames_v1
# and pretrained/plain47_64_64_32; Python with numpy, opencv, onnxruntime, gymnasium)
python eval_rl_polish.py --semfg-repo <upstream clone> --workers 8 --prereg-commit <hash>
```

Run environment: Python 3.12.11, numpy 2.5.5, opencv 5.1.0, onnxruntime 1.32.0.

**Files** (all in this folder): `PREREG.md` (protocol, committed before the run);
`controllers_rl.py` (the two new controllers); `eval_rl_polish.py` (the single run);
`replay_rl_polish.py` (stdlib replay and tamper check); `logs/rl_phys_polish_episodes.csv.gz` and
`logs/rl_rtb_lminms_episodes.csv.gz` (one row per start x cap: outcome code 0 success / 1 wrong stop
/ 2 truncated / 3 left area, steps, Stage-1 steps, path L1, final L1, final offset, hand-off
reason); `logs/rl_polish_results.json` (tables, bootstrap, anchor and live parity, hand-off counts,
digests). No existing file outside this folder was changed.

---

## 7. Round-3 Addendum: Out-of-Sample (5-Day LODO) RL + PhysicsAFAS Polish on Train-26 Only

Round-3 Tier 2 audits flagged that Sections 1–6 above gave Stage-2 `PhysicsAFAS` polish only to the legacy in-sample `plain47_64_64_32_all40` RL checkpoint. To provide an out-of-sample equal-footing control **without touching the frozen Test-14 split** (0 Test-14 volumes scored), `eval_rl_oos_polish_train26.py` ran the exact same `RLPhysicsPolishController` (`min_polish_rem=1`, `phys_max_excursion=6`) and `rl_rtb_lminms` using the committed 5-day LODO out-of-sample RL ONNX bundles (`larmor_hysteresis_v2/models/lodo_<day>`, each verified to `<= 4.2e-10` normalizer parity and strictly excluding Test-14 and its left-out day) across all 26 Train-26 design volumes (`vol_01..17, 32..40`, `15,140` starts; `logs/rl_oos_polish_train26_per_volume.csv.gz`, anchor exact diff = `0` vs `larmor_hysteresis_v2/logs/per_volume_eval.csv.gz` at caps 50 and 25).

| Train-26 (26 vols, `15,140` starts; 5-day LODO OOS; development) | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| `rl_rtb_oos` (OOS RL + RTB anchor) | 74.50% (11,280/15,140) | 72.42% (10,965/15,140) | 48.49% (7,342/15,140) |
| `rl_oos_rtb_lminms` (OOS RL + RTB on `lmin_ms`) | 75.47% (11,426/15,140) | 75.30% (11,400/15,140) | 49.27% (7,460/15,140) |
| **`rl_oos_phys_polish` (OOS RL -> same PhysicsAFAS polish)** | **90.30% (13,671/15,140)** | **80.61% (12,205/15,140)** | **49.85% (7,548/15,140)** |
| **`pcp_phys_polish` (PCP-C3 -> same PhysicsAFAS polish)** | **97.21% (14,718/15,140)** | **96.39% (14,593/15,140)** | **88.07% (13,334/15,140)** |

Paired 26-volume bootstrap (`10,000` resamples, seed `0`; development — `PhysicsAFAS` polish thresholds were chosen on all 40 volumes, `controller.py:5-7`, not fully blind; Test-14 was NOT scored in this addendum):
- **`rl_oos_phys_polish - rl_rtb_oos`:** cap 50 **`+15.79 pts [+6.66, +26.24]` WIN** (`20W/6T/0L`); cap 25 **`+8.19 pts [+2.64, +15.41]` WIN** (`20W/6T/0L`); cap 15 **`+1.36 pts [+0.22, +3.17]` WIN** (`15W/11T/0L`).
- **`pcp_phys_polish - rl_oos_phys_polish`:** cap 50 **`+6.92 pts [+3.05, +10.99]` WIN** (`17W/9T/0L`); cap 25 **`+15.77 pts [+10.07, +21.44]` WIN** (`25W/1T/0L`); cap 15 **`+38.22 pts [+31.23, +44.75]` WIN** (`26W/0T/0L`).
- **`pcp_phys_polish - rl_rtb_oos`:** cap 50 **`+22.71 pts [+12.33, +33.82]` WIN** (`24W/2T/0L`); cap 25 **`+23.96 pts [+14.84, +33.34]` WIN** (`26W/0T/0L`); cap 15 **`+39.58 pts [+31.94, +47.04]` WIN** (`26W/0T/0L`).

---

## 8. Option 2 Addendum: Out-of-Sample (Train-26 Bundle) RL + PhysicsAFAS Polish on Test-14 & Combined Full-40 (Development)

Pre-registered in [`PREREG_RLPOLISH_T14.md`](PREREG_RLPOLISH_T14.md) (commit `344afa4`, **before** execution; `BLIND_LOOKS.md` row #16, evidence level **`development`**; controller code `controllers_rl.py` unchanged). Evaluates the frozen Train-26 OOS RL ONNX bundle (`larmor_hysteresis_v2/models/train26`, `0` Test-14 training volumes) on Test-14 (`vol_18..vol_31`, `10,206` starts) with `RLPhysicsPolishController` (`min_polish_rem=1`, `phys_max_excursion=6`), `rl_oos_rtb_lminms`, and `rl_rtb_oos` across caps `50 / 25 / 15` (`logs/rl_oos_polish_test14_per_volume.csv.gz`, `logs/rl_oos_polish_test14_episodes.csv.gz`, `logs/rl_oos_polish_test14_meta.json`).

- **Validity anchor (PASS):** `rl_rtb_oos` at caps `50` and `25` reproduces `larmor_hysteresis_v2/logs/per_volume_eval.csv.gz` across all `28` `(cap, vol)` cells (`20,412` episodes) with **`0` differing cells and `0` differing episodes**.

| Test-14 (14 vols, `10,206` starts; Train-26 OOS bundle; development) | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| `rl_rtb_oos` (OOS RL + RTB anchor, cap 15 newly scored) | 78.89% (8,052/10,206) | 74.31% (7,584/10,206) | 44.99% (4,592/10,206) |
| `rl_oos_rtb_lminms` (OOS RL + RTB on `lmin_ms`) | 78.89% (8,052/10,206) | 74.31% (7,584/10,206) | 44.99% (4,592/10,206) |
| **`rl_oos_phys_polish` (OOS RL -> same PhysicsAFAS polish)** | **86.91% (8,870/10,206)** | **79.35% (8,098/10,206)** | **45.42% (4,636/10,206)** |
| **`pcp_phys_polish` (PCP-C3 -> same PhysicsAFAS polish, committed)** | **94.54% (9,649/10,206)** | **92.55% (9,446/10,206)** | **79.39% (8,103/10,206)** |

Paired 14-volume bootstrap on Test-14 (`10,000` resamples, seed `0`; development — `PhysicsAFAS` polish thresholds chosen on all 40 volumes, `controller.py:5-7`, not fully blind; caps 25 and 15 lie outside RL's 50-step training budget):
- **`rl_oos_phys_polish - rl_rtb_oos`:** cap 50 **`+8.01 pts [+3.49, +13.27]` WIN** (`12W/2T/0L`); cap 25 **`+5.04 pts [+2.25, +8.16]` WIN** (`12W/2T/0L`); cap 15 **`+0.43 pts [+0.12, +0.80]` WIN** (`6W/8T/0L`).
- **`pcp_phys_polish - rl_oos_phys_polish`:** cap 50 **`+7.63 pts [+3.61, +12.22]` WIN** (`12W/0T/2L`; RL OOS+polish leads on `vol_19` 729 vs 727 and `vol_20` 729 vs 723); cap 25 **`+13.21 pts [+8.16, +18.57]` WIN** (`14W/0T/0L`); cap 15 **`+33.97 pts [+27.89, +40.26]` WIN** (`14W/0T/0L`).
- **`pcp_phys_polish - rl_rtb_oos`:** cap 50 **`+15.65 pts [+10.23, +21.25]` WIN** (`14W/0T/0L`); cap 25 **`+18.24 pts [+12.61, +23.90]` WIN** (`14W/0T/0L`); cap 15 **`+34.40 pts [+28.23, +40.77]` WIN** (`14W/0T/0L`).

| Full-40 (40 vols, `25,346` starts; Train-26 5-day LODO + Test-14 Train-26 OOS; development) | Cap 50 | Cap 25 | Cap 15 |
|---|---:|---:|---:|
| `rl_rtb_oos` (OOS RL + RTB) | 76.27% (19,332/25,346) | 73.18% (18,549/25,346) | 47.08% (11,934/25,346) |
| `rl_oos_rtb_lminms` (OOS RL + RTB on `lmin_ms`) | 76.85% (19,478/25,346) | 74.90% (18,984/25,346) | 47.55% (12,052/25,346) |
| **`rl_oos_phys_polish` (OOS RL -> same PhysicsAFAS polish)** | **88.93% (22,541/25,346)** | **80.10% (20,303/25,346)** | **48.07% (12,184/25,346)** |
| **`pcp_phys_polish` (PCP-C3 -> same PhysicsAFAS polish, committed)** | **96.14% (24,367/25,346)** | **94.84% (24,039/25,346)** | **84.58% (21,437/25,346)** |

Paired 40-volume bootstrap on Full-40 (`10,000` resamples, seed `0`; development):
- **`pcp_phys_polish - rl_oos_phys_polish`:** cap 50 **`+7.20 pts [+4.28, +10.16]` WIN** (`29W/9T/2L`); cap 25 **`+14.74 pts [+10.66, +18.75]` WIN** (`39W/1T/0L`); cap 15 **`+36.51 pts [+31.59, +41.29]` WIN** (`40W/0T/0L`).
- **`pcp_phys_polish - rl_rtb_oos`:** cap 50 **`+19.87 pts [+13.36, +27.07]` WIN** (`38W/2T/0L`); cap 25 **`+21.66 pts [+15.92, +27.87]` WIN** (`40W/0T/0L`); cap 15 **`+37.49 pts [+32.24, +42.67]` WIN** (`40W/0T/0L`).


