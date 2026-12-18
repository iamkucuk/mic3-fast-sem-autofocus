# Pre-registration: RL coarse stage + the same PhysicsAFAS polish (equal-footing control)

Fairness-audit fix #4 for Challenge 3.25. This file, `controllers_rl.py`, `eval_rl_polish.py` and
`replay_rl_polish.py` are committed **before** the full evaluation runs. The results commit that
follows cites this commit's hash. The audit report section that requested this control
(section 2 of an internal fairness audit) was not available in the repository when this was
written; the protocol below is taken from the task text that cites it.

## Question

Our zero-weight controller `PCP-C3 -> PhysicsAFAS Polish` (`../pcp_fusion/`, config
`full_then_polish_r1_me6`) pairs a coarse stage (PixelCodePolicy C3) with a PhysicsAFAS polish
stage. Its gain over the baselines could come from the polish stage alone. The control: give the
upstream RL policy the exact same polish stage, hand-off rule and 1-step reserve, and measure it on
the same starts and caps.

## Arms (all fixed here; no tuning, one run)

| Arm (log name) | Coarse stage | End of episode |
|---|---|---|
| `rl_phys_polish` (main control) | Upstream RL policy `plain47_64_64_32_all40` | Same Stage-2 PhysicsAFAS polish as `PCP-C3 -> PhysicsAFAS Polish` |
| `rl_rtb_lminms` (G4 check) | Same RL loop | Return to the acquired frame with the highest `lmin_ms` score, then stop |
| `rl_rtb` (anchor, re-run) | Same RL loop | Committed baseline: return to best by the policy's own `steer_lmin_s2` feature |

**`rl_phys_polish`, exactly:**
1. **Stage 1 (RL).** The action loop of `../experiments.py::rl_rtb` / `rl_raw`: `ObservationBuilder`
   with the previous action, `RLPolicy.act`, one `sim.step` per non-STOP action. It is the same loop
   that agrees with upstream `run_rl_pipeline` on every policy-STOP episode (`../RESULTS.md` §3).
2. **Hand-off rule** (mirrors `_HandoffPCPEnv` with `mode=full_then_polish, max_pcp_steps=0,
   min_polish_rem=1`): hand off when `sim.steps_remaining <= 1` (checked before each action) or when
   the policy chooses STOP (its natural convergence). Stage 1 never calls `sim.stop()`. If a Stage-1
   move ends the episode (left area or truncated), there is no polish.
3. **Prior.** PhysicsAFAS metrics (`controller.compute_physics_metrics`) of every frame Stage 1
   acquired, start frame included, keyed by episode-relative position. Passed at zero move cost.
4. **Stage 2.** `controller.PhysicsAFASController(max_excursion=6)(sim, prior=prior)`, then
   `sim.stop()` if the episode is still open. This is line for line what
   `../pcp_fusion/controllers.py::PCPPhysicsPolishController.run` does after its Stage 1.

**Known difference that is not removable:** when PCP-C3 converges with budget left it spends one
move returning to its own best frame before the hand-off; the RL policy's STOP has no such move.

**`rl_rtb_lminms` (G4), exactly:** `../experiments.py::rl_rtb` with one change: "best" is the
highest `compute_physics_metrics(img).score` (`lmin_ms`, the score the other baselines' return-to-best
wrappers use via `experiments._score`) instead of the policy feature `feats[0]`. Strict `>`, 1-step
reserve, and the policy's own STOP is respected (stop where it is), as in `rl_rtb`.

## Evaluation (fixed)

- All 40 volumes, all 25,346 recorded lattice starts, caps 50 / 25 / 15, on the table-driven
  simulator `FastSim` (validated against the real simulator in `../RESULTS.md` §6).
- **Reported for each arm and cap, on Blind-14 (`vol_18..vol_31`, 10,206 starts) and Full-40
  (25,346 starts):** exact-match rate with counts, left-area (OOB) rate, wrong-stop rate, truncated
  rate, mean steps, total Manhattan path length (sum of unit lattice moves, `path_l1`) and mean path
  length per episode.
- **Comparators** come from committed logs, not re-run: `PCP-C3 -> PhysicsAFAS Polish`
  (`../pcp_fusion/logs/pcp_polish_episodes.csv.gz`), and `rl_rtb` and `phys:default`
  (`../logs/episodes_headline.csv.gz`).
- **Paired volume bootstrap** (10,000 resamples, `random.Random(0)`, unweighted mean of per-volume
  exact-rate differences, 95% percentile interval) for `rl_phys_polish` minus PCP polish,
  `rl_phys_polish` minus `rl_rtb`, `rl_rtb_lminms` minus `rl_rtb`; Blind-14 and Full-40; each cap.
- **Anchor check:** the re-run `rl_rtb` must match all 76,038 committed cells
  (outcome, steps, path length, final L1, harness-stop flag) with 0 differences, or the run is void.
- **Live parity:** un-memoized `SEMSimulator` on raw micrographs with the real RL feature function
  and real PhysicsAFAS metrics: 18 volumes (all 14 Blind-14 + `vol_01, vol_12, vol_16, vol_39`)
  x 4 starts (`_sample_starts`, seed `13 + volume number`) x 3 caps x 2 new arms = 432 episodes.
  Required: 0 mismatches in (outcome, steps, final offset, Stage-1 steps).

## Blind-scope disclosure (fixed before results)

"Blind-14" is **not held out for this control.** The RL policy was trained on all 40 volumes
(`deploy_meta.json`: `plain47_64_64_32_all40`), and PhysicsAFAS defaults were chosen while viewing
all 40 volumes. Blind-14 is reported because the PCP polish track reports it, so the rows are
comparable, not because it is unseen by either stage.

## Run discipline

- Before the full run, a mechanics-only smoke test (1 small volume, all caps; 1 live volume) checks
  that episodes finish within the cap and that live parity holds. It prints pass/fail only, never a
  success rate of a new arm.
- The full run happens once. It is re-run only for a crash or a harness bug, never after seeing
  numbers; any re-run and its reason are disclosed in `RESULTS.md`. No controller change after the
  full run starts.
- Whatever comes out is reported, including an RL + polish result equal to or better than
  `PCP-C3 -> PhysicsAFAS Polish`.
