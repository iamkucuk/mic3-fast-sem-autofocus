# Day-1 and Wave-3 commands, in the order they were run (2026-12-14/15, local CPU unless noted)

`$REPO` = upstream SEM-FASTGym clone at commit `95d5048c8623050ba747a8a16940952c23c87350`,
`$DATA` = `$REPO/data/sem_fastgym_v1` (Zenodo 10.5281/zenodo.25042491, MD5 `8a190321e376e09bd40f53b28a421d70`),
`$PY` = a Python 3.12 venv with the upstream package installed (`pip install -e $REPO` + onnxruntime).
Scripts default to `$REPO=/tmp/mic3-spike-325`; override with `SEMFG_REPO=...`.

```bash
# 1. Per-frame feature cache for all 40 volumes (79,231 frames incl. the 2-step open-world margin; ~7 min on 6 cores)
$PY spikes/3.25-sem-fastgym/fastsim.py --workers 6

# 2. Real SEMSimulator vs table simulator on the Day-0 seed-0 starts (64 per volume) -> logs/validate.json
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs phys:default rl_raw rl_upstream rl_rtb quadls_polar --workers 5
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs pdlive:pd_phys --caps 50 15 --n-starts 16 --workers 5

# 3. Phase-diversity estimates for every start + leave-session-out stigmator map
$PY spikes/3.25-sem-fastgym/experiments.py pd

# 4. Exhaustive runs (all 25,346 starts x caps 50/25/15)
$PY spikes/3.25-sem-fastgym/experiments.py run --specs phys:ALL rl_raw rl_upstream rl_rtb quadls_polar \
    jump:pd_phys:pm2 jump:pd_cal:pm2 jump:pd_phys_zonly:pm2 jump:pd_phys:pm2:sens_max_excursion_m50 --workers 5

# 5. CNN (Google Colab, one A100-SXM4-40GB session "mic3-325-afas")
#    dataset fetched on the VM from Zenodo with aria2c (16 connections), MD5 checked = 8a190321e376e09bd40f53b28a421d70
python colab_train_cnn.py --repo /content/semfg --data /content/semfg/data/sem_fastgym_v1 --out /content/out --epochs 24

# 6. CNN back on local CPU: ONNX parity on real frames, offline jump error, closed-loop runs, live check
$PY spikes/3.25-sem-fastgym/experiments.py cnn-parity
$PY spikes/3.25-sem-fastgym/experiments.py run --specs jump:cnn_pm2:pm2 jump:cnn_p2:p2 \
    jump:cnn_pm2:pm2:sens_max_excursion_m50 jump:cnn_p2:p2:sens_max_excursion_m50 --workers 5
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs cnnlive:pm2 --caps 50 15 --n-starts 16 --workers 5

# 6b. Live checks of the leave-session-out headline configs, and the H4 CNN re-check / restart
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs phys:sens_max_excursion_m50 --n-starts 64
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs cnnlive:pm2:sens_max_excursion_m50 --caps 50 25 --n-starts 16
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs cnnlive:pm2 --caps 25 --n-starts 16
$PY spikes/3.25-sem-fastgym/experiments.py run --specs restart:cnn_pm2:pm2:2 restart:cnn_pm2:pm2:3 \
    restart:cnn_pm2:pm2:4 restart:cnn_pm2:pm2:6 --workers 6
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs restartlive:pm2:2 --n-starts 16

# 7. Export committed logs, then replay
$PY spikes/3.25-sem-fastgym/experiments.py export
python3 spikes/3.25-sem-fastgym/replay.py --replay
```

Incidents (all fixed before the numbers in RESULTS.md were produced):
- The first sweep oversubscribed the CPU (thread limits were set after numpy loaded). Jobs were stopped and restarted with the limits set first; completed result files were checked and kept.
- The table simulator returned a lookup error after an episode left the area, while the real simulator keeps returning its last image. The upstream RL loop reads images after that point; fixed to copy the real behaviour.
- The jump wrapper read the "centre" frame after moving to p - 2z. The live phase-diversity check on the real simulator exposed it (278 of 640 episodes differed). All jump results were re-run after the fix; the live check then matched on 640 of 640.
- The first restart (H4) version stopped at the last re-check frame instead of returning to the stop point when the CNN agreed. A gate that never fires (99) must equal the no-restart method; it did not (0.12 vs 0.66 on 4 test volumes), which exposed the bug. After the fix gate 99 matched exactly at caps 50/25/15 before the full runs.

## Wave 3 (2026-12-15, local CPU; machine shared with other jobs, load average 100-240)

```bash
# 8. Extra packages for the MAPFoSt baseline (into the same venv)
uv pip install --python $PY mapfost==4.3.1 requests scikit-image pillow

# 9. Real-frame tables: MAPFoSt est_aberr at every open-area point (k = 1, 2; NA 0.25-2) and CNN outputs
#    at open-area points outside the lattice (local CPU ONNX). 73 min on 6 workers under heavy load.
$PY spikes/3.25-sem-fastgym/sota_baselines.py --workers 6

# 10. Re-run the 6 CNN composite specs to record stop-confidence signals (outcomes byte-identical: 18 of 18 files)
$PY spikes/3.25-sem-fastgym/experiments.py run --force --workers 3 --specs jump:cnn_pm2:pm2 \
    jump:cnn_pm2:pm2:sens_max_excursion_m50 restart:cnn_pm2:pm2:2 restart:cnn_pm2:pm2:3 restart:cnn_pm2:pm2:4 restart:cnn_pm2:pm2:6

# 11. New methods, all 25,346 starts x caps 50/25/15
$PY spikes/3.25-sem-fastgym/experiments.py run --workers 6 --specs restart_me3:ALL cnniter:ALL
$PY spikes/3.25-sem-fastgym/experiments.py run --workers 6 --specs mapfost:ALL

# 12. Live checks on the real SEMSimulator (16 starts per volume)
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs mapfostlive:2:3:direct:plain mapfostlive:1:5:visit:rtb \
    cnniterlive:pm2:all:rtb cnniterlive:p2:3:plain restartlive:pm2:2:sens_max_excursion_m50 --caps 50 15 --n-starts 16 --workers 6

# 13. FP16 bundle (weights fp16 + Cast; INT8 tried and rejected), parity on real frames, live demo
#     (scratch scripts quantize.py / parity.py, outside the repo; results in logs/onnx_bundle.json)
$PY spikes/3.25-sem-fastgym/live_demo.py --record --volume vol_25 --starts '[[-2,3,-3],[1,-4,2],[2,2,4]]' \
    --specs '{"50":"restart:cnn_pm2:pm2:2:sens_max_excursion_m50","25":"restart:cnn_pm2:pm2:2:sens_max_excursion_m50","15":"jump:cnn_pm2:pm2"}'
python spikes/3.25-sem-fastgym/live_demo.py

# 14. Export and replay
$PY spikes/3.25-sem-fastgym/experiments.py export
env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/3.25-sem-fastgym/replay.py --replay
```

Wave-3 incidents:
- The first `run` call passed 112 MAPFoSt specs as one shell word (zsh does not split `$VAR`); it failed before running anything. Fixed by adding `mapfost:ALL` / `cnniter:ALL` / `restart_me3:ALL` shortcuts.
- The paired bootstrap made replay take 14.5 s of CPU. Resample indices are now drawn once and reused (they were already identical across comparisons, since every call re-seeded with seed 0); the replay output is byte-identical and takes about 2 s of CPU.

## Pre-kickoff kill-tests A1 / A2 / B (2026-12-15, local CPU; load average 50-240)

```bash
# 15. A1: the 10 committed CNN composites with the start-time jump limited to 2, 3, 4 steps per axis
#     (spec suffix :clipN; clip6 through the new code path was checked byte-identical to the committed files first)
$PY spikes/3.25-sem-fastgym/experiments.py run --workers 6 --specs <each of the 10 candidates>:clip2 / :clip3 / :clip4
#     live checks of the chosen bounded-jump configs on the real SEMSimulator (16 starts per volume)
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs restartlive:pm2:2:sens_max_excursion_m50:clip2 --caps 50 25 --n-starts 16
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs restartlive:pm2:2:sens_max_excursion_m50:clip3 --caps 25 --n-starts 16
$PY spikes/3.25-sem-fastgym/experiments.py validate --specs cnnlive:pm2:clip3 --caps 15 --n-starts 16

# 16. A2 + B (needs scikit-learn 1.10 in the same venv); writes logs/failure_anatomy.json
$PY spikes/3.25-sem-fastgym/failure_anatomy.py 6

# 17. Demo re-recorded with the bounded-jump choice for session 2026-10-29, same 3 starts as in step 13's committed file
$PY spikes/3.25-sem-fastgym/live_demo.py --record --volume vol_25 --starts '[[2,4,-4],[-2,-4,-4],[-2,4,-4]]' \
    --specs '{"50":"restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2","25":"restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip3","15":"jump:cnn_pm2:pm2:clip3"}'

# 18. Export and replay (replay §13 = kill-test A1)
$PY spikes/3.25-sem-fastgym/experiments.py export
env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/3.25-sem-fastgym/replay.py --replay
```

Kill-test incidents:
- A zsh loop wrote `$b:clip2`; zsh read `:c` as a history modifier and the run failed before producing any file. Fixed with `${b}:clip2`.
- Step 13's command above lists starts [[-2,3,-3],[1,-4,2],[2,2,4]], but the committed demo file holds [[2,4,-4],[-2,-4,-4],[-2,4,-4]]. Step 17 uses the starts in the committed file.
