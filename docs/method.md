# Method details, live checks and cache rebuilding: Challenge 3.25 SEM-FASTGym

## Stage-by-stage specification

The full stage-by-stage description of the training-free controller and the combined controller, with source file and line references for every threshold, is in [CONTROLLER_EXPLAINED.md](../spikes/3.25-sem-fastgym/submission_pack/CONTROLLER_EXPLAINED.md). The default sharpness-polish thresholds are in `spikes/3.25-sem-fastgym/controller.py`; they were chosen while inspecting all 40 volumes (`controller.py:5-7`), so the evaluation is not fully blind (see the Limits section of the [README](../README.md#limits)).

## Optional live micrograph checks (CPU)

These run the controllers on real committed micrographs instead of replaying logs. They need `pip install numpy scipy opencv-python-headless onnxruntime` and take a few seconds each. Run them from `spikes/3.25-sem-fastgym/`:

```bash
python3 larmor_hysteresis_v2/replay_larmor_v2.py --live        # fail-loud input checks + 4 live episodes on volume 25 micrographs
python3 larmor_hysteresis_v2/test_larmor_v2_fixes.py           # regression tests: cache, polarity and constant-frame checks
python3 unified_3regime/run_headline_live.py --self-test       # loads and runs all 7 combined-controller fold bundles offline
```

Expected last lines: `LIVE DEMO PASSED`, `ALL FIX REGRESSION TESTS PASSED`, `HEADLINE LIVE SELF-TEST OK`.

## Full live evaluation and cache rebuilding (needs the Zenodo dataset)

All 7 pair-head weight files (`bundle_ideac/pair_head_<session>.npz`, 1.76 MB total, bit-identical to committed `bundle_ideac/idea_c_head_<session>.fp16.onnx`) and `models/jev_system1_loso.json.gz` (76 KB) are committed. The 280.5 MB of derived feature, embedding and texture-ratio caches (`frames_v1` 31.7 MB, `emb_cache` 64.0 MB, `pcp_phys_cache` 183.8 MB, `pred_cnn_pm2.csv` 0.95 MB) are not committed:
- **Live headline evaluation (zero caches needed):** `pip install numpy scipy opencv-python-headless onnxruntime`, then `python3 unified_3regime/run_headline_live.py --self-test` verifies all 7 fold bundles offline (about 1 to 4 s). With the external Zenodo SEM-FASTGym V1.0 dataset (`--data-root`) and upstream `sem_fastgym` (`--semfg-root`), `python3 unified_3regime/run_headline_live.py --data-root $DATA --semfg-root $SEMFG --volumes vol_01 --caps 50 25 15 --compare-log` runs `UnifiedCNNReachJumpCap25Controller` (wrapping frozen `side_325_next4/unified_cnn_reachjump.py`) live through unmodified `sem_fastgym.evaluate_controller`.
- **Cache builder for fast table sweeps:** `python3 unified_3regime/build_headline_caches.py --data-root $DATA --semfg-root $SEMFG --out-dir $CACHE_DIR --workers 8` regenerates `pair_head_<session>.npz` (0.36 s), `frames_v1`, `pcp_phys_cache`, `emb_cache`, and `pred_cnn_pm2.csv` directly from the Zenodo dataset and committed ONNX weights (measured on CPU: **91.5 s** for `vol_01` [1,331 open-world points] on 1 thread; ~12 min estimated across all 40 volumes / 78,978 points on 8 CPU workers).
