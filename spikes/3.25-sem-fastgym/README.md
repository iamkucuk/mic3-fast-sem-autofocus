# Challenge 3.25: Fast SEM Autofocus and Autostigmation

This directory holds the controllers, committed evaluation logs, compact ONNX jump-network bundles, figures, and all 11 standard-library Python replay scripts for Challenge 3.25 (SEM-FASTGym).

For the full project overview, reproduction quickstart, data details, limits, citation, and licenses, see the root [README.md](../../README.md). For full benchmark tables and stress tests, see [docs/results.md](../../docs/results.md). For controller design, live checks and cache rebuilding, see [docs/method.md](../../docs/method.md). The earlier, longer version of this file (all numbers checked against raw logs by the replay script) is [RESULTS_RECORD.md](RESULTS_RECORD.md). For the 2-page submission paper, see [SUMMARY.pdf](../../SUMMARY.pdf).

![Headline comparison across 50, 25, and 15 frame budgets on the 14 evaluation volumes, plus paired 95% bootstrap gain intervals](submission_pack/figures/fig3_headline_comparison.png)

*Figure: Exact-optimum success across 50-, 25-, and 15-frame budgets on the 14 evaluation volumes (10,206 development starts) and paired 95% bootstrap gain intervals.*

## Headline summary (zero-lag protocol, development)

All reported numbers are **development** results (not blind or confirmatory): the 14 evaluation volumes (`vol_18` through `vol_31`, 10,206 starts) were scored 19 times ([the 19-look evaluation log](../../BLIND_LOOKS.md)), the default local sharpness-polish thresholds were chosen while inspecting all 40 volumes (`controller.py:5-7`), so the evaluation is not fully blind, and the 7-fold jump network trains across the two evaluation recording days.

| Controller (all results: development) | 14 eval vols: 50 / 25 / 15 frames (% exact, higher is better) | All 40 vols: 50 / 25 / 15 frames (% exact, higher is better) |
|---|---:|---:|
| MAPFoSt + return-to-best (Binding et al., 2013) | 11.39 / 11.39 / 8.69% | 18.58 / 18.58 / 14.94% |
| BEACON + return-to-best (Pattison et al., 2025) | 25.15 / 14.83 / 3.65% | 24.32 / 13.82 / 3.59% |
| 5-crop DeepFocus + return-to-best, 32% schedule (Schubert et al., 2024) | 28.45 / 23.19 / 12.99% | 25.85 / 22.65 / 13.57% |
| SEM-FASTGym RL (out-of-sample) + return-to-best (Zhang et al., 2026) | 78.89 / 74.31 / 44.99% | 76.27 / 73.18 / 47.08% |
| Quadratic line search (Zhang et al., 2026) | 83.79 / 8.99 / 0.14% | 78.55 / 11.24 / 0.15% |
| SEM-FASTGym RL (out-of-sample) + same sharpness polish | 86.91 / 79.35 / 45.42% | 88.93 / 80.10 / 48.07% |
| **Training-free controller (0 learned weights)** | **94.54 / 92.55 / 79.39%** | **96.14 / 94.84 / 84.58%** |
| **Combined controller** | **97.06 / 94.34 / 79.39%** | **98.30 / 95.97 / 84.58%** |

Run `python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay` from this directory (standard-library Python 3 only, about 21 s on CPU) to verify SHA-256 digests and recompute the headline table from raw logs. All 11 offline replay commands are listed in the root [README.md](../../README.md#verify-all-11-offline-replay-scripts).

## Directory map

| Path | What it holds |
|---|---|
| `controller.py`, `fastsim.py` | Multi-scale structure-tensor sharpness polish (with invalid-frame guards) and table simulator |
| `pcp_fusion/` | Training-free polar-Fourier blur-jump controller, polish hand-off, logs, and replay script |
| `unified_3regime/` | Three-regime budget switcher, live evaluation wrapper (`run_headline_live.py`), and cache builder (`build_headline_caches.py`) |
| `side_325_next5/` | Combined controller 25-frame warm-start splice (`unified_cnn_reachjump_cap25.py`), logs, and replay script |
| `bundle/`, `bundle_ideac/`, `models/` | 7-fold FP16 ONNX jump networks, pair heads, demo volume frames (`demo_vol_25.npz`), and typed decision head |
| `organizer_baselines/` | Logs and replay script for the 8 unchanged upstream 5-fold SEM-FASTGym baselines |
| `fairness_rl_polish/` | Equal-footing out-of-sample RL + identical sharpness polish control logs and replay script |
| `deepfocus5_loso/` | 7-fold 5-crop DeepFocus baseline (32% training schedule), per-session error logs, and replay script |
| `day_cluster/` | 7-session recording-day cluster bootstrap across all 40 volumes |
| `larmor_hysteresis_v2/`, `side_325b/` | Separate stress studies under assumed lens backlash, eddy lag, focus drift, and pixel-level Poisson shot noise |
| `submission_pack/` | 2-page summary source (`SUMMARY_2PAGE.md`), figures, 75 s demo capture, and 120 s video script |
| `RESULTS.md`, `GPU_SOTA_RESULTS.md`, `qwen35_jev/` | Historical early development report, GPU baseline notes, and frozen Qwen3.5-0.8B feature ablation |
