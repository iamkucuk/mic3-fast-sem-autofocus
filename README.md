# Fast SEM Autofocus and Autostigmation

Scanning electron microscope micrograph at an unknown focus and stigmation offset -> lens moves that stop on exact focus within 15 to 50 frames on one CPU thread.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/Python-3-blue.svg)](#quickstart)
[![Hardware: CPU only](https://img.shields.io/badge/Hardware-CPU%20only-green.svg)](#quickstart)
[![2-Page Summary PDF](https://img.shields.io/badge/Summary-2--page%20PDF-red.svg)](SUMMARY.pdf)

Every micrograph acquired during focusing adds electron dose to beam-sensitive specimens. Because defocus and two-axis astigmatism interact in three dimensions, single-axis sweeps stall on false sharpness ridges created by anisotropic sample texture. Both classical and learned baselines lose accuracy once the acquisition budget drops to 25 frames or fewer.

On the 14 zero-lag SEM-FASTGym evaluation volumes (10,206 development starts), my training-free controller reaches 94.54% exact focus at 50 frames on one CPU thread, 10.75 percentage points above quadratic line search (Zhang et al., 2026; 83.79%). At 25 frames it still reaches 92.55% while quadratic line search drops to 8.99%, and adding a compact leave-one-session-out jump network lifts the combined controller to 97.06% on the 14 evaluation volumes and 98.30% across all 40 volumes (25,346 development starts).

**Beyond accuracy** (development results on the 14 evaluation volumes: the same 10,206 starts and the same 50-frame budget for every controller):
- **Fewer frames per run:** the training-free controller used 22.62 frames per run on average, against 28.93 for quadratic line search (6.31 fewer). A frame is one acquired image, revisits included. Each method stops by its own rule.
- **Fewer runs lost off the scan area:** runs that moved the stage out of the scan area were 92 of 10,206 runs (0.90%) for the training-free controller and 1 of 10,206 runs (0.01%) for the combined controller, against 247 of 10,206 runs (2.42%) for quadratic line search. 0 training-free runs, 0 combined-controller runs and 136 line-search runs used the whole budget without stopping.
- **Higher accuracy on the hardest volume:** Volume 21 is the hardest evaluation volume for all three. There the training-free controller reached exact focus on 330 of 729 starts (45.27%) and the combined controller on 488 of 729 (66.94%), against 295 of 729 (40.47%) for quadratic line search.

![Real Hitachi SU7000 micrographs on Volume 31: blurry start, quadratic line search stalled off focus after 8 frames, and the training-free controller reaching exact focus in 21 frames with 100-pixel scale bars](spikes/3.25-sem-fastgym/submission_pack/figures/fig2_micrograph_sidebyside.png)

*Figure 1: Unmodified Hitachi SU7000 micrographs from Volume 31 (rank 8 of 14 by 50-frame gain, +0.82 percentage points over quadratic line search; 15,000x magnification, 30 digital-to-analog converter units per step, raw 8-bit 0 to 255 counts, 100-pixel scale bars). From start (-2, +4, -4), quadratic line search (Zhang et al., 2026) stalls at (-4, +4, -4) after 8 frames. The training-free controller reaches exact focus (0, 0, 0) in 21 frames.*

[Summary PDF](SUMMARY.pdf) · [2-Minute Video (Release)](https://github.com/iamkucuk/mic3-fast-sem-autofocus/releases/download/v1.0-submission/track-3.25-video.mp4) · [75 s Demo Capture](spikes/3.25-sem-fastgym/submission_pack/demo_capture_75s.mp4) · [Dataset (Zenodo)](https://doi.org/10.5281/zenodo.25042491)

## Results

All numbers below are **development** results (not blind or confirmatory) under the unchanged zero-lag SEM-FASTGym protocol (Zhang et al., 2026). An episode succeeds only when it stops on exact focus `(0, 0, 0)` within the frame budget. The 14 evaluation volumes cover 2 recording sessions (10,206 starts), and the full dataset covers all 40 volumes across 7 recording sessions (25,346 starts).

Reproduce this table on CPU from the committed logs by running `python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay` inside `spikes/3.25-sem-fastgym/`.

| Controller (all results: development) | 14 eval vols: 50 / 25 / 15 frames (% exact focus, higher is better) | All 40 vols: 50 / 25 / 15 frames (% exact focus, higher is better) | 50-frame gain vs line search, 14 vols (pp, 95% CI, higher is better) | Volumes won at 50 frames |
|---|---:|---:|---:|---:|
| MAPFoSt + return-to-best (Binding et al., 2013) | 11.39 / 11.39 / 8.69% | 18.58 / 18.58 / 14.94% | - | - |
| BEACON + return-to-best (Pattison et al., 2025) | 25.15 / 14.83 / 3.65% | 24.32 / 13.82 / 3.59% | - | - |
| 5-crop DeepFocus + return-to-best, 32% schedule (Schubert et al., 2024) | 28.45 / 23.19 / 12.99% | 25.85 / 22.65 / 13.57% | - | - |
| SEM-FASTGym RL (out-of-sample) + return-to-best (Zhang et al., 2026) | 78.89 / 74.31 / 44.99% | 76.27 / 73.18 / 47.08% | - | - |
| Quadratic line search (Zhang et al., 2026) | 83.79 / 8.99 / 0.14% | 78.55 / 11.24 / 0.15% | Baseline | - |
| SEM-FASTGym RL (out-of-sample) + same sharpness polish | 86.91 / 79.35 / 45.42% | 88.93 / 80.10 / 48.07% | - | - |
| **Training-free controller (0 learned weights)** | **94.54 / 92.55 / 79.39%** | **96.14 / 94.84 / 84.58%** | **+10.75 (+3.37 to +19.66)** | **9 of 14** |
| **Combined controller** | **97.06 / 94.34 / 79.39%** | **98.30 / 95.97 / 84.58%** | **+13.27 (+4.74 to +23.04)** | **10 of 14** |

On the 14 evaluation volumes (10,206 starts), exact-focus counts at 50, 25, and 15 frames are 9,649, 9,446, and 8,103 for the training-free controller; 9,906, 9,628, and 8,103 for the combined controller; 8,552, 918, and 14 for quadratic line search; and 8,870, 8,098, and 4,636 for out-of-sample RL with the same sharpness polish. Across all 40 volumes (25,346 starts), exact-focus counts are 24,367, 24,039, and 21,437 for the training-free controller; 24,915, 24,325, and 21,437 for the combined controller; and 19,910, 2,850, and 39 for quadratic line search.

Each 95% confidence interval comes from a paired volume bootstrap (10,000 resamples, seed 0), where the interval must stay above 0 percentage points to count as a gain. Across all 40 volumes at 50 frames, the training-free controller beats quadratic line search by +17.58 percentage points (+9.51 to +26.80, winning 23 of 40 volumes, tying 15, losing 2). The combined controller leads by +19.75 percentage points (+10.34 to +30.96).

To check whether local sharpness polish alone explains the lead, I gave the out-of-sample RL baseline the exact same polish stage. That lifts RL from 78.89% to 86.91% at 50 frames on the 14 evaluation volumes, yet the training-free controller stays ahead by +7.63 percentage points (+3.61 to +12.22, 12 of 14 volumes) at 50 frames, +13.21 percentage points (+8.16 to +18.57, 14 of 14 volumes) at 25 frames, and +33.97 percentage points (+27.89 to +40.26, 14 of 14 volumes) at 15 frames.

At a 25-frame cap, the training-free controller averages 19.86 frames per run versus 28.93 frames for quadratic line search at a 50-frame cap. In live single-thread CPU evaluation, the training-free controller runs in 9.47 ms per call and the combined controller runs in 24.11 ms per call (a separate 200-call microbenchmark on Volume 25 micrographs measures 4.73 ms per step for the training-free controller). In live unmemoized simulator runs across 18 volumes, 216 episodes for each controller matched offline logs with 0 mismatches.

![Headline comparison across 50, 25, and 15 frame budgets on the 14 evaluation volumes, plus paired 95% bootstrap gain intervals](spikes/3.25-sem-fastgym/submission_pack/figures/fig3_headline_comparison.png)

*Figure 2: (a) Exact-optimum success across 50-, 25-, and 15-frame budgets on the 14 evaluation volumes (10,206 development starts). (b) Paired gains in percentage points with 95% paired 14-volume bootstrap intervals (10,000 resamples) and volumes won of 14.*

Full tables (all 14 zero-lag controller variants, all 8 unchanged upstream 5-fold SEM-FASTGym baselines, the per-method configuration table, 7-day recording-cluster bootstrap, per-fold DeepFocus errors, and separate assumed lens-lag, drift, and shot-noise stress tests) live in [docs/results.md](docs/results.md).

## How Valency MCP (Bond) shaped this work

During development I made 6 literature lookups with Valency MCP Bond (a literature search service); the call log assigns 5 directly to this challenge and files 1 citation lookup on DeepFocus as unclear. The submitted method does not call Bond at run time.

- **DeepFocus (Schubert et al., 2024)**, returned by 3 of the 6 lookups: it set the defocus-pair input (`p2`) and the iterated CNN-only baseline loop, and I then trained a 7-fold, 5-crop DeepFocus baseline on 32% of the original sample schedule (the "5-crop DeepFocus" row of the results table, disclosed as under-scheduled).
- **Pratiush et al. (2026)**, a paper citing DeepFocus, returned by the citation lookup: physics-aware Bayesian optimisation of aberration correctors already exists in STEM, so I report BEACON (Pattison et al., 2025) as a baseline transferred from STEM and do not claim physics-aware search as new. Positioning only; no code change.
- **Orel and Dohi (2026)**, returned by the same citation lookup: a CNN that measures SEM astigmatism already exists, so I describe my learned parts only as coarse jump estimators handed to a physics search, limited to one instrument (Hitachi SU7000). Positioning only; no code change.

**Worked example (DeepFocus):**
- **Search (lookup 4, 2026-12-14):** "scanning electron microscope autofocus and astigmatism correction from two images using ratio of Fourier spectra, specimen independent"
- **Paper returned:** DeepFocus (Schubert et al., 2024), one of the 5 papers that lookup returned.
- **What I changed:** I used its defocus-pair input (`p2`, two images taken 2 focus steps apart) and its iterated CNN-only loop as a baseline design, then trained a 7-fold, 5-crop DeepFocus baseline on 32% of the original sample schedule and added it to the results table.
- **What it produced:** on the 14 evaluation volumes (10,206 starts), that baseline reached 28.45% exact focus at 50 frames and 23.19% at 25 frames, against 94.54% and 92.55% for the training-free controller.

Full records: [docs/valency-ledger.md](docs/valency-ledger.md) (each paper and the decision it changed) and [docs/valency/bond-calls.md](docs/valency/bond-calls.md) (each lookup, its time and the papers returned).

## Quickstart

**Hardware and time:** CPU only, standard-library Python 3 (verified with `python3 -S`, no third-party packages and no external dataset needed). This one command takes about 20 to 35 s on an Apple-silicon laptop.

```bash
git clone https://github.com/iamkucuk/mic3-fast-sem-autofocus
cd mic3-fast-sem-autofocus/spikes/3.25-sem-fastgym
python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay
```

This command checks SHA-256 digests on 73 pinned files, cross-checks per-episode logs against per-volume sums, prints Table 1 recomputed from raw logs, and exits 0 only when every check passes. Expected output (header, Table 1, and pass line from a real run):

```text
[ok] SHA-256: 73 pinned files match
...
Summary Table 1, recomputed from the committed logs: exact-optimum success (%) on the 14 development volumes (10,206 starts)
  Controller                                   50 / 25 / 15 frames    Gain vs line search at 50 frames, pp [95% CI], volumes won
  MAPFoSt (Binding et al., 2013)               11.39 / 11.39 / 8.69%  
  BEACON (Pattison et al., 2025)               25.15 / 14.83 / 3.65%  
  5-crop DeepFocus (Schubert et al., 2024)     28.45 / 23.19 / 12.99% 
  SEM-FASTGym reinforcement learning           78.89 / 74.31 / 44.99% 
  Quadratic line search (Zhang et al., 2026)   83.79 / 8.99 / 0.14%   baseline
  SEM-FASTGym RL + sharpness polish            86.91 / 79.35 / 45.42% 
  Training-free controller (0 weights)         94.54 / 92.55 / 79.39% +10.75 [+3.37, +19.66], 9 of 14 volumes
  Combined controller                          97.06 / 94.34 / 79.39% +13.27 [+4.74, +23.04], 10 of 14 volumes
REPLAY PASSED
```

## Verify all 11 offline replay scripts

All 11 offline replay scripts run on CPU with standard-library Python 3 alone (about 61 s total across all 11, run from `spikes/3.25-sem-fastgym/`):

| Command | What it re-checks | Runtime (CPU) |
|---|---|---:|
| `python3 replay.py --replay` | Main baseline sweeps, 61-candidate pool, and outer-shell seam analysis | 2.5 s |
| `python3 replay_jev.py --replay` | 7-fold leave-one-session-out typed decision head logs | 1.2 s |
| `python3 pcp_fusion/replay_pcp_fusion.py --replay` | Training-free controller, sharpness polish, and budget fusion logs | 1.0 s |
| `python3 unified_3regime/replay_unified_3regime.py --replay` | Three-regime controller arm selection and escape probe checks | 2.2 s |
| `python3 side_325_next5/replay_side_325_next5.py --replay` | Combined controller 25-frame warm-start splice and paired bootstrap | 1.8 s |
| `python3 fairness_rl_polish/replay_rl_polish.py --replay` | Equal-footing RL + sharpness polish control on 14 and 40 volumes | 1.1 s |
| `python3 day_cluster/day_cluster_bootstrap.py --replay` | 7-session recording-day cluster bootstrap across all 40 volumes | 2.1 s |
| `python3 deepfocus5_loso/replay_deepfocus5.py --replay` | 7-fold 5-crop DeepFocus baseline per-session error and closed-loop runs | 0.3 s |
| `python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay` | Stress-test logs, live parity checks, hygiene, and Table 1 assertions | 21.1 s |
| `python3 -O side_325b/replay_side325b.py` | 26-volume fair-lag and pixel-level Poisson shot-noise stress checks | 5.5 s |
| `python3 -O organizer_baselines/replay_orgbase.py --replay` | All 8 unchanged upstream 5-fold SEM-FASTGym baselines | 23.0 s |

<details>
<summary>Copy-paste block to run all 11 offline replay scripts in sequence</summary>

```bash
cd spikes/3.25-sem-fastgym
python3 replay.py --replay
python3 replay_jev.py --replay
python3 pcp_fusion/replay_pcp_fusion.py --replay
python3 unified_3regime/replay_unified_3regime.py --replay
python3 side_325_next5/replay_side_325_next5.py --replay
python3 fairness_rl_polish/replay_rl_polish.py --replay
python3 day_cluster/day_cluster_bootstrap.py --replay
python3 deepfocus5_loso/replay_deepfocus5.py --replay
python3 larmor_hysteresis_v2/replay_larmor_v2.py --replay
python3 -O side_325b/replay_side325b.py
python3 -O organizer_baselines/replay_orgbase.py --replay
```

</details>

Optional live micrograph checks on CPU (needing `numpy`, `scipy`, `opencv-python-headless`, and `onnxruntime`), live evaluation against the Zenodo dataset, and cache rebuilding are in [docs/method.md](docs/method.md).

## How it works

At each step, the controller reads only the current 388 by 388 grayscale micrograph, its step offset from the starting lens state, and the remaining frame budget. It never sees volume IDs, magnification, calibration tables, or ground-truth offsets. Invalid inputs (NaN, undersized, all-zero, or constant frames) raise `ValueError`.

![System diagram showing the three stages of the training-free controller and the three-regime budget switch](spikes/3.25-sem-fastgym/submission_pack/figures/fig1_system_diagram.png)

*Figure 3: Three stages of the training-free controller on Volume 31 from start (-2, +4, -4), plus the budget switch of the combined controller: training-free below 20 frames, jump-network warm start at 20 to 37 frames, and jump network into sharpness polish at 38 frames and above.*

1. **Polar Fourier ratios:** Each micrograph is center-cropped to 384 by 384 pixels, Hann-windowed, and binned into a polar power spectrum (47 radial rings by 12 orientation angles). Pairwise spectral ratios across frames cancel unknown sample texture and isolate isotropic blur and directional beam elongation.
2. **Joint 3D blur-model jump:** Astigmatic elongation flips sign across the focal plane. One focus probe on a resolved start (or three axis probes when heavily blurred) feeds a damped Levenberg-Marquardt fit of a 7-parameter blur-covariance model, letting the controller jump across defocus and both stigmation axes at once inside a certified safe reach.
3. **Local sharpness polish:** Every acquired frame enters a shared cache so no position is imaged twice. The polish stage maximizes the smaller eigenvalue of a multi-scale gradient structure tensor (three fine scales plus two coarse scales), which scores astigmatic line-focus ridges below a round beam. It verifies all six cardinal neighbors and three targeted escapes before stopping on the sharpest frame.
4. **Budget switch (combined controller):** Below 20 frames, the combined controller runs the training-free controller alone (0 learned weights). From 20 to 37 frames, it takes a 3-frame focus bracket and uses a compact 7-fold leave-one-session-out jump network for a reach-clipped warm start ahead of the training-free controller. At 38 frames and above, the jump network jumps directly into sharpness polish, with one optional restart check if frames remain.

See [docs/method.md](docs/method.md) for the full stage-by-stage specification (with source line references) and the live and cache-rebuilding commands.

## Data

All experiments use the **SEM-FASTGym V1.0** dataset (Zhang et al., 2026), collected on a Hitachi SU7000 scanning electron microscope at the University of Toronto (OCCAM). The archive is on Zenodo at DOI [10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491) (2.69 GB, 2,688,527,958 bytes, MD5 `8a190321e376e09bd40f53b28a421d70`) under a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.

The dataset holds 40 focus-stigmation volumes recorded across 7 sessions (25,346 valid open-world starts; 388 by 388 pixel 8-bit grayscale micrographs). I split them as follows:
- 26 design volumes (5 sessions, 15,140 starts) for hand-off tuning, out-of-sample RL training, and lag and shot-noise stress tests.
- 14 evaluation volumes (`vol_18` through `vol_31`, 2 sessions, 10,206 starts) for headline comparisons.
- 7-fold leave-one-session-out cross-validation across all 7 sessions for the compact jump network and 5-crop DeepFocus baseline.

This repository commits per-episode and per-volume logs, the volume metadata table, the 7 compact FP16 ONNX jump-network bundles, and the visited frames of one demo volume (`spikes/3.25-sem-fastgym/bundle/demo_vol_25.npz`, unmodified uint8 pixel values under CC BY 4.0). You do not need the 2.69 GB Zenodo archive to run the 11 offline replay scripts or the local demo checks.

## Repository layout

```text
.
├── README.md                                  # Overview, headline results, CPU quickstart
├── SUMMARY.pdf                                # Two-page submission summary
├── BLIND_LOOKS.md                             # Log of all 19 scorings on the 14 evaluation volumes
├── LICENSE                                    # MIT license for original code
├── THIRD_PARTY.md                             # Third-party dataset, weight, and package attributions
├── docs/
│   ├── results.md                             # Full 40-volume tables, fairness controls, stress tests
│   ├── method.md                              # Stage-by-stage method details, live checks, cache rebuilding
│   ├── valency-ledger.md                      # Papers that informed design and baseline choices
│   └── valency/bond-calls.md                  # Record of 6 literature lookups
└── spikes/3.25-sem-fastgym/                   # Controllers, ONNX bundles, logs, figures, 11 replay scripts
    ├── README.md                              # Track directory map and quick summary
    ├── controller.py                          # Multi-scale structure-tensor sharpness polish
    ├── pcp_fusion/                            # Training-free blur-jump controller and polish hand-off
    ├── unified_3regime/                       # Three-regime budget switcher and live evaluation wrapper
    ├── side_325_next5/                        # Combined controller 25-frame warm-start splice
    ├── organizer_baselines/                   # Unchanged upstream 5-fold SEM-FASTGym baseline logs
    ├── fairness_rl_polish/                    # Out-of-sample RL + identical sharpness polish control
    ├── deepfocus5_loso/                       # 7-fold 5-crop DeepFocus baseline (32% schedule)
    ├── day_cluster/                           # 7-session recording-day cluster bootstrap
    ├── larmor_hysteresis_v2/                  # Assumed lens-lag, eddy, drift, and noise stress study
    ├── side_325b/                             # 26-volume fair-lag and Poisson shot-noise follow-up
    └── submission_pack/                       # Summary source, figures, and 75 s demo capture
```

## Limits

- All reported numbers on the 14 evaluation volumes and all 40 volumes are development results, not blind. The 14 evaluation volumes were scored 19 times during development (recorded in [the 19-look evaluation log](BLIND_LOOKS.md)), the default sharpness-polish thresholds were chosen while inspecting all 40 volumes (`spikes/3.25-sem-fastgym/controller.py:5-7`), so the evaluation is not fully blind, and the 7-fold leave-one-session-out jump network used at 20 frames and above trains across the two evaluation recording days.
- All 40 volumes come from a single Hitachi SU7000 microscope in discrete digital-to-analog converter lattice ticks, with no calibrated micrometer or milliampere conversion. Nothing ran live on a physical column; frame count proxies beam dose only at fixed dwell time and beam current, and charging and contamination are unmodeled.
- 5-crop DeepFocus (Schubert et al., 2024) was retrained to 32% of its original 1M-step schedule (a full schedule requires about 7 hours per fold across 7 folds) and scored worse than predicting zero on session `2026-04-03`. Two imitation baselines from Zhang et al. (2026) (`imitation_dagger` and `imitation_dagger_aug`) were not run because building three extra upstream caches and running 5-fold CPU MLP training did not fit the compute window.
- Resampling the 7 recording days across all 40 volumes gives a tie at 50 frames between the training-free controller and the 7-fold leave-one-session-out learned controller (-2.16 percentage points, -5.49 to +0.27), while the training-free controller leads at 25 and 15 frames. At 15 frames on the 14 evaluation volumes, Volume 25 drives 424 of 426 extra polish successes, and 395 of 420 wrong stops at 50 frames occur on 3 outer-shell drift seams.
- The separate lag, eddy-current, drift, and shot-noise stress tests in [docs/results.md](docs/results.md) use assumed parameter values rather than calibrated instrument measurements. Under large uncompensated backlash (assumed 30-DAC-equivalent Z backlash), the zero-lag training-free controller drops to 34.99% on the 14 evaluation volumes.

Eight initial commits on 14 and 15 December 2026 preceded the hackathon start (15 December 2026, 15:00 CET) and set up the repository layout, initial baseline evaluation, and first physics controller.

## Citation

Built by Furkan Küçük for MIC Hackathon 3, Challenge 3.25 (SEM-FASTGym).

```bibtex
@misc{kucuk2026semfastgym,
  author       = {Furkan K{\"u}{\c{c}}{\"u}k},
  title        = {Fast, low-dose SEM autofocus and autostigmation via physics-guided jumps},
  year         = {2026},
  howpublished = {MIC Hackathon 3, Challenge 3.25},
  url          = {https://github.com/iamkucuk/mic3-fast-sem-autofocus}
}
```

Cited prior work:

```bibtex
@misc{zhang2026,
  author       = {Zhang, Kevin and others},
  title        = {{AutoRASOR}: Autonomous Rapid Scanning Electron Microscope Operator},
  year         = {2026},
  howpublished = {arXiv:2609.22411; {SEM-FASTGym} V1.0 dataset, doi:10.5281/zenodo.25042491}
}

@article{binding2013,
  author  = {Binding, J. and Mikula, S. and Denk, W.},
  title   = {Low-Dosage Maximum-A-Posteriori Focusing and Stigmation},
  journal = {Microsc. Microanal.},
  year    = {2013},
  volume  = {19},
  number  = {1},
  pages   = {38--55},
  doi     = {10.1017/S1431927612013852}
}

@article{schubert2024,
  author  = {{Schubert, Saxena, and Kornfeld}},
  title   = {{DeepFocus}: fast focus and astigmatism correction for electron microscopy},
  journal = {Nat. Commun.},
  year    = {2024},
  volume  = {15},
  pages   = {948},
  doi     = {10.1038/s41467-024-45042-3}
}

@article{pattison2025,
  author  = {{Pattison et al.}},
  title   = {{BEACON}: Automated Aberration Correction for Scanning Transmission Electron Microscopy using {Bayesian} Optimization},
  journal = {npj Comput. Mater.},
  year    = {2025},
  volume  = {11},
  pages   = {274},
  doi     = {10.1038/s41524-025-01766-4}
}

@mastersthesis{batten2000,
  author = {Batten, C. F.},
  title  = {Autofocusing and Astigmatism Correction in the Scanning Electron Microscope},
  school = {Dept. of Engineering, University of Cambridge},
  type   = {M.Phil. dissertation},
  year   = {2000}
}

@article{ong1997,
  author  = {{Ong, Phang, and Thong}},
  title   = {A robust focusing and astigmatism correction method for the scanning electron microscope},
  journal = {Scanning},
  year    = {1997},
  volume  = {19},
  number  = {8},
  pages   = {553--563},
  doi     = {10.1002/sca.4950190805}
}
```

## License

Original code and scripts in this repository are released under the MIT License ([LICENSE](LICENSE)).

The SEM-FASTGym V1.0 dataset (Zenodo DOI [10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491)) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by Kevin Zhang, Jane Howe, Jason Hattrick-Simpers et al. (University of Toronto OCCAM). Committed micrograph subsets and derived weights carry the same CC BY 4.0 attribution.

Third-party code, weights, and libraries are listed in [the third-party attribution file](THIRD_PARTY.md).

## Acknowledgements

I thank Kevin Zhang, Jane Howe, Jason Hattrick-Simpers, and colleagues at the University of Toronto (OCCAM) for releasing the SEM-FASTGym V1.0 dataset and open simulator. During development I ran 6 literature lookups relevant to Challenge 3.25 through Valency MCP Bond to check prior work and baseline protocols (logged in [docs/valency-ledger.md](docs/valency-ledger.md) and [docs/valency/bond-calls.md](docs/valency/bond-calls.md); external literature tools are not called at run time).
