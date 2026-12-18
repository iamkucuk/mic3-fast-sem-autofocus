> **Evidence level** (all numbers below are **development**, not blind: Test-14 has 19 recorded looks in `BLIND_LOOKS.md` (last look 2026-12-17 19:47 CET), `PhysicsAFAS` thresholds were chosen on all 40 volumes [`controller.py:5-7`], and 7-fold LOSO trains across Test-14's two days).

# DeepFocus5: team re-training of 7-fold, 5-crop DeepFocus baseline (2026-12-16)

DeepFocus5 is the network design and closed loop of upstream's `baselines/deepfocus_style.py` (Schubert, Saxena & Kornfeld, *DeepFocus*, Nat. Commun. 15:948, 2024): a `StackedConv2D(n_z=2)` network that reads a focus pair (p − 1z, p + 1z), 384 px crops, and predicts the 3-D lattice offset to the optimum; each prediction averages 5 fixed crops (`N_CONSENSUS = 5`). One network per left-out session, trained on the other 6 sessions only (7-fold leave-session-out; development). Every number below is recomputed by `python3 replay_deepfocus5.py --replay` (standard library only; exits 1 on any changed byte).

## 1. Leave-session-out prediction error per fold (lattice starts, 5-crop consensus; development)

MAE = mean absolute error of the predicted offset, in grid steps per axis, over every recorded lattice point of the left-out session. Predict-zero = the same error for a model that always predicts "no move". Lower is better.

| Left-out session (volumes) | DeepFocus5 MAE | Predict-zero MAE | DeepFocus5 vs zero |
|---|---:|---:|---|
| 2026-03-29 (vol_01–07) | 1.642 | 1.714 | better by 0.072 |
| **2026-04-03 (vol_08–13)** | **1.998** | **1.714** | **worse by 0.283** |
| 2026-08-24 (vol_14–15) | 2.399 | 2.727 | better by 0.328 |
| 2026-08-27 (vol_16–17) | 1.991 | 2.222 | better by 0.231 |
| 2026-10-08 (vol_18–24) | 2.014 | 2.222 | better by 0.208 |
| 2026-10-29 (vol_25–31) | 1.824 | 2.222 | better by 0.399 |
| 2026-10-31 (vol_32–40) | 1.714 | 2.222 | better by 0.508 |

- **DeepFocus5 is worse than predicting zero in 1 of 7 folds: 2026-04-03 (1.998 vs 1.714).** In the other 6 folds it beats zero by 0.07 to 0.51 grid steps per axis.
- Fold 2026-10-31's model MAE (1.7143) equals the predict-zero value of the 3-step-half-extent folds (12/7) by coincidence; the replay recomputes it from the 6,561 predictions.
- Rounded jumps land exactly on the optimum for 0.4% to 1.6% of lattice starts per fold, and more than 2 grid steps (L1) away for 81% to 93% (training logs, `test_lattice_exact`, `test_lattice_miss_gt2`).

## 2. Closed loop on the benchmark rules (exact-optimum success, caps 50 / 25 / 15)

All arms run on the table-driven simulator (`fastsim.py`), from every recorded start, with each volume's predictions taken only from its own session's fold. Test-14 = `vol_18..vol_31` (10,206 starts; development, not blind); Full-40 = all 25,346 starts. All arms were fixed before the 40-volume run.

| Arm (all numbers: **development**) | Test-14 | Full-40 |
|---|---|---|
| Upstream loop: 3 iterations, stop at the last answer (`df5:3:plain`) | 2.20 / 2.20 / 2.20% | 3.05 / 3.05 / 3.05% |
| 3 iterations + return-to-best (`df5:3:rtb`) | 8.64 / 8.64 / 8.64% | 8.82 / 8.82 / 8.82% |
| Until no move, stop at the last answer (`df5:all:plain`) | 2.24 / 2.26 / 2.49% | 5.16 / 4.37 / 3.63% |
| Until no move + return-to-best (`df5:all:rtb`) | 28.45 / 23.19 / 12.99% | 25.85 / 22.65 / 13.57% |
| **Leave-session-out choice of the 4 loop arms above** | **28.45 / 23.19 / 12.99%** | **25.85 / 22.65 / 13.57%** |
| 3 iterations → the same PhysicsAFAS polish (`df5:3:polish`) | 79.10 / 72.83 / 33.85% | 80.10 / 73.19 / 33.61% |
| Until no move → the same PhysicsAFAS polish (`df5:all:polish`) | 38.37 / 34.24 / 17.21% | 41.36 / 37.21 / 19.10% |

- The leave-session-out choice (for each left-out session, the arm with most successes on the other 6 sessions) picks `df5:all:rtb` in all 7 folds at all 3 caps.
- The upstream loop uses at most 10 acquisitions (start + 3 × (2 pair frames + 1 jump)), so its rate is the same at every cap.
- **Against our own rows (same split, same rules):** our coarse-jump CNNs in the same DeepFocus-style loop reach 32.19 / 30.80 / 24.13% (Full-40, `../RESULTS.md` §10b), above DeepFocus5's 25.85 / 22.65 / 13.57%. DeepFocus5 → polish (80.10 / 73.19 / 33.61%) is below PhysicsAFAS alone (90.47 / 87.54 / 57.40%) and far below the unified 3-regime controller (98.30 / 94.84 / 84.58%).
- **Polish arms.** "Same polish" = `PhysicsAFASController(max_excursion=6)` seeded with every acquired frame, the same Stage 2 as the RL and PCP-C3 polish controls; the loop hands off with a 1-step reserve. A 1-volume smoke run (vol_25) showed that the until-no-move loop rarely predicts "no move" and spends the budget before the hand-off, so the 3-iteration hand-off was added before the full run; both are reported. vol_25 is a Test-14 volume, and the 3-iteration arm (the one quoted in the READMEs and the hero figure) is the more favourable to DeepFocus5. As in the loop arms, a jump that lands on the current point costs no acquisition.

## 3. Disclosures

- **Training recipe differs from upstream in budget.** Trained on one RTX 3090 (`train_deepfocus5_rtx3090.py`, not the Colab script `../colab_train_deepfocus5.py`): 80,000 steps × batch 32 = 2.56 M samples per fold, 32% of upstream's sample schedule; batch 32 (upstream 8); AdamW at 1e-3 with a 500-step warm-up, then upstream's 0.99 step decay; FP16 mixed precision with a Conv2d form of the network whose weights are copied into the verbatim Conv3d model (16-sample parity: max difference 0.0). A longer run could do better; we did not run one.
- **No early stopping on the left-out fold.** Each fold keeps its final weights after the fixed 80,000 steps. Left-out-fold MAE was logged every 2,500 steps for monitoring only.
- **Prediction tables, not live ONNX.** The closed loop reads the GPU FP32 5-crop predictions. The committed FP16 ONNX files (`raw/*.fp16.onnx`, 288,143 bytes each) differ from FP32 by at most 0.0048 on 16 samples per fold (training logs), so a few rounding-boundary jumps could differ if run live; the ONNX files were not run in the loop.
- **Harness check.** The same harness re-ran the committed `cnniter:p2:3:plain` row: 0 of 120 volume × cap count rows differ from `../logs/pervolume_all_configs.csv.gz`. No live `SEMSimulator` episodes were run for the DeepFocus5 arms.
- **Committed training script.** One argparse description string was changed (a machine name removed) from the copy that ran; the code is otherwise byte-identical.

## 4. Files

| File | What it is |
|---|---|
| `raw/pred_deepfocus5_<session>.csv` | Leave-session-out 5-crop predictions for every open-world point of that session's volumes |
| `raw/train_log_<session>.json`, `raw/train_log_deepfocus5.json` | Per-fold training curves, MAE, ONNX digests; run settings |
| `raw/deepfocus5_<session>.fp16.onnx` | The 7 trained networks (FP16 ONNX) |
| `train_deepfocus5_rtx3090.py` | Training script that produced the files above |
| `eval_deepfocus5.py` | Closed-loop evaluation (needs the dataset cache and upstream package) |
| `logs/deepfocus5_episodes.csv.gz`, `logs/deepfocus5_run.json`, `logs/deepfocus5_results.json` | Every episode of every arm; run record; recomputed tables |
| `replay_deepfocus5.py` | Standard-library replay: 33 SHA-256 pins, leakage check, MAE and success tables |
