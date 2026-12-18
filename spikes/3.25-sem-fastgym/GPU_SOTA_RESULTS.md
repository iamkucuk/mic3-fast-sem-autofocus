# Challenge 3.25 — GPU SOTA Baselines (Upstream BEACON) & Idea C ("Every Paid Frame Votes")

Standalone addendum branch (`spike-325-gpu-sota`, branched from V3 PASS `66c8736`), adding only new scripts, compressed per-volume logs (`487 KB`), and compact FP16 ONNX weights (`14.67 MB`) for zero-conflict integration.

> **Correction (Wave 4, 2026-12-15, after reality check Run 12).** This file is kept as the record of commit `028c3f8`. Two statements in its first version were not strict leave-session-out results and are corrected below:
> - The figures `0.9311` (cap 25), `0.9685` (cap 50) and `0.7241` (cap 15) came from one fixed configuration picked by looking at all 40 volumes (in-sample). They are not held-out results and must not be quoted. The strict 7-fold leave-session-out figures for Idea C alone are `0.9667 / 0.9154 / 0.7229` (caps 50 / 25 / 15).
> - "Pairing V3.5 at cap 50 with Idea C at cap 15 is strongest at every budget" was a per-cap pick across two separately evaluated systems. The pairing is now evaluated as one controller: one leave-session-out choice per cap over a single pool of the 40 bounded-jump candidates (`979b1fe`) and the 21 Idea C candidates. Result `0.9830 / 0.9084 / 0.7229`; at cap 25 it is **lower** than `979b1fe` alone (`0.9238`; paired interval spans 0). See `RESULTS.md` (headline and §13) and `replay.py --replay` §14.
> - The "Combined Ours + Idea C" row printed by `eval_gpu_sota.py report` uses the 10 candidates of `66c8736` plus the 21 Idea C candidates. It is not the unified 61-candidate controller of `replay.py` §14.

## 1. Executive Summary

- **Idea C ("Every Paid Frame Votes" — C4 90°-Equivariant Pair Network):**
  - **Cap 15, strict 7-fold LOSO, all `25,346` starts:** **`0.7229`** exact convergence, beating `66c8736` Wave-3 (`0.6827`) by **`+4.02` pooled pts** (**`+4.35` macro pts**, paired bootstrap 95% CI **`+1.76 to +6.81`**, strictly positive) and above V3.5 bounded-jump (`979b1fe`, `0.7003`) by `+2.26` pooled pts (*Wave 4: paired interval −0.48 to +3.91 macro pts, spans 0, so not shown to be better; replay §14d*).
  - Holds strictly on **all-real interior starts (`13,730`)**: **`0.7326`** vs `0.6991` (`+3.35` pooled pts, **`+4.08` macro pts**, 95% CI **`+1.30 to +6.67`**), and reaches **`0.7570`** on Seed-0 (`2,560`) and **`0.7674`** on Seed-0 interior (`1,393`).
  - **Cap 25 & Cap 50 (strict 7-fold LOSO only):** Idea C reaches `0.9154` at Cap 25 and `0.9667` at Cap 50 (OOB `0.001` vs `0.009` for `66c8736`). Neither beats `66c8736` (`0.9233`, `0.9739`; paired intervals −3.07 to +1.45 and −1.99 to +0.52 points, both span 0) or V3.5 `979b1fe` (`0.9238`, `0.9830`). Standalone Idea C trails at Cap 50 mainly on the fine-step volumes `vol_21`/`vol_24` (our reading, not tested). *(Corrected in Wave 4: the first version quoted in-sample fixed-config figures here and a per-cap pairing claim; see the correction note above.)*
  - **Compact FP16 ONNX Bundle (`bundle_ideac/`):** **`14,672,812` bytes (`14.67 MB` decimal / `13.99 MiB`)** total across all 7 LOSO folds (`14` files, `< 15 MB` budget — 47% smaller than `66c8736`'s `27.93 MB` bundle). Live CPU `onnxruntime` parity on real Hitachi SU7000 micrographs (`bundle/demo_vol_25.npz`): `0.0` stat diff, `0.00774` max abs FP16 embedding diff, `0.52 s` on 1 CPU thread for 10 frames × 4 rotations (`logs/ideac_bundle.json`).
- **Upstream `BEACON` GP-BO (Pattison et al. 2025, strict 7-fold LOSO across all `25,346` starts):**
  - Exact port of upstream `baselines/methods.py:beacon` (anisotropic Matérn 3/2 GP + UCB over `±r` box optimizing `normvar`), verified **`6,480 / 6,480` exact matches (`0` diffs)** against step-by-step `FastSim`.
  - Strict 7-fold LOSO exact convergence (Cap 50 / 25 / 15): **`0.2262 / 0.1221 / 0.0314`** (`plain`), **`0.2365 / 0.1336 / 0.0327`** (`+ RTB normvar`), and **`0.2432 / 0.1382 / 0.0359`** (`+ RTB lmin_ms`; interior real-only `0.3104 / 0.1685 / 0.0607`). Both `66c8736` and Idea C beat BEACON by **`+64` to `+79` macro pts** across every cap and view (all 95% CIs strictly positive).
- **Purpose-Trained 5-Crop `DeepFocus` (`colab_train_deepfocus5.py`):**
  - Script implemented, syntax-checked, and smoke-tested end-to-end (exact upstream `StackedConv2D(n_z=2)`, `141,023` params, `384 px` crop, `±1` focus pair, 5-crop consensus `N_CONSENSUS = 5`). First run stopped when the cloud A100 VM was reclaimed at fold 5 of 7 (re-run status in §4).

---

## 2. Verbatim 7-Fold LOSO Head-to-Head Results

Reproducible with stdlib-only Python (zero dataset or external packages):
```bash
env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/3.25-sem-fastgym/eval_gpu_sota.py report --logs spikes/3.25-sem-fastgym/logs
```

### 2.1 All 25,346 Starts

| Method | Cap 50 exact | Cap 25 exact | Cap 15 exact |
|---|---:|---:|---:|
| RL ONNX + RTB (`rl_rtb`) | 0.8782 | 0.8138 | 0.5195 |
| MAPFoSt plain (LOSO) | 0.0418 | 0.0418 | 0.0418 |
| MAPFoSt + RTB (LOSO) | 0.1858 | 0.1858 | 0.1494 |
| BEACON GP-BO plain (LOSO) | 0.2262 | 0.1221 | 0.0314 |
| BEACON GP-BO + RTB normvar (LOSO) | 0.2365 | 0.1336 | 0.0327 |
| BEACON GP-BO + RTB lmin_ms (LOSO) | 0.2432 | 0.1382 | 0.0359 |
| Iterated pure CNN best of 8 (LOSO) | 0.3219 | 0.3080 | 0.2413 |
| PhysicsAFAS (LOSO) | 0.9047 | 0.8754 | 0.5740 |
| 66c8736 Ours (Wave-3, 10 cands LOSO) | 0.9739 | 0.9233 | 0.6827 |
| Idea C pure multi-frame voter (LOSO) | 0.0512 | 0.0512 | 0.0512 |
| **Idea C C4-pair -> PhysicsAFAS (LOSO)** | **0.9667** | **0.9154** | **0.7229** |
| Combined `66c8736` 10 + Idea C 21 candidates (LOSO; not the unified 61-candidate controller of `replay.py` §14) | 0.9635 | 0.9154 | 0.7229 |

### 2.2 Seed-0 (`2,560`), Interior Real-Only (`13,730`), and Seed-0 Interior (`1,393`)

| Method | Seed-0 (`2,560`) Cap 50 / 25 / 15 | Interior (`13,730`) Cap 50 / 25 / 15 | Seed-0 Interior (`1,393`) Cap 50 / 25 / 15 |
|---|---:|---:|---:|
| RL ONNX + RTB (`rl_rtb`) | 0.8859 / 0.8266 / 0.5758 | 0.8921 / 0.8427 / 0.5934 | 0.9038 / 0.8507 / 0.6368 |
| MAPFoSt + RTB (LOSO) | 0.1801 / 0.1801 / 0.1406 | 0.2176 / 0.2176 / 0.1853 | 0.2297 / 0.2297 / 0.1888 |
| BEACON GP-BO plain (LOSO) | 0.2328 / 0.1172 / 0.0328 | 0.2881 / 0.1495 / 0.0519 | 0.3159 / 0.1536 / 0.0531 |
| BEACON GP-BO + RTB lmin_ms (LOSO) | 0.2504 / 0.1332 / 0.0367 | 0.3104 / 0.1685 / 0.0607 | 0.3403 / 0.1766 / 0.0610 |
| Iterated pure CNN best of 8 (LOSO) | 0.2887 / 0.2719 / 0.2152 | 0.3347 / 0.3213 / 0.2551 | 0.3073 / 0.2936 / 0.2333 |
| PhysicsAFAS (LOSO) | 0.9223 / 0.9008 / 0.6387 | 0.9182 / 0.8875 / 0.5736 | 0.9318 / 0.9110 / 0.6152 |
| 66c8736 Ours (Wave-3, 10 cands LOSO) | 0.9750 / 0.9375 / 0.7168 | 0.9824 / 0.9315 / 0.6991 | 0.9849 / 0.9505 / 0.7322 |
| **Idea C C4-pair -> PhysicsAFAS (LOSO)** | **0.9691 / 0.9320 / 0.7570** | **0.9730 / 0.9227 / 0.7326** | **0.9749 / 0.9375 / 0.7674** |

### 2.3 Detailed Metrics — All 25,346 Starts

| Cap | Method | Exact | Macro | L1<=1 | Steps | Fail L1 | Trunc | OOB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | BEACON GP-BO plain (LOSO) | 0.2262 | 0.2419 | 0.2538 | 24.12 | 10.78 | 0.000 | 0.540 |
| 50 | BEACON GP-BO + RTB lmin_ms (LOSO) | 0.2432 | 0.2576 | 0.2878 | 24.15 | 10.17 | 0.000 | 0.540 |
| 50 | 66c8736 Ours (Wave-3, 10 cands LOSO) | 0.9739 | 0.9759 | 0.9742 | 28.67 | 7.61 | 0.000 | 0.009 |
| 50 | Idea C C4-pair -> PhysicsAFAS (LOSO) | 0.9667 | 0.9703 | 0.9667 | 25.46 | 6.20 | 0.000 | 0.001 |
| 25 | BEACON GP-BO + RTB lmin_ms (LOSO) | 0.1382 | 0.1431 | 0.2203 | 12.65 | 9.27 | 0.000 | 0.540 |
| 25 | 66c8736 Ours (Wave-3, 10 cands LOSO) | 0.9233 | 0.9374 | 0.9291 | 22.07 | 5.17 | 0.000 | 0.009 |
| 25 | Idea C C4-pair -> PhysicsAFAS (LOSO) | 0.9154 | 0.9313 | 0.9205 | 21.32 | 4.57 | 0.000 | 0.001 |
| 15 | BEACON GP-BO + RTB lmin_ms (LOSO) | 0.0359 | 0.0375 | 0.1214 | 13.36 | 5.10 | 0.000 | 0.112 |
| 15 | 66c8736 Ours (Wave-3, 10 cands LOSO) | 0.6827 | 0.7190 | 0.7819 | 14.51 | 2.99 | 0.000 | 0.010 |
| 15 | **Idea C C4-pair -> PhysicsAFAS (LOSO)** | **0.7229** | **0.7625** | **0.8063** | **14.41** | **3.04** | **0.000** | **0.007** |

### 2.4 Paired Bootstrap 95% CIs (`10,000` Resamples over 40 Volumes, `seed=0`)

| Starts | Cap | Comparison | Mean diff (macro pts) | 95% CI | Better? |
|---|---:|---|---:|---|---|
| all | 50 | `66c8736` Ours - BEACON GP-BO plain (LOSO) | +73.40 | +68.42 to +78.49 | yes |
| all | 50 | `66c8736` Ours - BEACON GP-BO + RTB lmin_ms (LOSO) | +71.82 | +67.11 to +76.66 | yes |
| all | 25 | `66c8736` Ours - BEACON GP-BO + RTB lmin_ms (LOSO) | +79.43 | +74.72 to +83.86 | yes |
| all | 15 | `66c8736` Ours - BEACON GP-BO + RTB lmin_ms (LOSO) | +68.15 | +60.22 to +75.54 | yes |
| interior | 50 | `66c8736` Ours - BEACON GP-BO + RTB lmin_ms (LOSO) | +64.44 | +57.89 to +71.28 | yes |
| interior | 15 | `66c8736` Ours - BEACON GP-BO + RTB lmin_ms (LOSO) | +67.91 | +60.27 to +75.04 | yes |
| all | 50 | Idea C -> PhysicsAFAS - BEACON + RTB lmin_ms (LOSO) | +71.27 | +66.39 to +76.26 | yes |
| all | 50 | Idea C -> PhysicsAFAS - `66c8736` Ours (LOSO) | -0.55 | -1.99 to +0.52 | spans 0 |
| all | 25 | Idea C -> PhysicsAFAS - `66c8736` Ours (LOSO) | -0.62 | -3.07 to +1.45 | spans 0 |
| **all** | **15** | **Idea C -> PhysicsAFAS - `66c8736` Ours (LOSO)** | **+4.35** | **+1.76 to +6.81** | **yes** |
| **all** | **15** | **Idea C -> PhysicsAFAS - PhysicsAFAS (LOSO)** | **+13.21** | **+9.38 to +17.04** | **yes** |
| **all** | **15** | **Idea C -> PhysicsAFAS - RL ONNX + RTB** | **+20.27** | **+14.78 to +25.87** | **yes** |
| **interior** | **15** | **Idea C -> PhysicsAFAS - `66c8736` Ours (LOSO)** | **+4.08** | **+1.30 to +6.67** | **yes** |

---

## 3. Physics Findings & Ablations

### 3.1 Idea C Zero-Training Kill-Test (`logs/ideac_killtest.json`)
- **Exact orthogonal L2 error decomposition** of `66c8736` LOSO `pm2` CNN across all `25,346` lattice starts:
  - **Offset (specimen bias): `8.8%`** (`7.8%` macro mean across 40 volumes; Z: `16.1%`, X: `7.8%`, Y: `6.5%`).
  - **Scale error: `39.2%`** (Z: `49.2%`, X: `39.1%`, Y: `34.8%`; per-volume slopes p10–p90: `0.27`–`1.43`).
  - **Scatter: `52.1%`** (`59.2%` macro mean). Scale + scatter = **`91.2%`** of total squared error (well above the 50% kill-test threshold).
- **Zero-training 2-reading fusion (`avg_r1_r2`):** Averaging the start reading and landing-point reading with zero retraining drops `miss > 2` from **`66.80%` → `41.87%`** (`-24.93` pts) and mean residual L1 from **`3.644` → `2.715`**.
- **Empirical verification of C4 (90°) stigmator symmetry on real micrographs:** Evaluating the existing `pm2` ONNX models (never trained with 90° rotations) across 4 sessions (`vol_01, vol_08, vol_16, vol_25`, 25 interior points each) confirms `M90 ≈ -I` and `M270 ≈ -I` (both flip `(dx, dy) -> (-dx, -dy)` and preserve `dz`), whereas `flipH` has large off-diagonal coupling (`-0.55` to `-0.86`) because stigmator coil axes are rotated relative to scan axes.

### 3.2 Idea C Multi-Jump "Every Paid Frame Votes" Ablation (`logs/pervolume_ideac.csv.gz`)
Starting from a single 2-frame `p2` focus pair (`p0, p0 + 2z`), every landed frame immediately pairs with all earlier acquired frames across Z, X, and Y at **zero extra diagnostic acquisitions**, updating a calibrated precision-weighted Bayesian posterior (`8`-way symmetry average: 4 C4 rotations × 2 pair orders):

In-sample ablation: each row is one configuration scored on all 40 volumes, with no held-out selection. These rows compare variants; they are not results to quote.

| Variant (one config on all 40 vols; in-sample) | Cap 50 exact | OOB 50 | Cap 25 exact | Cap 15 exact |
|---|---:|---:|---:|---:|
| `ideac:1j:p2:c4:def` (1 pair, 1 jump; *Wave 4: this name is not in `logs/pervolume_ideac.csv.gz`, so this row cannot be replayed*) | 0.9293 | 0.0056 | 0.9103 | 0.6942 |
| `ideac:2j:p2:g1:c4:def` (up to 2 jumps, 3 pairs) | 0.9327 | 0.0065 | 0.9153 | 0.7154 |
| `ideac:3j:p2:g1:c4:def` (up to 3 jumps, 6 pairs) | 0.9340 | 0.0066 | 0.9168 | 0.7230 |
| `ideac:4j:p2:g1:c4:def` (up to 4 jumps) | 0.9342 | 0.0068 | 0.9165 | 0.7237 |
| `ideac:5j:p2:g1:c4:def` (up to 5 jumps) | 0.9342 | 0.0068 | 0.9163 | 0.7240 |
| `ideac:6j:p2:g1:c4:def` (converge-then-PhysicsAFAS) | 0.9343 | 0.0068 | 0.9163 | 0.7241 |
| `ideac:rst4j:pm2:g2:c2:me3` (bounded `c2` + restart) | 0.9685 | 0.0013 | 0.9311 | 0.6497 |

### 3.3 Why Upstream BEACON GP-BO Struggles on SEM-FASTGym
- **`r = 2` (`125`-point box):** `0.0000` OOB (`49.75` steps), `0.1409` exact (`rtb_lm`) / `0.1325` (`plain`) at Cap 50 — safe inside the 2-step open-world margin, but physically cannot reach `(0, 0, 0)` from starts with `L_inf > 2`.
- **`r = 3` (`343`-point box, chosen 7/7 folds at Caps 50 & 25):** reaches `L_inf <= 3`, lifting Cap-50 exact to `0.2432` (`rtb_lm`), at the cost of **`54.00%` immediate `left_area` exits** on boundary starts when querying the normalization corner `start - 3` at step 2. Even on interior starts, 8 steps are consumed before the first GP fit, leaving only 6 BO steps at Cap 15 (`0.0607` exact).

---

## 4. Compute & Runtime Log

- **Idea C 7-fold LOSO training (`colab_train_idea_c.py`):** Cloud `NVIDIA A100-SXM4-40GB`, `898.7 s` (`15.0 min` total for all 7 folds, `5,000` steps × `672` pairs/step per fold, `937,800` encoder + `102,918` pair-head params, `14.67 MB` FP16 ONNX total; `logs/train_log_idea_c.json`).
- **Upstream BEACON GP-BO (`beacon_baseline.py`):** 24-core x86-64 remote CPU (`normvar` cache `600.9 s`, `FastSim` parity `6,480/6,480` exact in `190 s`, all `25,346` starts × `30` configs × `3` modes × `3` caps in `1,253.2 s`).
- **Idea C FastSim closed-loop sweep (`eval_gpu_sota.py eval-ideac`):** 24-core x86-64 remote CPU, `23` variants × `25,346` starts × `3` caps in `168.3 s`.
- **5-Crop DeepFocus (`colab_train_deepfocus5.py`):** the first run stopped when the cloud A100 VM was reclaimed at fold 5 of 7. The Colab re-run was not used. **Update 2026-12-16:** a full 7-fold run on one RTX 3090 (`deepfocus5_loso/train_deepfocus5_rtx3090.py`) is committed and evaluated in `deepfocus5_loso/RESULTS.md` and `RESULTS.md` §18.
