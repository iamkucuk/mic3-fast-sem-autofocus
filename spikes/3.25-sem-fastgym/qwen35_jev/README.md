
# Challenge 3.25 Ablation Sub-Track: Frozen Qwen/Qwen3.5-0.8B + Jev System-1 Head

Isolated ablation sub-track branched off audited commit `157c167`. All files live strictly under `spikes/3.25-sem-fastgym/qwen35_jev/`; zero existing `157c167` files were modified.

**Bottom line (strict 7-fold leave-one-session-out on 2,560 seed-0 starts, 40 volumes, 7 sessions):**
- **Visual physics probe (positive, on par within sessions):** A frozen `Qwen/Qwen3.5-0.8B` linear probe ranks defocus positively inside **40 of 40 volumes** (within-volume mean Spearman **+0.6980**). Inside each left-out session, Qwen linear (`+0.5250` defocus, `+0.3081` astigmatism, `+0.5535` total L1) is roughly level with classical 8-dimensional SEM physics features (`+0.5090 / +0.2953 / +0.5340`); its larger pooled lead (`+0.4281` vs `+0.2808` on L1) comes mostly from between-session offsets.
- **Initializer routing (null / no gain over `979b1fe`):** Routing between `bounded_cnn_jump` (`979b1fe`) and `idea_c_pair` (`028c3f8`) from frozen start-bracket embeddings gives **no gain over always running `979b1fe` at any cap** (`Cap 50`: 2,524 vs 2,524; `Cap 25`: 2,390 LOSO-tau / 2,408 `p>=0.50` vs 2,412; `Cap 15`: 1,921 / 1,925 vs 1,924 and `ee85bc8` 1,936).
- **Stop-confidence (no clear gain over fair physics/telemetry baselines):** Frozen Qwen3.5 vision-only reaches Cap-50 AUROC `0.7517` (resting on **6 distinct failure micrographs across 4 volumes**, 40-volume bootstrap 95% CI `0.4649` to `0.9390`, spanning chance) and catches 23 of 36 failures at 8.36% flag rate (plus 191 false alarms on 3 volumes' in-focus frames). A single zero-fitting observable (`steps_used`) reaches Cap-50 AUROC **0.8241** (`path_l1`: **0.8399**), a fair **per-cap physics head** reaches pooled AUROC **0.8626** (Cap 50 `0.7470`, Cap 25 `0.7926`, Cap 15 `0.7671`), and inside session `2026-10-08` (31 of 36 Cap-50 failures) physics ranks failures higher than vision (`0.9806` pooled physics / `0.9129` `steps_used` vs `0.8657` vision). Pooled vision+physics vs pooled physics (`0.8270` vs `0.8238`, `+0.0031`, CI `−0.0320` to `+0.0408`) is indistinguishable from zero, and per-cap vision+physics (`0.8435`) trails per-cap physics (`0.8626`).

This ablation honestly characterizes where frozen general VLM representations match versus trail task-specialized microscopy models and simple episode telemetry.

## 1. Architecture & Protocol

- **Frozen VLM Backbone (Pinned):** `Qwen/Qwen3.5-0.8B` (`Qwen3_5ForConditionalGeneration`, `hidden_size=1024`, `bfloat16`, **Apache-2.0**), pinned to Hugging Face snapshot revision `2fc06364715b967f1860aea9cf38778875588b17` (safetensors SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`), loaded locally with `local_files_only=True`, `eval()`, `requires_grad_(False)`, and `torch.no_grad()`. Zero backprop through the backbone.
- **Zero Privileged Inputs:** Each unique observed SEM micrograph (`388x388` uint8 resized cleanly to `256x256` RGB) + literal text prompt `"SEM autofocus step, budget=cap"` is encoded once (`7,438` unique frames across 40 volumes; Apple Silicon MPS peak `1.82 GB`, ~18 min). Visual-token last-layer hidden states (64 tokens) are mean-pooled and L2-normalized to 1024 dims.
- **Two-Stage Lightweight PyTorch Heads (`206.6 KB` total in float32 across all 7 folds, <1 MB cap):**
  1. **Stage 1 (Visual Physics Bottleneck, `1024 -> 3` L2 linear):** Fitted strictly on the 6 training sessions' real start micrographs (inner-6-fold LOSO L2 $\lambda \in \{5\text{k}, 15\text{k}, 30\text{k}, 50\text{k}\}$) to predict $(|z|, |x|+|y|, L_1)$. This reduces specimen/session confounding relative to direct binary failure fitting, though specimen-level offsets remain (see Section 2c).
  2. **Stage 2 (Nested Inner-6-Fold Cross-Fitted Heads):** Fitted strictly on inner-6-fold out-of-session Stage-1 outputs inside the 6 training sessions (zero left-out-fold rows touched):
     - `route_initializer`: `{idea_c_pair, bounded_cnn_jump}` from shared start-bracket frames `(p0, p0+2z)` ONLY (strictly counted inside cap 50/25/15). Applies a positive calibration slope floor `min_slope=0.35`, active in **17 of 21** fold×cap calibrators due to small discordant counts; its output is therefore a temperature-bounded routing score rather than an unconstrained Platt probability.
     - `stop_confidence`: `{high_confidence_stop, uncertain_stop}` evaluated with 5 fitted heads (vision-only, pooled physics, pooled vision+physics, **fair per-cap physics**, and **fair per-cap vision+physics**) plus zero-fitting `steps_used` / `path_l1` and trivial LOSO cap-rate controls. Flag thresholds are chosen strictly on training-session inner-OOF probabilities enforcing training flag rate `<= 15%`.

## 2. Strict 7-Fold LOSO Results (2,560 Seed-0 Starts, 40 Volumes, 7 Sessions)

Every table entry below is independently recomputed and checked at tolerance `<= 1e-4` (`<= 0.011` pts for 2-decimal bootstrap CIs) by `replay_qwen35_jev.py --replay` from `artifacts/episodes_qwen35_jev_seed0.csv.gz` and `artifacts/jev_heads_7fold.npz`.

### 2a. Visual Physics Sanity Probe (n = 2,560 unique start micrographs)

| Probe Model (strict 7-fold LOSO) | Target | Pooled Spearman r | Within-Session Mean r | Within-Volume Mean r (>0) | MAE |
|---|---|---:|---:|---:|---:|
| Frozen Qwen3.5-0.8B (`1024 -> 3` L2 linear) | Defocus `\|z\|` | +0.4172 | +0.5250 | **+0.6980 (40/40)** | 1.0282 |
| Frozen Qwen3.5-0.8B (`1024 -> 3` L2 linear) | Astigmatism `\|x\|+\|y\|` | +0.2463 | +0.3081 | +0.3789 (39/40) | 1.4133 |
| Frozen Qwen3.5-0.8B (`1024 -> 3` L2 linear) | Total residual `L1` | +0.4281 | +0.5535 | +0.6979 (40/40) | 1.7159 |
| Frozen Qwen3.5-0.8B (`1024 -> 16 -> 3` MLP) | Defocus / Astig / L1 | +0.3754 / +0.1908 / +0.3855 | +0.4644 / +0.2660 / +0.4810 | +0.5987 / +0.2998 / +0.5805 | 1.0914 / 1.6125 / 1.9439 |
| Classical 8D SEM physics (MLP-16) | Defocus `\|z\|` | +0.2974 | +0.5090 | +0.5666 (39/40) | 1.1025 |
| Classical 8D SEM physics (MLP-16) | Astigmatism `\|x\|+\|y\|` | +0.1461 | +0.2953 | +0.3204 (37/40) | 1.5268 |
| Classical 8D SEM physics (MLP-16) | Total residual `L1` | +0.2808 | +0.5340 | +0.5752 (39/40) | 1.9544 |
| Constant training-session mean | Defocus / Astig / L1 | −0.1632 / −0.2210 / −0.2881 | n/a | n/a | 1.1288 / 1.4618 / 1.9087 |

*(Inside sessions, Qwen linear and classical 8D physics are within `0.01–0.02` Spearman r across all 3 targets; Qwen leads in 5/7 sessions on defocus and 4/7 on astigmatism and L1. Negative pooled correlation for the constant baseline reflects leave-one-group-out prior shift across different grid sizes.)*

### 2b. `route_initializer: {idea_c_pair, bounded_cnn_jump}` (Honest Live FastSim Execution)

Every routed episode runs live from Step 1 in `FastSim` (`0` budget violations, `0` parity mismatches vs prefixed arm across all `7,680` episodes; `0` diffs vs parent `logs/pervolume_strata.csv.gz` on `979b1fe`). When Idea C uses a `p2` start (`(0, +2)`), a routed `979b1fe` arm probes `+2` before `−2` (reverse of standalone order; `0` outcome, step, or final-L1 differences on all affected rows). Paired 40-volume bootstrap 95% CIs use 10,000 resamples (`seed=0`).

| Cap | Jev (LOSO-tau) | Jev (`p>=0.50`) | `979b1fe` | `ee85bc8` | Idea C (FP16) | Oracle UB | Disc AUROC (n) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.9859 (2,524) | 0.9859 (2,524) | 0.9859 (2,524) | 0.9859 (2,524) | 0.9695 (2,482) | 0.9871 (2,527) | 0.3889 (48) |
| 25 | 0.9336 (2,390) | 0.9406 (2,408) | **0.9422 (2,412)** | 0.9297 (2,380) | 0.9316 (2,385) | 0.9625 (2,464) | 0.5630 (131) |
| 15 | 0.7504 (1,921) | 0.7520 (1,925) | 0.7516 (1,924) | **0.7562 (1,936)** | **0.7562 (1,936)** | 0.8441 (2,161) | 0.4803 (462) |

Paired 40-volume bootstrap differences (percentage points, 95% CI):

| Cap | Rule | Minus `979b1fe` | Minus `ee85bc8` | Minus Idea C |
|---:|---|---:|---:|---:|
| 50 | LOSO-tau & `p>=0.50` (0.0% Idea C) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +1.64 [+0.35, +3.59] |
| 25 | LOSO-tau (47.1% Idea C) | −0.86 [−2.77, +0.66] | +0.39 [−0.27, +1.37] | +0.20 [−0.43, +1.09] |
| 25 | `p>=0.50` (3.4% Idea C) | −0.16 [−0.35, +0.00] | +1.09 [−0.59, +3.12] | +0.90 [−0.82, +2.97] |
| 15 | LOSO-tau (66.0% Idea C) | −0.12 [−1.76, +1.45] | −0.59 [−1.72, +0.70] | −0.59 [−1.72, +0.70] |
| 15 | `p>=0.50` (66.3% Idea C) | +0.04 [−1.76, +1.80] | −0.43 [−1.45, +0.66] | −0.43 [−1.45, +0.66] |

**Honest conclusion:** The router provides **no gain over always running `979b1fe` at any cap**. At Cap 25, `p>=0.50` routes 96.6% of episodes to `979b1fe` (only 86 of 2,560 to Idea C), so its `+1.09` pt difference above `ee85bc8` (CI spans 0) reflects `979b1fe`'s own margin rather than routing skill.

### 2c. `stop_confidence: {high_confidence_stop, uncertain_stop}`

Evaluated strictly 7-fold LOSO on all `7,680` routed episodes (`845` failures: `36` at Cap 50, `170` at Cap 25, `639` at Cap 15; development — not blind). **Within-Sess AUROC** is a pair-weighted diagnostic comparing failures and successes strictly inside the same left-out session (not a deployable fixed-threshold result).

| Model (strict 7-fold LOSO) | Slice | Pooled AUROC | Within-Sess AUROC | Brier | ECE-10 | Flag Rate (<=15% opt) | Prec | Rec | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen35_vision_only` (stop frame only) | Pooled | 0.6580 | 0.6917 | 0.0954 | 0.0462 | 12.45% | 0.251 | 0.284 | 0.2665 |
| `qwen35_vision_only` | Cap 50 | 0.7517 | 0.8718 | 0.0286 | 0.0889 | 8.36% | 0.107 | 0.639 | 0.1840 |
| `qwen35_vision_only` | Cap 25 | 0.6878 | 0.7845 | 0.0640 | 0.0475 | 15.78% | 0.057 | 0.135 | 0.0801 |
| `qwen35_vision_only` | Cap 15 | 0.6480 | 0.6647 | 0.1938 | 0.1434 | 13.20% | 0.574 | 0.304 | 0.3971 |
| `observable_physics_only_ablation` (pooled head) | Pooled | 0.8238 | 0.9237 | 0.0723 | 0.0143 | 8.06% | 0.481 | 0.353 | 0.4071 |
| `observable_physics_only_ablation` (pooled head) | Cap 50 | 0.3829 | 0.9815 | 0.0168 | 0.0252 | 8.16% | 0.029 | 0.167 | 0.0490 |
| `observable_physics_only_ablation` (pooled head) | Cap 25 | 0.7345 | 0.9069 | 0.0500 | 0.0284 | 2.93% | 0.707 | 0.312 | 0.4327 |
| `observable_physics_only_ablation` (pooled head) | Cap 15 | 0.7535 | 0.8521 | 0.1501 | 0.0396 | 13.09% | 0.713 | 0.374 | 0.4908 |
| `qwen35_vision_plus_physics` (pooled head) | Pooled | 0.8270 | 0.9264 | 0.0698 | 0.0221 | 12.73% | 0.356 | 0.412 | 0.3818 |
| `qwen35_vision_plus_physics` (pooled head) | Cap 50 | 0.5330 | 0.9850 | 0.0183 | 0.0301 | 15.55% | 0.030 | 0.333 | 0.0553 |
| `qwen35_vision_plus_physics` (pooled head) | Cap 25 | 0.7573 | 0.9110 | 0.0489 | 0.0325 | 7.70% | 0.365 | 0.424 | 0.3924 |
| `qwen35_vision_plus_physics` (pooled head) | Cap 15 | 0.7763 | 0.8616 | 0.1422 | 0.0489 | 14.96% | 0.689 | 0.413 | 0.5166 |
| **`observable_physics_per_cap` (fair per-cap baseline)** | **Pooled** | **0.8626** | 0.9221 | 0.0699 | 0.0335 | 11.82% | 0.381 | 0.409 | 0.3948 |
| **`observable_physics_per_cap` (fair per-cap baseline)** | Cap 50 | 0.7470 | 0.8171 | 0.0160 | 0.0173 | 15.51% | 0.055 | 0.611 | 0.1016 |
| **`observable_physics_per_cap` (fair per-cap baseline)** | **Cap 25** | **0.7926** | **0.9211** | **0.0435** | 0.0282 | 5.59% | 0.441 | 0.371 | 0.4026 |
| **`observable_physics_per_cap` (fair per-cap baseline)** | **Cap 15** | 0.7671 | 0.8409 | 0.1502 | 0.0573 | 14.37% | 0.709 | 0.408 | **0.5184** |
| `qwen35_vision_plus_physics_per_cap` | Pooled | 0.8435 | 0.9100 | 0.0717 | 0.0178 | 9.27% | 0.504 | 0.425 | 0.4611 |
| `qwen35_vision_plus_physics_per_cap` | Cap 50 | 0.5765 | 0.8718 | 0.0144 | 0.0036 | 7.11% | 0.126 | 0.639 | 0.2110 |
| `qwen35_vision_plus_physics_per_cap` | Cap 25 | 0.7290 | 0.8942 | 0.0511 | 0.0181 | 2.73% | 0.800 | 0.329 | 0.4667 |
| `qwen35_vision_plus_physics_per_cap` | Cap 15 | 0.7502 | 0.8327 | 0.1496 | 0.0394 | 17.97% | 0.609 | 0.438 | 0.5096 |

**Zero-fitting & trivial controls (same 7,680 episodes):**
- **`steps_used` alone (0 learned weights):** Cap-50 AUROC **0.8241**, Cap-25 `0.6214`, Cap-15 `0.4686`. **`path_l1` alone:** Cap-50 AUROC **0.8399**, Cap-25 `0.5051`, Cap-15 `0.3939`.
- **Cap identity only (pooled AUROC):** `0.7673` (most of pooled `0.82–0.86` reflects the strong base-rate shift across caps 50 / 25 / 15).
- **Trivial LOSO cap-rate baseline Brier:** `0.0930` pooled (`0.0142` Cap 50, `0.0652` Cap 25, `0.1996` Cap 15). Notice that **all 5 fitted heads have worse Cap-50 Brier than the trivial cap-rate baseline `0.0142`** (`0.0144` to `0.0286`), pooled `qwen35_vision_plus_physics` (`0.0183`) is **worse** than pooled `observable_physics_only_ablation` (`0.0168`) at Cap 50, and `qwen35_vision_only` pooled Brier (`0.0954`) is worse than `0.0930`.

**Honest Cap-50 analysis:**
- Why did the pooled physics head score `0.3829` at Cap 50? Because `steps/cap` predicts failure positively at Cap 50 (`0.8241`) and reverses at Cap 15 (`0.4686`), so fitting one shared linear head across all caps cancels the steps weight to ~0 while introducing between-session score-level shifts. Fitting a **fair per-cap physics head** raises Cap-50 AUROC to `0.7470` (61.1% recall at 15.51% flag rate) and pooled AUROC to `0.8626`.
- **Inside session `2026-10-08` (holding 31 of 36 Cap-50 failures):** pooled physics ranks failures at **0.9806**, `steps_used` alone at **0.9129**, `qwen35_vision_only` at **0.8657**, and `observable_physics_per_cap` at **0.8129**.
- **Sample size & false alarms at Cap 50:** The 36 Cap-50 failures sit in **6 distinct failure micrographs across 4 volumes** (`vol_16`, `vol_21`, `vol_22`, `vol_24`). `qwen35_vision_only`'s Cap-50 AUROC (`0.7517`) has a 40-volume bootstrap 95% CI of **`0.4649` to `0.9390`** (includes chance), and `steps_used` minus vision is `+0.0724` (CI `−0.5479` to `+0.2748`, not significant). Its 214 Cap-50 flags consist of 23 failures (3 distinct failure micrographs) plus **191 false alarms on 3 volumes' in-focus optimum frames** (`vol_22`, `vol_27`, `vol_39`).
- **Pooled Vision+Physics vs Physics-only:** Pooled `qwen35_vision_plus_physics` (`0.8270`) minus `observable_physics_only_ablation` (`0.8238`) is `+0.0031` (40-volume bootstrap 95% CI `−0.0320` to `+0.0408`, indistinguishable from 0). Per-cap `qwen35_vision_plus_physics_per_cap` (`0.8435`) minus `observable_physics_per_cap` (`0.8626`) is `−0.0191` (CI `−0.0526` to `+0.0202`).

## 3. Disclosures & Caveats

- **Iteration & Holdout Disclosure:** Head architecture and calibration were refined across three iterations (`v1` direct 1024-d heads → `v2` Stage-1 physics bottleneck → `v3` fair per-cap physics baselines & live weight-parity replay) after inspecting 7-fold LOSO results on these 40 volumes. There is no separate untouched holdout set beyond the 7 acquisition sessions.
- **Start-Set Scope:** Evaluated on all `2,560` Day-0 seed-0 starts (`40 volumes × 64 starts`, `7,438` unique frames, ~18 min MPS). Scaling to all `25,346` starts (`36,962` unique frames, ~75 min MPS) exceeded the 25-minute throughput ceiling.
- **Idea C FP16 Parity:** Uses the committed FP16 ONNX bundle (`bundle_ideac/`), differing from the original `028c3f8` GPU run by `1 / 3 / 2` per-volume counts at caps `50 / 25 / 15` (same documented behavior as `ideac_stopflag.py`). `979b1fe` matches `logs/pervolume_strata.csv.gz` with `0` differences across all 40 volumes × 3 caps.

## 4. Judge Replay & Reproducibility

### Fast CPU Replay (Stdlib + NumPy Only, Zero Dataset, Zero Torch)

Requires a Python environment with NumPy installed (system `/usr/bin/python3` on macOS does not ship NumPy):

```bash
python3 spikes/3.25-sem-fastgym/qwen35_jev/replay_qwen35_jev.py --replay
```

Checks performed (exits `1` if any checked hash, revision-string presence, live fixture forward-pass parity, invariant, or recomputed metric fails beyond `1e-4` / `0.011` pts):
1. Verifies the presence of a 40-char HF revision string in `manifest_sha256.json`, plus SHA-256 hashes and byte sizes of `artifacts/jev_heads_7fold.npz` (`211,598 B`, 336 float32 tensors), `artifacts/episodes_qwen35_jev_seed0.csv.gz` (`533,237 B`, 7,680 rows), and `artifacts/weight_parity_check.npz` (`184,100 B`, 21 rows).
2. Checks finite values and non-zero L2 norms on learned Stage-1 probe and physics weight matrices, and executes a **live pure-NumPy forward pass** through all 21 fold×cap weight heads in `jev_heads_7fold.npz` on the 21 committed rows of `weight_parity_check.npz`, asserting `max |diff| <= 1e-4` against the CSV predictions (verified `<= 5.41e-06`; catches weight edits that affect those 21 fixture rows).
3. Verifies step-budget invariants, zero-stitching arm parity, all 7,680 routing decisions, and all 76,800 binary stop flags against thresholds stored in `jev_heads_7fold.npz`, plus the parent `979b1fe` cross-check against `../logs/pervolume_strata.csv.gz` when that parent log file is present.
4. Independently recomputes and verifies from the episode table: every probe row (all 4 models × 3 targets), every routing/baseline/oracle count and all 18 paired 40-volume routing bootstrap 95% CIs, every stop-confidence table metric (all 5 heads × 4 slices × both operating points: pooled/within-session AUROC, Brier, ECE-10, flag rate, precision, recall, F1), simple/trivial baselines (`steps_used`, `path_l1`, cap-only AUROC, LOSO cap-rate Brier), and specific Cap-50 diagnostics (`n_failures`, `session_2026_10_08_n_failures`, `n_distinct_failure_micrographs`, and session `2026-10-08` AUROCs for vision-only, pooled physics, per-cap physics, and `steps_used`). The 4 stop-confidence volume-bootstrap CIs and the detailed Cap-50 false-alarm volume breakdown (`191` false alarms on `vol_22`, `vol_27`, `vol_39`) come from the evaluation run (`train_jev_head.py`) and are recorded in `manifest_sha256.json` rather than re-bootstrapped inside `replay_qwen35_jev.py`.

### Full Extraction & Training Pipeline

Re-running extraction and head training from scratch requires:
1. Local Hugging Face cache of `Qwen/Qwen3.5-0.8B` at pinned revision `2fc06364715b967f1860aea9cf38778875588b17` (Apache-2.0).
2. Read-only SEM-FASTGym checkout containing the V1.0 dataset (`data/sem_fastgym_v1`) plus three uncommitted scratch caches produced by the parent 3.25 pipeline:
   - `cache/frames_v1/vol_*.npz` (per-frame physics features from `fastsim.py build`)
   - `runs/pred_cnn_pm2.csv` and `runs/cnn_margin/pm2_vol_*.npz` (leave-session-out CNN predictions)
   - `w4/ideac/emb_cache/vol_*.npz` and `w4/ideac/pair_head_*.npz` (rebuilt FP16 Idea C embeddings and pair heads from `ideac_stopflag.py ideac`)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u spikes/3.25-sem-fastgym/qwen35_jev/extract_qwen35_embeddings.py --batch-size 64 --device mps
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u spikes/3.25-sem-fastgym/qwen35_jev/train_jev_head.py --pool emb_img
```

## 5. Third-Party Attribution

Full pinned-revision and license table is recorded in [THIRD_PARTY_QWEN35.md](THIRD_PARTY_QWEN35.md).
