> **Evidence level** (all numbers below are **development**, not blind: Test-14 has 19 recorded looks in `BLIND_LOOKS.md` (last look 2026-12-17 19:47 CET), `PhysicsAFAS` thresholds were chosen on all 40 volumes [`controller.py:5-7`], and 7-fold LOSO trains across Test-14's two days).

# Challenge 3.25 — Orthogonal PCP-C3 + Neural System-1 & Zero-Weight Physics-Polish Track

**Branch:** `feat-325-pcp-neural-fusion` (branched cleanly off audited `b2a1ae4`; all new files isolated strictly inside `spikes/3.25-sem-fastgym/pcp_fusion/`; zero edits to any existing `b2a1ae4` file or `pixel_code_policy.py`).

## 1. Executive Summary

We evaluate two strictly causal, zero-privileged-input unified controllers combining zero-weight astigmatic blur-matrix optics (`PixelCodePolicy C3`, frozen commit `065f6f2`, SHA-256 `c703eca0509b71cc...`), worst-axis structure-tensor local peak verification (`PhysicsAFAS`, zero neural weights), and the audited neural System-1 Unified Controller (`b2a1ae4`):

1. **Clean Regime Fusion (`RegimeFusionController`, zero retraining, zero stitching):** One unified budget-aware controller reading only `sim.steps_remaining` before the first move (`0` extra steps): `steps_remaining < 20` (Cap 15) routes to frozen `PixelCodePolicy C3` (0 neural weights, `3.37 ms/call` live CPU), and `steps_remaining >= 20` (Caps 25 & 50) routes to audited System-1 Unified (`b2a1ae4`).
   - **Switch-point & neural-arm disclosure:** The `steps_remaining < 20` switch point was **hand-set**, not selected on Train-26. On Train-26 alone, `PCP-C3` beats `b2a1ae4` at Cap 25 (`95.99%`, `14,533/15,140` vs `93.59%`, `14,169/15,140`), so a Train-26-selected switch would pick `PCP-C3` at Cap 25 and score `84.22%` instead of `92.13%` on Test-14. Inside the `>= 20` neural branch, System-1 (`b2a1ae4`) also uses an internal `total_budget >= 38` bucket switch (`Cap 50` vs `Cap 25`) and `7`-fold LOSO weight sets (one per left-out session, zero retraining).
   - **PRIMARY Test-14 (`vol_18..vol_31`, 10,206 starts; development, not blind — excluded from handoff tuning only, and PCP-C3 Test-14 failures were already on record in commit `1ac4959`):** **97.06% / 92.13% / 75.22%** exact match at Caps 50 / 25 / 15 (`80.74%` Cap-15 interior; `0.0001` Cap-50 OOB). Preserves `b2a1ae4`'s **+11.71 pts** Cap-50 advantage over standalone PCP-C3 (95% CI `+1.96` to `+26.63`), shows a **borderline / seed-dependent** `+2.28 pts` Cap-25 gain over `ee85bc8` (seed-0 95% CI `+0.01` to `+5.10`; lower bound `> 0` in 13/20 seeds), and adds `+9.03 pts` over `b2a1ae4` (`+12.37` over `979b1fe`, `+8.41` over `ee85bc8`) at Cap 15.
   - **SECONDARY Full-40 (25,346 starts; development):** **98.30% / 93.00% / 82.89%** (`98.71% / 93.69% / 85.16%` across 13,730 interior starts), clearing 95% volume-bootstrap significance at Cap 15 over `979b1fe` (`+11.73 pts`, CI `+5.78` to `+17.29`), `ee85bc8` (`+9.98 pts`, CI `+4.13` to `+15.36`), and `b2a1ae4` (`+9.96 pts`, CI `+4.25` to `+15.32`).

2. **Orthogonal Zero-Weight Physics-Jump + Local Peak Polish (`PCPPhysicsPolishController`, 0 neural weights):** Stage 1 runs frozen `PixelCodePolicy C3` until convergence or 1-step reserve (`full_then_polish_r1_me6`, selected on Train-26 ONLY with zero Test-14 volumes loaded during handoff tuning); Stage 2 hands all already-acquired frames (`prior`) at zero move cost to default `PhysicsAFASController()` to select and verify the peak via isotropic worst-axis gradient structure-tensor curvature (`lambda_min`) + diagonal/shoulder/coarse escapes.
   - **Important development-scope disclosure:** Test-14 is **NOT blind or strictly untouched for Stage 2** — `PhysicsAFAS` (`../controller.py:5-7, 169-170`) was originally designed and its default thresholds chosen while viewing all 40 volumes (not a blind or held-out design). Furthermore, Test-14 was excluded from handoff tuning only; PCP-C3's Test-14 failures (including `vol_25` 0/729) were already on record in commit `1ac4959` before `PhysicsAFAS` was added as Stage 2.
   - **PRIMARY Test-14 (10,206 starts; development, not blind — excluded from handoff tuning only, Stage-2 `PhysicsAFAS` designed viewing all 40 vols):** **94.54% / 92.55% / 79.39%** exact match at Caps 50 / 25 / 15 (`85.78%` Cap-15 interior; `9.47 ms/call` live CPU; **0 neural weights**).
     - Fixes `vol_25`'s `L1=1` `(0,0,-1)` tie-break flip: **0/729 (0.00%) -> 729/729 (100.00%)** at Cap 50, **3/729 (0.41%) -> 723/729 (99.18%)** at Cap 25, and **30/729 (4.12%) -> 454/729 (62.28%)** at Cap 15; also fixes `vol_22` to **729/729 (100.00%)** at Cap 50.
     - **Single-volume Cap-15 concentration disclosure:** `424` of the `426` extra Test-14 Cap-15 hits over plain `PCP-C3` come from `vol_25` alone (`vol_22` +1, `vol_24` +1; on Train-26 polish changes only `1` of `15,140` Cap-15 episodes [`vol_35`: 728->729], with **0 hit->miss regressions** across all `25,346` Cap-15 starts). With `vol_25` repaired, Test-14 Cap-15 95% CIs exceed 0 vs `979b1fe` (`+16.54 pts`, CI `+7.61` to `+25.79`), `ee85bc8` (`+12.58 pts`, CI `+3.10` to `+21.64`), and `b2a1ae4` (`+13.21 pts`, CI `+3.95` to `+22.11`), and Cap 25 reaches `92.55%` vs `b2a1ae4` `92.13%`; **holding `vol_25` fixed at plain `PCP-C3`, all three Test-14 Cap-15 CIs span 0** (matching plain `PCP-C3`; see §2b).
   - **SECONDARY Full-40 (25,346 starts; development):** **96.14% / 94.84% / 84.58%** (`96.64% / 95.64% / 87.25%` interior). At Cap 25 on Full-40, clears 95% volume-bootstrap significance over all four baselines (`979b1fe`, `ee85bc8`, `b2a1ae4`, and standalone `PCP-C3`); at Cap 15 on Full-40, clears 95% CIs over the three neural baselines (`979b1fe`, `ee85bc8`, `b2a1ae4`) and yields a **small positive gain** over plain `PCP-C3` (`+1.46 pts`, lower bound `+0.0034 pts`: 4 vols better, 36 equal, 0 worse).

3. **Verification & Reproducibility:**
   - **0 / 432 mismatches** on live un-memoized `SEMSimulator` verification (`216` `RegimeFusion` + `216` `PCP->PhysPolish` across all 14 Test-14 + 4 Train-26 volumes x 4 starts x 3 caps; raw `uint8` micrographs, live FFT & OpenCV, live CPU ONNX). Live parity (`0/432`) and CPU latency (`3.37` / `9.47 ms/call`) are logged from the live evaluation run (`logs/pcp_fusion_results.json`) and are not re-executed in offline stdlib replay.
   - **0 / 50,692 diffs** between `RegimeFusion` (Caps 50/25) and `b2a1ae4`'s `jev_episodes.csv.gz`; **0 / 40 volume diffs** between `RegimeFusion` (Cap 15) and frozen `PCP-C3`.
   - Pure-stdlib `replay_pcp_fusion.py --replay` verifies all **15** SHA-256 checksums (frozen `vendor_pcp_c3_065f6f2.py`, frozen `../models/jev_system1_loso.json.gz`, 6 track logs/episode tables, and all 7 parent baseline logs), independently recomputes all `152,076` episode rows (`76,038` x 2), exits `0` well inside its `< 15 s` CPU cap (about 1.6 s measured), and exits `1` on any tamper.

---

## 2. PRIMARY: Test-14 Results (`vol_18..vol_31`, 10,206 all / 5,670 interior starts; development)

Sessions `2026-10-08` and `2026-10-29` (14 volumes: 7 per session). **Scope note (not blind):** Test-14 was excluded from handoff tuning only (`logs/train26_handoff_tuning.json`, zero Test-14 vols loaded). PCP-C3's Test-14 failures (including `vol_25` 0/729) were already on record in commit `1ac4959` before `PhysicsAFAS` was added as Stage 2, and Stage-2 `PhysicsAFAS` (`../controller.py:5-7, 169-170`) was originally designed while viewing all 40 volumes (so Test-14 is **not** blind or strictly untouched for Stage 2 of `PCP->PhysPolish`).

| Method | Cap 50 exact | Cap 25 exact | Cap 15 exact | Cap 15 Interior | OOB 50 | Steps 15 |
|---|---:|---:|---:|---:|---:|---:|
| **Regime Fusion (`<20`->PCP-C3, `>=20`->b2a1ae4)** | **0.9706 (9,906/10,206)** | 0.9213 (9,403/10,206) | 0.7522 (7,677/10,206) | 0.8074 | **0.0001** | 14.09 |
| **PCP-C3 -> PhysicsAFAS Polish (0 neural weights)** | 0.9454 (9,649/10,206) | **0.9255 (9,446/10,206)** | **0.7939 (8,103/10,206)** | **0.8578** | 0.0090 | 14.32 |
| System-1 Unified (`b2a1ae4`, neural LOSO) | 0.9706 (9,906/10,206) | 0.9213 (9,403/10,206) | 0.6619 (6,755/10,206) | 0.6891 | 0.0001 | 14.54 |
| Unified 61-cand (`ee85bc8`, neural LOSO) | 0.9706 (9,906/10,206) | 0.8985 (9,170/10,206) | 0.6681 (6,819/10,206) | 0.6991 | 0.0001 | 14.55 |
| Bounded CNN 40-cand (`979b1fe`, neural LOSO) | 0.9706 (9,906/10,206) | 0.9215 (9,405/10,206) | 0.6286 (6,415/10,206) | 0.6538 | 0.0001 | 14.55 |
| Standalone PCP-C3 (`065f6f2`, 0 neural weights) | 0.8535 (8,711/10,206) | 0.8422 (8,595/10,206) | 0.7522 (7,677/10,206) | 0.8074 | 0.0090 | 14.09 |
| PhysicsAFAS (`phys:default`, 0 neural weights) | 0.8493 (8,668/10,206) | 0.8026 (8,191/10,206) | 0.4336 (4,425/10,206) | 0.4914 | 0.0003 | 14.58 |

### 2a. Paired Volume-Bootstrap 95% CIs on Test-14 (All 10,206 starts; 14 vols, 10,000 resamples, seed=0)

*Statistical note:* The 14 Test-14 volumes come from 2 acquisition sessions (7 volumes each), so volume-level bootstrap assumes independent volumes rather than independent sessions. Each `"Mean diff"` is the unweighted average of per-volume exact-rate differences (which equals the pooled difference on Test-14 because all 14 Test-14 volumes have 729 starts, but differs from pooled differences on Full-40 where grid sizes vary across 343, 729, and 1,331 starts).

| Cap | Comparison (Test-14, 14 vols) | Mean diff (pts) | 95% CI | Verdict |
|---|---:|---:|---:|---:|
| 50 | RegimeFusion minus `979b1fe` / `ee85bc8` / `b2a1ae4` | +0.00 | +0.00 to +0.00 | no (identical) |
| 50 | RegimeFusion minus `PCP-C3` | **+11.71** | **+1.96 to +26.63** | **yes (better)** |
| 25 | RegimeFusion minus `979b1fe` | -0.02 | -1.89 to +1.60 | no (spans 0) |
| 25 | RegimeFusion minus `ee85bc8` | +2.28 | +0.01 to +5.10 | borderline / seed-dependent |
| 25 | RegimeFusion minus `b2a1ae4` | +0.00 | +0.00 to +0.00 | no (identical) |
| 25 | RegimeFusion minus `PCP-C3` | +7.92 | -1.17 to +22.70 | no (spans 0) |
| 15 | RegimeFusion minus `979b1fe` | +12.37 | -1.63 to +24.47 | no (spans 0) |
| 15 | RegimeFusion minus `ee85bc8` | +8.41 | -5.50 to +20.46 | no (spans 0) |
| 15 | RegimeFusion minus `b2a1ae4` | +9.03 | -4.61 to +20.89 | no (spans 0) |
| 15 | RegimeFusion minus `PCP-C3` | +0.00 | +0.00 to +0.00 | no (identical) |
| 50 | PCP->PhysPolish minus `979b1fe` / `ee85bc8` / `b2a1ae4` | -2.52 | -6.34 to -0.09 | no (baseline better) |
| 50 | PCP->PhysPolish minus `PCP-C3` | **+9.19** | **+0.46 to +23.57** | **yes (better)** |
| 25 | PCP->PhysPolish minus `979b1fe` | +0.40 | -2.30 to +3.24 | no (spans 0) |
| 25 | PCP->PhysPolish minus `ee85bc8` | +2.70 | -0.11 to +5.81 | no (spans 0) |
| 25 | PCP->PhysPolish minus `b2a1ae4` | +0.42 | -1.51 to +2.54 | no (spans 0) |
| 25 | PCP->PhysPolish minus `PCP-C3` | **+8.34** | **+0.18 to +22.48** | **yes (better)** |
| 15 | PCP->PhysPolish minus `979b1fe` | **+16.54** | **+7.61 to +25.79** | **yes (better)** |
| 15 | PCP->PhysPolish minus `ee85bc8` | **+12.58** | **+3.10 to +21.64** | **yes (better)** |
| 15 | PCP->PhysPolish minus `b2a1ae4` | **+13.21** | **+3.95 to +22.11** | **yes (better)** |
| 15 | PCP->PhysPolish minus `PCP-C3` | +4.17 | +0.00 to +12.48 | no (spans 0) |

*(Seed sensitivity check on Test-14 Cap-25 `RegimeFusion` minus `ee85bc8`: across 20 bootstrap seeds `0..19`, the 95% lower bound is `> 0` in 13/20 seeds and ranges from `-0.029` to `+0.029` pts, so it is classified as borderline / seed-dependent rather than a robust win.)*

On **Test-14 Interior (5,670 starts)** at Cap 15:
- `RegimeFusion` beats `979b1fe` by **+15.36 pts** (95% CI `+0.48` to `+27.39`, **yes**).
- `PCP->PhysPolish` beats `979b1fe` by **+20.41 pts** (CI `+13.19` to `+28.41`), `ee85bc8` by **+15.87 pts** (CI `+7.95` to `+23.77`), and `b2a1ae4` by **+16.88 pts** (CI `+9.01` to `+24.73`), and beats `ee85bc8` at Cap 25 Interior by **+2.19 pts** (CI `+0.60` to `+3.99`, **yes**).

### 2b. `vol_25`-Held-Fixed Sensitivity on Test-14 Cap 15

Across all `25,346` Cap-15 starts, `PCP->PhysPolish` produces `+427` miss->hit flips and `0` hit->miss regressions vs plain `PCP-C3` (`+426` on Test-14: `vol_25` `+424` [30->454], `vol_22` `+1` [526->527], `vol_24` `+1` [524->525]; `+1` of `15,140` on Train-26: `vol_35` `+1` [728->729]). Holding `vol_25` fixed at plain `PCP-C3` (`30/729`), pooled Test-14 Cap-15 exact match drops from `79.39%` (`8,103/10,206`) to `75.24%` (`7,679/10,206`, vs plain `PCP-C3` `75.22%`, `7,677/10,206`), and all three Test-14 Cap-15 CIs vs neural baselines span 0 (matching plain `PCP-C3`):

| Test-14 Cap-15 Comparison (14 vols, seed=0) | Full `PCP->PhysPolish` (95% CI) | With `vol_25` fixed to plain `PCP-C3` (95% CI) | Verdict (`vol_25` fixed) |
|---|---:|---:|---:|
| vs `979b1fe` | +16.54 (+7.61 to +25.79) | +12.38 (-1.61 to +24.48) | no (spans 0) |
| vs `ee85bc8` | +12.58 (+3.10 to +21.64) | +8.43 (-5.50 to +20.48) | no (spans 0) |
| vs `b2a1ae4` | +13.21 (+3.95 to +22.11) | +9.05 (-4.60 to +20.91) | no (spans 0) |
| vs plain `PCP-C3` | +4.17 (+0.00 to +12.48) | +0.02 (+0.00 to +0.05) | no (spans 0) |

---

## 3. SECONDARY: Full-40 (25,346 starts) & Interior (13,730 starts)

*Note: Full-40 mixes the 26 Train-26 handoff-tuning volumes (`vol_01..17, vol_32..40`) with the 14 Test-14 volumes (`vol_18..31`, development, not blind — excluded from handoff tuning only; PCP-C3 failures on `vol_18..31` were already on record in `1ac4959` and Stage-2 `PhysicsAFAS` was originally designed viewing all 40 volumes) and is reported strictly secondary to Test-14.*

| Method | Cap 50 (25,346) | Cap 25 (25,346) | Cap 15 (25,346) | Interior 50 / 25 / 15 (13,730) |
|---|---:|---:|---:|---:|
| **Regime Fusion (`<20`->PCP-C3, `>=20`->b2a1ae4)** | **0.9830 (24,915/25,346)** | 0.9300 (23,572/25,346) | 0.8289 (21,010/25,346) | **0.9871** / 0.9369 / 0.8516 |
| **PCP-C3 -> PhysicsAFAS Polish (0 neural weights)** | 0.9614 (24,367/25,346) | **0.9484 (24,039/25,346)** | **0.8458 (21,437/25,346)** | 0.9664 / **0.9564** / **0.8725** |
| System-1 Unified (`b2a1ae4`, neural LOSO) | 0.9830 (24,915/25,346) | 0.9300 (23,572/25,346) | 0.7231 (18,328/25,346) | 0.9871 / 0.9369 / 0.7314 |
| Unified 61-cand (`ee85bc8`, neural LOSO) | 0.9830 (24,915/25,346) | 0.9084 (23,024/25,346) | 0.7229 (18,323/25,346) | 0.9871 / 0.9168 / 0.7326 |
| Bounded CNN 40-cand (`979b1fe`, neural LOSO) | 0.9830 (24,915/25,346) | 0.9238 (23,415/25,346) | 0.7003 (17,749/25,346) | 0.9871 / 0.9314 / 0.7109 |
| Standalone PCP-C3 (`065f6f2`, 0 neural weights) | 0.9205 (23,332/25,346) | 0.9125 (23,128/25,346) | 0.8289 (21,010/25,346) | 0.9255 / 0.9185 / 0.8516 |
| PhysicsAFAS (`phys:default`, 0 neural weights) | 0.8833 (22,389/25,346) | 0.8365 (21,202/25,346) | 0.5114 (12,962/25,346) | 0.8975 / 0.8568 / 0.5461 |

### 3a. Paired Volume-Bootstrap 95% CIs on Full-40 (40 vols, 10,000 resamples, seed=0)

*Note:* Each Full-40 `"diff"` below is the unweighted mean of per-volume exact-rate differences across the 40 volumes (not the difference of pooled start rates across 25,346 starts).

| Cap | Comparison (Full-40, 40 vols) | All-25,346 diff (95% CI) | Interior-13,730 diff (95% CI) | Verdict (All) |
|---|---:|---:|---:|---:|
| 50 | RegimeFusion minus `PCP-C3` | **+4.93 (+1.11 to +11.01)** | **+4.86 (+1.16 to +10.94)** | **yes (better)** |
| 25 | RegimeFusion minus `ee85bc8` | **+1.67 (+0.37 to +3.38)** | **+1.53 (+0.18 to +3.32)** | **yes (better)** |
| 15 | RegimeFusion minus `979b1fe` | **+11.73 (+5.78 to +17.29)** | **+13.16 (+6.82 to +19.22)** | **yes (better)** |
| 15 | RegimeFusion minus `ee85bc8` | **+9.98 (+4.13 to +15.36)** | **+11.10 (+4.91 to +16.92)** | **yes (better)** |
| 15 | RegimeFusion minus `b2a1ae4` | **+9.96 (+4.25 to +15.32)** | **+11.32 (+5.12 to +17.27)** | **yes (better)** |
| 50 | PCP->PhysPolish minus `b2a1ae4` | -1.39 (-3.21 to -0.00) | -1.39 (-3.12 to -0.10) | no (baseline better) |
| 50 | PCP->PhysPolish minus `PCP-C3` | **+3.54 (+0.37 to +9.20)** | **+3.47 (+0.31 to +9.11)** | **yes (better)** |
| 25 | PCP->PhysPolish minus `979b1fe` | **+2.11 (+0.31 to +4.27)** | **+1.96 (+0.08 to +4.22)** | **yes (better)** |
| 25 | PCP->PhysPolish minus `ee85bc8` | **+3.34 (+1.19 to +5.96)** | **+3.02 (+1.09 to +5.43)** | **yes (better)** |
| 25 | PCP->PhysPolish minus `b2a1ae4` | **+1.67 (+0.25 to +3.42)** | **+1.49 (+0.07 to +3.22)** | **yes (better)** |
| 25 | PCP->PhysPolish minus `PCP-C3` | **+3.12 (+0.13 to +8.57)** | **+3.20 (+0.08 to +8.81)** | **yes (better)** |
| 15 | PCP->PhysPolish minus `979b1fe` | **+13.20 (+8.82 to +17.98)** | **+14.93 (+10.39 to +20.13)** | **yes (better)** |
| 15 | PCP->PhysPolish minus `ee85bc8` | **+11.44 (+7.07 to +16.15)** | **+12.87 (+8.49 to +17.79)** | **yes (better)** |
| 15 | PCP->PhysPolish minus `b2a1ae4` | **+11.43 (+7.10 to +16.09)** | **+13.09 (+8.60 to +18.12)** | **yes (better)** |
| 15 | PCP->PhysPolish minus `PCP-C3` | +1.46 (+0.0034 to +4.38) | +1.77 (+0.00 to +5.30) | small positive gain (4 vols better, 36 equal, 0 worse) |

---

## 4. Train-26 Handoff Tuning & Physics Forensics

### 4a. Train-26-Only Handoff Selection (`vol_01..17, vol_32..40`, 15,140 starts)

We benchmarked 20 candidate `PCP-C3 -> PhysicsAFAS` handoff rules across three families (`fixed_k` early cutoff at `K in {4..10}`, phase-triggered `after_jumps`, and `full_then_polish` with reserve `R in {1, 4, 6, 8}`) strictly on Train-26 ONLY (`logs/train26_handoff_tuning.json`, zero Test-14 volumes loaded), using a selection rule fixed before the committed Test-14 evaluation run:

| Candidate (Train-26 ONLY, 15,140 starts) | Cap 50 | Cap 25 | Cap 15 | 3-Cap Avg | `vol_39` (c50) | `vol_16` (c50) |
|---|---:|---:|---:|---:|---:|---:|
| `pcp_c3_standalone` (reference) | 0.9657 | 0.9599 | 0.8806 | 0.9354 | 0.937 | 0.855 |
| `fixed_k6_me6` | 0.9560 | 0.9273 | 0.7982 | 0.8938 | 1.000 | 0.826 |
| `fixed_k8_me3` | 0.9663 | 0.9352 | 0.8379 | 0.9131 | 1.000 | 0.840 |
| `after_jumps_k8_r6_me3` | 0.9635 | 0.9324 | 0.7935 | 0.8965 | 1.000 | 0.805 |
| `full_then_polish_r6_me6` | 0.9720 | 0.9596 | 0.8500 | 0.9272 | 1.000 | 0.892 |
| **`full_then_polish_r1_me6` (SELECTED & FROZEN)** | **0.9721** | **0.9639** | **0.8807** | **0.9389** | **1.000** | **0.892** |

**Physical insight:** Cutting PCP-C3 off early at `K = 6..8` steps hurts Cap 15 (`-4.27` to `-8.24 pts`) and Cap 25 (`-2.47` to `-3.26 pts`) on Train-26 because PCP-C3's blur-matrix model reaches the optimum basin much faster than coordinate line search. Letting PCP-C3 run to natural convergence or 1-step reserve (`full_then_polish_r1_me6`, **zero extra handoff thresholds** beyond the standard 1-step return reserve and default `PhysicsAFASController()`) and then letting `PhysicsAFAS` re-score all already-acquired frames via isotropic worst-axis `lambda_min` + verify/escape improves every cap on Train-26 (`+0.64 / +0.40 / +0.01 pts`) and fixes `vol_39` to `1.000`.

### 4b. Test-14 Failure Forensics (`vol_25`, `vol_22`, `vol_21`, `vol_24`)

| Test-14 Vol | Cap | Standalone PCP-C3 | PCP->PhysPolish (0 wt) | RegimeFusion | System-1 `b2a1ae4` |
|---|---:|---:|---:|---:|---:|
| `vol_25` | 50 | 0/729 (0.0000) | **729/729 (1.0000)** | 729/729 (1.0000) | 729/729 (1.0000) |
| `vol_25` | 25 | 3/729 (0.0041) | **723/729 (0.9918)** | 724/729 (0.9931) | 724/729 (0.9931) |
| `vol_25` | 15 | 30/729 (0.0412) | **454/729 (0.6228)** | 30/729 (0.0412) | 445/729 (0.6104) |
| `vol_22` | 50 | 575/729 (0.7888) | **729/729 (1.0000)** | 727/729 (0.9973) | 727/729 (0.9973) |
| `vol_22` | 25 | 574/729 (0.7874) | **684/729 (0.9383)** | 667/729 (0.9150) | 667/729 (0.9150) |
| `vol_22` | 15 | 526/729 (0.7215) | **527/729 (0.7229)** | 526/729 (0.7215) | 335/729 (0.4595) |
| `vol_21` | 50 | 314/729 (0.4307) | 330/729 (0.4527) | **488/729 (0.6694)** | **488/729 (0.6694)** |
| `vol_24` | 50 | 582/729 (0.7984) | 588/729 (0.8066) | **672/729 (0.9218)** | **672/729 (0.9218)** |

- **Why `vol_25` & `vol_22` were fixed:** PCP-C3 ranks near-tied frames via `dT - 6.0 * (band_a - band_b)` using isotropic mid-band FFT energy, which preferred `(0,0,-1)` on `vol_25` and `(1,0,-1)` on `vol_22`. `PhysicsAFAS`'s fine-scale `lambda_min` structure-tensor eigenvalue directly penalizes residual anisotropy along the worst principal axis, selecting `(0,0,0)` immediately from `prior` with zero wasted moves.
- **Why `RegimeFusion` still leads at Cap 50 (`97.06%` vs `94.54%` on Test-14):** Remaining `PCP->PhysPolish` Cap-50 failures concentrate on genuine physical false-maximum traps on `vol_21` (`(-1,-4,1)`, `(-2,-3,1)`) and `vol_24` (`(4,0,0)`), where `RegimeFusion`'s neural System-1 arm uses learned global CNN/Idea-C jumps + restarts to escape (`0.0001` OOB vs `0.0090` OOB).
- *Note on future work (not cherry-picked into headline):* Substituting `PCP->PhysPolish` for standalone `PCP-C3` inside the `steps_remaining < 20` branch of `RegimeFusion` is a clean next step once evaluated on fresh unseen sessions, but we strictly report only the two controllers fixed before the committed Test-14 evaluation run here (noting again that Test-14 is not blind: excluded from handoff tuning only, and PCP-C3's Test-14 failures were already on record in commit `1ac4959`).

---

## 5. Verification, Parity & Reproduction

- **Live un-memoized `SEMSimulator` verification (logged from live evaluation run, not re-executed in offline replay):** **432 episodes** (`18` volumes: all 14 Test-14 + `vol_01, vol_12, vol_16, vol_39` x `4` starts x `3` caps x `2` controllers), raw `uint8` micrographs, zero descriptor/physics memoization, live CPU ONNX -> **0 / 432 mismatches** (`0/216` `RegimeFusion`, `0/216` `PCP->PhysPolish`).
- **Live CPU latency (1 thread, un-memoized; logged from live evaluation run):** `RegimeFusion` Cap-15 PCP-C3 = **3.368 ms/call**; `PCP->PhysPolish` (0 neural weights) = **9.473 ms/call**.
- **Pure-stdlib tamper-verified offline replay (`< 15 s` CPU cap; about 1.6 s measured):**
  ```bash
  /usr/bin/python3 spikes/3.25-sem-fastgym/pcp_fusion/replay_pcp_fusion.py --replay
  ```
  Verifies exact SHA-256 digests on all **15** files before recomputing every table from the `152,076` episode rows:
  1. Frozen policy & neural weights (`2` files): `vendor_pcp_c3_065f6f2.py`, `../models/jev_system1_loso.json.gz`.
  2. Track logs & episode tables (`6` files): `logs/pervolume_pcp_c3_065f6f2_ref.csv.gz`, `logs/train26_handoff_tuning.json`, `logs/regime_fusion_episodes.csv.gz`, `logs/pcp_polish_episodes.csv.gz`, `logs/pervolume_pcp_fusion.csv.gz`, `logs/pcp_fusion_results.json`.
  3. Parent baseline logs (`7` files): `../logs/volumes_meta.csv`, `../logs/pervolume_all_configs.csv.gz`, `../logs/pervolume_ideac.csv.gz`, `../logs/pervolume_jev_system1.csv.gz`, `../logs/pervolume_strata.csv.gz`, `../logs/pervolume_ideac_strata.csv.gz`, `../logs/pervolume_jev_system1_strata.csv.gz`.

  Exits `0` within the `< 15 s` CPU cap when clean and exits `1` on any 1-byte tamper of any of the 15 SHA-256-verified files.
