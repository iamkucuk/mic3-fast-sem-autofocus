# Valency Literature & Physics Ledger

This ledger tracks every peer-reviewed paper or preprint, retrieved through **Valency MCP** or a literature review, that concretely shaped a physical constraint, metric choice, baseline, novelty framing or design decision in Challenge 3.25 (SEM-FASTGym autofocus and autostigmation, `spikes/3.25-sem-fastgym/`).

*(Valency MCP is evaluated on how genuinely scientific literature informed the project, not query volume.)*

Every record below was checked against its registry entry (Crossref for DOIs, the arXiv API, OpenAlex, PubMed; the Batten thesis from its title page). Where a review note and the registry differ, the registry wins. The working notes, with the physics derivations that are ours and not the papers', are in `spikes/3.25-sem-fastgym/valency_notes.md`.

## Papers that changed what we built or measured

| Date (CET) | Source / query topic | Citation | Concrete decision changed | Where enforced |
|---|---|---|---|---|
| 2026-12-15 | Upstream margin-frame model; closest classical SOTA | **Binding, Mikula & Denk (2013)**, *Low-Dosage Maximum-A-Posteriori Focusing and Stigmation* (MAPFoSt), *Microsc. Microanal.* 19(1):38–55, `doi:10.1017/S1431927612013852` | (1) Its Gaussian MTF beam model (eq. 4, used by upstream `oob_synth.py`) is the basis of our derivation that the blurriest image direction has a single optimum, which is why PhysicsAFAS scores the smaller eigenvalue of the gradient structure tensor (`lambda_min`, the sharpness of the blurriest direction) rather than a scalar sharpness. (2) Run as a baseline on the same 7-fold leave-session-out split with the authors' `mapfost` package; its within-volume estimate tracks focus (median correlation 0.88) but the scale varies about 4× between volumes, so upstream's pooled calibration limits it, and this is disclosed. | `controller.py` (`_structure_tensor_eigs`); `sota_baselines.py`; `valency_notes.md` (derivation is ours); `RESULTS.md` caveats, §10 |
| 2026-12-15 | Learned focus/stigmation from defocus pairs | **Schubert, Saxena & Kornfeld (2024)**, *DeepFocus*, *Nat. Commun.* 15:948, `doi:10.1038/s41467-024-45042-3` | Defined the iterated pure-CNN baseline loop (best 0.32 at cap 50 with our CNNs) and the `p2` defocus-pair input. A purpose-trained 7-fold 5-crop DeepFocus5 baseline was subsequently trained (`deepfocus5_loso/`, 32% of upstream's sample schedule; final weights, worse than predicting zero on fold 2026-04-03, MAE 1.998 vs 1.714; disclosed as under-scheduled). | `sota_baselines.py`; `colab_train_deepfocus5.py`; `deepfocus5_loso/`; `RESULTS.md` §10 |
| 2026-12-15 | Bayesian-optimisation aberration tuning (upstream baseline) | **Pattison et al. (2025)**, *BEACON*, *npj Comput. Mater.* 11:274, `doi:10.1038/s41524-025-01766-4` (arXiv:2410.14873) | Run as the GP-BO baseline with settings chosen leave-session-out (best 0.24 at cap 50). Developed for STEM, so it is reported as a transferred baseline, not as SEM state of the art. | `beacon_baseline.py`; `RESULTS.md` §13 |

## Additional related work (registry-checked 2026-12-16; found after the design, so positioning only)

| Citation | What the registry abstract supports | Decision changed |
|---|---|---|
| **Pratiush, Houston, Liu, Duscher & Kalinin (2026)**, *Towards Self-Optimizing Electron Microscope: Robust Tuning of Aberration Coefficients via Physics-Aware Multi-Objective Bayesian Optimization*, arXiv:2601.18972v1 | Physics-aware multi-objective Bayesian optimisation of aberration-corrector coefficients in STEM, compensating column drift. | Positioning: physics-informed BO for aberration tuning exists. We frame BEACON-style BO as a transferred STEM baseline and do not claim physics-aware search itself as new. No code change. |
| **Ma et al. (2025)**, *Emittance Minimization for Aberration Correction II: Physics-informed Bayesian Optimization of an Electron Microscope*, *Ultramicroscopy* 273:114138, `doi:10.1016/j.ultramic.2025.114138` (PMID 40220486; arXiv:2412.20356v2) | Bayesian optimisation of a STEM aberration corrector using beam emittance as the quality metric. | Positioning: same as above. Supports reporting our SEM result as a step-capped, cross-session development benchmark gain, not as a first physics-informed tuner. No code change. |
| **Orel & Dohi (2026)**, *Displacement-Based Astigmatism Quantification in SEM for Semiconductor Inspection*, ICCAI 2026, pp. 474–479, `doi:10.1145/3821244.3821319` (OpenAlex W7242018544) | A lightweight CNN that measures directional blur (astigmatism or motion) as a pixel displacement, trained on simulated blur. | Positioning: CNN-based SEM astigmatism measurement exists. Our learned parts are coarse jump estimators handed to a physics search, and their scope is one instrument (Hitachi SU7000). No code change. |

## Background and corrections

| Citation | Status |
|---|---|
| **Batten (2000)**, *Autofocusing and Astigmatism Correction in the SEM*, M.Phil. dissertation, University of Cambridge | Upstream's fixed-step sweep baseline; not run here. Restored after a wrong Day-1 withdrawal. |
| **Kamal, Nyaburi & Hailstone (2026)**, *Micron* 208:104097, `doi:10.1016/j.micron.2026.104097` (arXiv:2407.01439) | Defocus-series PSF retrieval in SEM; related to our phase-diversity attempt (`RESULTS.md` §5a, which failed its kill rule and was dropped). Not run. |
| **Lv et al. (2026)**, *Designs* 10(6):143, `doi:10.3390/designs10060143` | Dual-frame CNN defocus regression on SEM, the same input idea as our `p2` CNN. Background, not run. |
| **van Hulst et al. (2025)**, *IEEE Access* 13:137291–137302, `doi:10.1109/ACCESS.2025.3595430`; **van Hulst, Heemels & Antunes (2026)**, arXiv:2603.16549 | Closest precedent for a learned estimator followed by a classical or Bayesian search. Background, not run. |
| **Zhang et al. (2026)**, *AutoRASOR*, arXiv:2609.22411 | The challenge authors' own SEM operator paper. Background, not run; the benchmark rules were read from the simulator code (`RESULTS.md` §1). |
| **Ong, Phang & Thong (1997)**, *Scanning* 19(8):553–563, `doi:10.1002/sca.4950190805` | Upstream baseline; not run here. |
| **Cho et al. (2024)**, *Commun. Eng.* 3:82, `doi:10.1038/s44172-024-00230-3` | Kernel-estimation beam optimisation; background, not run (no upstream code). |
| **Guan et al. (2026)**, arXiv:2610.11414 | Background only. The structure-tensor score and the M² algebra in `valency_notes.md` are ours, not this paper's. |
| **Kudryavtsev, Dembélé & Piat (2017)**, *Ultramicroscopy*, `doi:10.1016/j.ultramic.2017.07.008` | Background only; the "quasi-concave band-limited metric" statement is ours. |
| **Rudnaya et al. (2011)**, *Ultramicroscopy* 111(8):1043–1054, `doi:10.1016/j.ultramic.2011.01.034` | STEM background. |

**Corrections carried from the 2026-12-15 review:** the Day-1 withdrawal of Binding et al. 2013 and Batten 2000 was wrong and both are restored; the "no false maxima" property holds only for the Gaussian-probe model, and the real volumes have false maxima (`RESULTS.md` §12b, §14).

**Side-study parameter provenance note (2026-12-17):** The lens-lag stress parameters in the disclosed side study `larmor_hysteresis_v2/` (30 DAC Z-backlash, 3-axis backlash widths `w=1, 2`, eddy decay `alpha=0.55`, Z drift `0.04` step/frame, scalar noise `sigma_S=0.015`, frame acquisition time `t_acq=0.50 s`, and coil inductance ratio `10:1`) are **author-assumed** stress-test magnitudes; they are not calibrated from measurements or sourced from literature in this ledger.
