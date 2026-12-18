# Valency MCP Physics Notes — Challenge 3.25 (SEM Autofocus–Autostigmation)

> **Corrections, 2026-12-15 (rigor audit finding H5).** These notes mixed what the papers
> say with our own derivations. What the verified abstracts support, and what is ours:
>
> | Paper | What the abstract supports | What below is ours, not the paper's |
> |---|---|---|
> | Guan et al. 2026, arXiv:2610.11414 | Beam shape approximated from the image autocorrelation; Bayesian optimisation of working distance and stigmation, judged by autocorrelation FWHM | The structure-tensor score, the M² algebra, and the "no false maxima" claim. Our controller uses neither autocorrelation FWHM nor Bayesian optimisation. Background only, not our method's source. |
> | Schubert et al. 2024 (DeepFocus), Nat. Commun. 15:948 | A data-driven (neural network) focus and astigmatism corrector from image pairs | The M² cross-term sign argument. Our coarse-jump CNN is "DeepFocus-style" only in using defocus-offset frame pairs. |
> | Kudryavtsev et al. 2017, Ultramicroscopy | Stochastic-optimisation autofocus that tracks a moving object | The statement that band-limited metrics give quasi-concave surfaces is ours, not the paper's. |
>
> - ~~"Binding et al. 2013" has no verified title or DOI and is withdrawn~~ **Restored 2026-12-15 (Wave 3, audit BLOCKER-1):** the withdrawal was wrong. Verified on Crossref: Binding, J., Mikula, S. & Denk, W. *Low-Dosage Maximum-A-Posteriori Focusing and Stigmation*, Microsc. Microanal. 19(1):38–55 (2013), doi:10.1017/S1431927612013852. Upstream `sem_fastgym/oob_synth.py:3-4` cites it as the source of the Gaussian MTF used for margin frames, and upstream `baselines/methods.py:387-388` runs it as the MAPFoSt baseline. We now run that baseline too (`sota_baselines.py`, RESULTS.md §10).
> - The controller has no FFT sharpness term, no 3D Newton step and no multi-metric consensus stop (mentioned below). It uses one structure-tensor score with 1D parabolic steps.
> - "No false maxima" holds only for the Gaussian-probe model; real volumes have false maxima (RESULTS.md, failure audit).

## Closest-SOTA ledger, verified 2026-12-15 (Wave 3, audit BLOCKER-1)

Each entry was checked against its registry record on 2026-12-15 (Crossref for DOIs, the arXiv API, OpenAlex; the Batten thesis from its title page). Where the audit report's details differ from the registry, the registry wins and the difference is noted.

| Work | Verified record | Relation to this spike | Note vs the audit report |
|---|---|---|---|
| Binding, Mikula & Denk 2013, *Low-Dosage Maximum-A-Posteriori Focusing and Stigmation* (MAPFoSt) | Microsc. Microanal. 19(1):38–55, doi:10.1017/S1431927612013852 | Run as a baseline on the same leave-session-out split (RESULTS.md §10); source of upstream's margin-frame model | Restored (was wrongly withdrawn) |
| Batten 2000, *Autofocusing and Astigmatism Correction in the Scanning Electron Microscope* | C. F. Batten, M.Phil. dissertation, Dept. of Engineering, University of Cambridge, August 2000 (title page checked) | Upstream's fixed-step sweep baseline (`baselines/methods.py:113, 318-319`); not run here | Restored (was wrongly withdrawn) |
| Schubert, Saxena & Kornfeld 2024, *DeepFocus* | Nat. Commun. 15:948, doi:10.1038/s41467-024-45042-3 | The iterated pure-CNN baseline (RESULTS.md §10) follows its closed loop, using our CNNs | none |
| Cho et al. 2024, *Automatic beam optimization method for scanning electron microscopy based on electron beam Kernel estimation* | Communications Engineering 3:82 (2024), doi:10.1038/s44172-024-00230-3; 15 authors, Crossref list begins Cho, Cho, Park, Wang, Jeong, Lee | SEM focus + stigmation from an estimated beam kernel; not run here (no code in upstream) | Audit listed authors "Cho, Kim, Lee, Shon"; the Crossref record does not match that list |
| van Hulst et al. 2025, *Calibration of Electron Microscopes Through Deep Learning and Bayesian Optimization* | IEEE Access 13:137291–137302 (2025), doi:10.1109/ACCESS.2025.3595430; authors van Hulst, van Zuijlen, Javaheri, Diephuis, Antunes, Heemels | Closest precedent for a learned estimator + classical/Bayesian search loop; not run here | Author list per Crossref |
| van Hulst, Heemels & Antunes 2026, *Bridging the Simulation-to-Reality Gap in Electron Microscope Calibration via VAE-EM Estimation* | arXiv:2603.16549 (v2) | Sequel to the above; not run here | none |
| Zhang et al. 2026, *AutoRASOR: Autonomous Rapid Scanning Electron Microscope Operator* | arXiv:2609.22411 (v1); first author Kevin Zhang | The challenge authors' own SEM operator paper; not run here | none |
| Pattison et al., *BEACON: Automated Aberration Correction for Scanning Transmission Electron Microscopy using Bayesian Optimization* | arXiv:2410.14873 (2024); published npj Comput. Mater. 11:274 (2025), doi:10.1038/s41524-025-01766-4 | Upstream baseline (`baselines/methods.py:158`); developed for STEM, not SEM; run here in Wave 4 (`beacon_baseline.py`, RESULTS §13) | Audit gave arXiv only |
| Lv et al. 2026, *Research on the Prediction of Out-of-Focus of SEM Images Based on Dual-Frame Input Deep Regression Model* | Designs 10(6):143 (2026), doi:10.3390/designs10060143 (OpenAlex W7242147801); authors Lv, Che, Chen, Li, Zhang, Tian | Dual-frame CNN defocus regression on SEM, the same input idea as our `p2` CNN; not run here | Audit listed authors "Lv, Che, Zhang, Wen" and no venue |
| Kamal, Nyaburi & Hailstone, *Optical point-spread function via defocus phase retrieval in scanning electron microscopy* | Micron 208:104097 (issue dated January 2027), doi:10.1016/j.micron.2026.104097; arXiv:2407.01439 | Defocus-series PSF retrieval; related to our phase-diversity attempt (RESULTS.md §5a) | none |
| Ong, Phang & Thong 1997, *A robust focusing and astigmatism correction method for the scanning electron microscope* | Scanning 19(8):553–563, doi:10.1002/sca.4950190805 | Upstream baseline (`baselines/methods.py:243`); not run here | Audit gave issue 7; Crossref says issue 8 |
| Rudnaya et al. 2011, *Defocus and twofold astigmatism correction in HAADF-STEM* | Ultramicroscopy 111(8):1043–1054, doi:10.1016/j.ultramic.2011.01.034 | STEM, not SEM; background | none |

## Core Physics Literature Citations

1. **Guan, Werbrouck, Maschmann, Young (2026)**, arXiv:`2610.11414` — *Autocorrelation-based beam shape optimization in scanning electron microscopy*.
   - **Core physical insight:** Under a 2D Gaussian electron probe with covariance $\Sigma(z, s_x, s_y) = M^2$, where $M = \begin{pmatrix} a+b & c \\ c & a-b \end{pmatrix}$ ($a = s_z z$ defocus; $(b, c)$ rotated stigmation vector), the observed micrograph $I = I_0 * g_{\Sigma} + n$ has a 2D autocorrelation peak $R_{II}(\Delta x, \Delta y) = \mathcal{F}^{-1}\{| \mathcal{F}\{I\} |^2\}$ whose central peak width and ellipticity directly reflect the probe PSF covariance $\Sigma$ convolved with the specimen's intrinsic autocorrelation.
   - **Key consequence for training-free control:** The central peak width (trace/area of the 2D autocorrelation peak) decreases monotonically as defocus and astigmatism vanish, while the peak ellipticity (major/minor axis ratio and orientation angle) directly reveals residual astigmatism anisotropy without requiring per-specimen training or specimen memorization.
   - **Caveat on anisotropic specimens:** Fibrous/directional specimens (e.g., carbon nanotubes, fibrous carbon straw, directional surface scratches) have intrinsic structural anisotropy in $R_{I_0 I_0}$, which biases single-frame autocorrelation ellipticity. Therefore, combining **weakest-direction gradient energy** (`steer_lmin`, the smaller eigenvalue $\lambda_{\min}$ of the 2D structure tensor $\mathbb{E}[\nabla I \nabla I^\top]$) and **directional / mid-frequency FFT sharpness** with **closed-loop multi-point differential updates** cancels static specimen anisotropy!

2. **Schubert, Saxena, Kornfeld (2024)**, *Nature Communications*, DOI `10.1038/s41467-024-45042-3` — *DeepFocus: fast focus and astigmatism correction for electron microscopy*.
   - **Core insight:** A single defocused frame has a fundamental sign ambiguity ($+z$ vs. $-z$ produce nearly identical isotropic blur when astigmatism is zero; only the cross-term $2ab, 2ac$ in $M^2 = \begin{pmatrix} (a+b)^2+c^2 & 2ac \\ 2ac & (a-b)^2+c^2 \end{pmatrix}$ breaks symmetry when both defocus and astigmatism are nonzero, rotating the blur ellipse by $90^\circ$ across focus!).
   - **Consequence:** A pair of frames offset along defocus ($\Delta z$), or sequential closed-loop probing, immediately resolves both defocus sign and astigmatism axis rotation across the focal plane.

3. **Kudryavtsev, Dembélé, Piat (2017)**, *Ultramicroscopy*, DOI `10.1016/j.ultramic.2017.07.008` — *Autofocus on moving object in scanning electron microscope*.
   - **Core insight:** Practical SEM autofocus must remain robust to detector shot noise, scan-line jitter, contrast drift, and non-ideal unimodality far from focus. Band-limited spectral/gradient sharpness metrics (suppressing DC illumination drift and high-frequency white shot noise) yield smooth, quasi-concave response surfaces near the focal optimum.

## Implications for Training-Free Controller Design on SEM-FASTGym

From the Gaussian MTF beam model (Binding, Mikula & Denk 2013, doi:10.1017/S1431927612013852, eq. 4; implemented in upstream `sem_fastgym/oob_synth.py`):
$$|\mathrm{MTF}(\mathbf{f})|^2 = \exp\bigl(-4\pi^2 \mathbf{f}^\top M^2 \mathbf{f}\bigr), \qquad M(z, x, y) = \begin{pmatrix} a + b & c \\ c & a - b \end{pmatrix}$$
where $a = s_z (z - z^*)$ and $(b, c) = s_a R(\phi) \operatorname{diag}(1, h) (x - x^*, y - y^*)$.

Notice the exact quadratic coupling in the MTF exponent:
$$M^2 = \begin{pmatrix} (a+b)^2 + c^2 & 2ac \\ 2ac & (a-b)^2 + c^2 \end{pmatrix} = (a^2 + b^2 + c^2) I_2 + 2a \begin{pmatrix} b & c \\ c & -b \end{pmatrix}$$
1. **Isotropic blur variance** is $\operatorname{tr}(M^2)/2 = a^2 + b^2 + c^2 = s_z^2 \Delta z^2 + s_a^2 (\Delta x^2 + \Delta y^2)$ — a **strictly convex, separable 3D quadratic** in $(\Delta z, \Delta x, \Delta y)$ centered at the exact optimum $(0, 0, 0)$!
2. **Anisotropic blur (ellipticity)** is $2a \begin{pmatrix} b & c \\ c & -b \end{pmatrix}$:
   - At true focus ($a = 0$), the two eigenvalues of $M^2$ are BOTH $b^2 + c^2$ (circular blur of radius $\sqrt{b^2+c^2}$), whereas away from focus ($a \neq 0$), one principal axis is sharper ($|a| - \sqrt{b^2+c^2}$) and the orthogonal axis is blurrier ($|a| + \sqrt{b^2+c^2}$), creating two **astigmatic line foci** at $a = \pm \sqrt{b^2 + c^2}$!
   - **Why standard scalar metrics (variance, Tenengrad, Laplacian) fail under astigmatism:** At a line focus ($a = \pm \sqrt{b^2+c^2}$), one eigenvalue of $M^2$ hits **zero** while the other is $4(b^2+c^2)$. Standard isotropic metrics reward the sharp axis and create **false local maxima (saddle ridges)** at the line foci!
   - **Why worst-direction sharpness (`steer_lmin` + directional 2D FFT / 2D autocorrelation major-axis width) kills the line-focus trap:** The *larger* eigenvalue of $M^2$ is $(|a| + \sqrt{b^2+c^2})^2$, which corresponds to the *blurriest* direction in the image (smallest eigenvalue $\lambda_{\min}$ of the gradient structure tensor, or major-axis FWHM of the 2D autocorrelation peak, or minimum directional mid-band FFT energy). Notice that $(|a| + \sqrt{b^2+c^2})^2$ has a **unique global minimum at $a = b = c = 0$** with **NO false line-focus local minima**!
3. **Log-sharpness is locally quadratic in $(z, x, y)$:** Because $|\mathrm{MTF}(f)|^2 \propto \exp(-c_1 (\Delta z^2 + \gamma(\Delta x^2 + \Delta y^2)))$, $\log(\text{sharpness})$ is approximately a concave 3D paraboloid near the optimum, enabling fast **coordinate-wise + 3D trust-region quadratic Newton/parabolic steps** with exact multi-metric consensus stopping and zero training on any specimen.
