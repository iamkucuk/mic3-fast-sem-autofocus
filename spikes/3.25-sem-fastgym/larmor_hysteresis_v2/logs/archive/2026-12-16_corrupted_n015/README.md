# Archived Pre-Fix Logs (`2026-12-16_corrupted_n015`)

Dated copies of `logs/per_volume_eval.csv.gz` and `logs/primary_starts_b14.csv.gz` preserved before Round-3 data hygiene cleanup.

**Why these files were archived and stripped from the primary logs:**
- Both files contained `H0_n015`, `H1z_n015`, and `H1p_n015` rows produced before commit `5cdc4ba`, when `lens_sim_v2.py` keyed `_pair_memo` by Python object `id()` on `NoisyToken` objects, corrupting noisy-regime PCP spectral lookups via garbage-collected address reuse.
- Those corrupted `H*_n015` rows were removed from the primary `logs/per_volume_eval.csv.gz` (`720` rows removed; `5,280 -> 4,560`) and `logs/primary_starts_b14.csv.gz` (`20,412` rows removed; `265,356 -> 244,944`) so downstream scripts cannot silently read corrupted numbers.
- Replacement post-fix noisy scalar-noise (`logs/noisy_regimes_train26.csv.gz`) and pixel-level Poisson shot-noise (`logs/real_poisson_shot_noise.csv.gz`) logs were rerun strictly on Train-26 design volumes only (0 Blind-14 volumes).
