# Capa 6 Pre-Release Forensic Checklist (`20_super_roman_wfi_strong_lenses_v2`)

**Internal Failure Bitmask (Boxes 01-15):** `0 / 32767` (`0` = all 15 internal forensic gates PASS)  
**Box 16 (External Independent Verification):** `EXTERNAL_PENDING` (Reserved for Astra Max R2 Gate)  
**Inventory Determinism:** Self-generated `outputs/capa6_audit_summary.json` is audited separately from the deterministic non-self manifest file list so cold (empty `outputs/`) and in-place populated replays produce 100% identical file counts and SHA-256 hashes.

| Box | Check | Status | Quantitative Receipt |
| --- | --- | --- | --- |
| Box 01 | Gate V0+++ Dec 19 Spherical Priority & Attribution | `PASS` | 0/5 overlap (Dec 19): lenscat(32,838), ECLIPSE(26,662), Lines+2026(579, PC0=0.033"), 25146635(1373/1287/558), 4 VizieR cats |
| Box 02 | Bare Python 3.12 Offline Dependencies & Zero Warning Suppression | `PASS` | AST-audited 5 bundle .py files: 0 prohibited imports, 0 warning filters, 0 named exceptions in fit_single_galaxy_uniform |
| Box 03 | Empirical Field-Star ePSF & Exact Linear FFT Convolution | `PASS` | max_err=4.44e-16, F087_FWHM=0.1595", n_stars=20 |
| Box 04 | 256-Node Gauss-Legendre FlatLambdaCDM Cosmology | `PASS` | low_z_rel_err=0.2255%, exact_scaling_err<1e-12 |
| Box 05 | Adaptive Parity-Aware Root Solver & Astra Fold Counterexamples | `PASS` | 7/7 targets converged (worst=1.34e-15"); Astra fold4=4 roots (min_pair=0.000924", 2+/2-); Astra fold2=2 roots (1+/1-) |
| Box 06 | Real Pixel-Mutation Adversarial Arc-Destruction Test | `PASS` | L6 real v5=1635.8 -> scrambled annulus v5=317.6 (REJECT) |
| Box 07 | Direct Raw 0.11"/px L2 Persistence Mutation Test | `PASS` | Real L2: 27/28 CLEAR; synthetic 85-unit injection on L6_l2_0_F087_wfi15_prev flagged as FLAGGED_PRIOR_SAT |
| Box 08 | Independent PID 1088 Recurrence, Rival Test & L5 Deduplication | `PASS` | L5_F106 deduplicated; 5/5 PID 1088 S/N>=15.2; L4 3 missing pixels masked; PC0 1088 SIE beats G2 |
| Box 09 | 70-Control Validation (Orig 40 + 30 Fresh Field-Separated Cells) | `PASS` | 70 controls: Dev 0/15, HeldOut 0/25 T1 (1/25 T1+T2), FieldSep 0/30 T1 (1/30 T1+T2 across 10 distinct cells), Combined 0/70 T1 (CP95=0.0419), PC0=TIER1, L7=REJECT |
| Box 10 | Strict RFC-8259 JSON Integrity (Deterministic Non-Self List) | `PASS` | Verified 3 fixed non-self JSON files strictly RFC-8259 (0 NaN/Inf, 0 duplicate keys) |
| Box 11 | Zero Raw & Decoded U+2013/U+2014 Dash Policy (Deterministic) | `PASS` | Scanned 15 fixed bundle files: 0 raw and 0 JSON-decoded U+2013/U+2014 dashes |
| Box 12 | 300-DPI PNG Headers, Agg Geometry & Zero Marker Occlusion | `PASS` | 4/4 PNG headers verified at 300 DPI; 0 clipped texts; 0 text overlaps; 0 occluded markers |
| Box 13 | Strict GFM Markdown Table Compliance Across 4 Docs | `PASS` | Validated 8 GFM tables across all 4 markdown documents |
| Box 14 | Sub-Pixel Ray Averaging, S+E Host Sensitivity & Multi-Start Rivals | `PASS` | L4 subpix 7x7 refit=True (d13v7=+0.03); 5/5 S+E host shift < 15% |
| Box 15 | Honest Scale v1.0 Alignment, Sync & 4-Doc FAILED_CHECK Propagation | `PASS` | Overall A.E1.[POP] & 5x B.E1.[OBJ] aligned; zero optical-dropout mislabeling; Lines+2026 & SIMBAD synced |
| Box 16 | External Independent Verification (Astra Max R2 Gate) | `EXTERNAL_PENDING` | Reserved for independent external Astra Max R2 gate audit. |
