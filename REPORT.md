# Five New Strong Gravitational Lens Candidates in Ultra-Deep NASA Roman WFI PID 1084 and PID 1088 Imaging (`bundle_p2_v2`)

**Bundle ID:** `20_super_roman_wfi_strong_lenses_v2`  
**Overall Classification (Scale v1.0):** **`A . E1 . [POP]`**  
**Individual Discovery Grades (`L6, L5, L8, L4, L1`):** **`B . E1 . [OBJ]`** (follow-up-worthy imaging candidates; unlensed rivals survive in `F087` and win on `PID 1088 F106`)  
**Positive Control (`PC0`):** `Roman J173416.98+731800.9` (Credit: `@pmcao, Anna Cao, Alex Cao 2026-12-12`, `0.007"`; `Lines et al. arXiv:2612.29317 / Zenodo 25235257`, `2026-12-18`, probable, `0.033"`)  
**Rejected Finalist (`L7`):** `Roman J173551.78+730639.4` (`REJECTED_FINALIST`, undetermined nearby galaxy)  
**Primary Survey:** `NASA Roman WFI PID 1084 (261p72 + 270p72)` (`75` standard-parity skycells, `~0.437 deg^2`, `2,474` red ETGs screened) + independent `NASA Roman WFI PID 1088 (F106)`  
**SkyDex Hunt:** `/hunt: strong-lenses-roman` (Alessandro Sonnenfeld, ref `arXiv:1507.02657`)

---

## 1. Executive Summary & Honest Epistemic Scope (`E1` vs `E4`)

We present a reproducible, bare-Python-3.12 (`numpy + scipy + matplotlib` only) strong gravitational lens survey across **75 standard-parity (`vparity = -1`, `rotation_matrix = diag(-1, 1)`) ultra-deep NASA Roman WFI `PID 1084` skycells** (`261p72 + 270p72`, `~0.437 deg^2`, `2,474` red ETGs screened), verified against independent **`PID 1088 F106`** imaging, disjoint visit-2 stacks, and `28` native `0.11"/px` Level-2 exposures. We report **five previously uncataloged Roman WFI strong gravitational lens candidates (`0/5` matches within `10"` on 19 December 2026 across all searched positional catalogs)** alongside blind recovery of the published `PID 1084` lens `PC0`:

1. **`L6` (`Roman J173434.90+731511.3`, `B . E1 . [OBJ]`):** Clearest two-feature follow-up candidate (`F158 = 21.54`, detected `F087` core `AB = 24.65`, `n_F158 = 2.67`, `theta_E = 1.200"`). Both west and east blue features recur cleanly across `PID 1084`, `PID 1088 F106` (`40.5 sigma`, `rot90 = -0.2`), and `4/4` raw L2 exposures spanning `4` distinct WFI SCAs (`wfi11, wfi12, wfi14, wfi15`). Equal `0.35"` circles centered on the west/east peaks yield observed flux ratio `0.568` vs `0.63` modeled in `F087` and `0.672` in `PID 1088`, with cross-PSF colors `0.574` / `0.487 mag`. However, equal-start competing unlensed fits (`Spiral2C dBIC = -39.6`, `G2 dBIC = -135.4`, and independent `PID 1088 dchi2_eff(G2-SIE) = -47.56`) outperform the parametric `SIE+Shear` model, and parity reversal of resolved knots remains untested; clumpy inclined rings, tidal debris, or companions remain viable until spectroscopy.
2. **`L5` (`Roman J173036.49+731402.9`, `B . E1 . [OBJ]`):** Plausible curved northern blue arc around a massive red galaxy (`F158 = 20.98`, detected `F087` core `AB = 24.57`, single-Sersic `n = 4.99`, bulge `n = 2.22` in `S+E` fit), recurring in `PID 1088 F106` (`22.1 sigma`, `rot90 = +1.1`) and `4/4` raw L2 exposures (`3` SCAs). Its faint predicted inner saddle (`r = 0.197"`) carries negligible flux in the opposite `B` aperture, while unlensed `G2` is preferred on `F087` (`dBIC = -6.8`) and `PID 1088` (`dchi2_eff = -31.39`).
3. **`L8` (`Roman J173241.96+725645.0`, `B . E1 . [OBJ]`):** Massive elliptical with clean Legacy Surveys DR8 photo-z (`VII/292 z_phot = 1.275 +/- 0.082`, `fclean=1`, `fqual=1`, `n_F158 = 5.43`), razor-thin curved WNW arc (`theta_E = 0.827"`), good mass-light alignment (`dPA = 5.2 deg`), and `PID 1088 F106` recurrence (`15.2 sigma`, `rot90 = +2.6`). Its predicted saddle (`r = 0.218"`) lies inside the `0.35"` inner mask, opposite aperture `B` has `S/N = -0.5` in `PID 1088`, a single unlensed elliptical knot `G1` comes within `dBIC = +4.12`, and `G2` wins on `PID 1088` (`dchi2_eff = -6.65`).
4. **`L4` (`Roman J173145.81+725129.8`, `B . E1 . [OBJ]`):** Massive red galaxy (`F158 = 21.41`, detected `F087` core `AB = 24.66`, `n_F158 = 6.89`) with a detached 2-knot eastern blue arc recurring in `PID 1088 F106` (`18.4 sigma`, `rot90 = -1.2`, `3` non-finite pixels masked) and `4/4` raw L2 exposures (`2` SCAs). Refitting consistently with **`7x7` sub-pixel ray averaging** (verified against `13x13`: `dchi2 = +0.03`) yields `theta_E = 1.231"` with both predicted west saddles (`0.262", 0.359"`) falling inside or right at the `0.35"` core mask edge, `B` `PID 1088 S/N = -0.3`, and `G2` competitive/preferred (`F087 dBIC = -86.1`, `PID 1088 dchi2_eff = -24.15`).
5. **`L1` (`Roman J173217.82+725658.6`, `B . E1 . [OBJ]`):** Striking blue ring (`LS DR8 z_phot = 0.885 +/- 0.101`, `fclean=1`, `fqual=1`, thresholded angular fraction `0.88`, insufficient to claim full `360 deg` closure), recurring at `93.1 sigma` in `PID 1088 F106` and `4/4` raw L2 frames (`3` SCAs), with cross-PSF colors `1.321` / `0.624 mag` in footprints `A/B`. Unlensed `Ring+2C` strongly outperforms `SIE+Shear` in BOTH `F087` (`dBIC = -253.1`) and `PID 1088` (`dchi2_eff = -498.72`); four model roots alone cannot establish an Einstein ring.

**Honest Epistemic Boundary (`E1` vs `E4`):** The structures genuinely recur across independent Roman programs and native L2 exposures, making all five strong follow-up targets (`B . E1 . [OBJ]`) and the combined reusable Roman sample `A . E1 . [POP]`. However, multiple imaging of a single common background source remains unproved: unlensed rivals (`G2`, `Spiral2C`, `Ring2C`) survive in `F087` and win on `PID 1088` for all five (unlike `PC0`, where `SIE` beats `G2` in BOTH `F087` and `PID 1088`!), several predicted saddles fall inside the `0.35"` core mask, scalar `f_corr` and unpropagated host/PSF/parameter uncertainties preclude calibrated Bayesian odds, and upstream parent selection cannot be replayed from cutouts alone. Furthermore, **even secure redshift ordering (`z_s > z_l`) allows projected alignments; `E4` confirmation requires decisive external evidence (e.g., spatially resolved IFU spectroscopy tying matched emission lines and kinematics across opposite images while ruling out unlensed ring/tidal/companion alternatives).**

---

## 2. Master Candidate, Positive Control, and Equal-Multi-Start Rival Table

| ID | Designation | Scale v1.0 Grade | Skycell | RA, Dec (J2000 deg) | F158 / F087_core | (087-158) | n_F158 (fres) | Deflector Redshift | theta_E (mode, sub) | F087 dBIC (Ring / R2C / Sp2C / G2) | 1088 dchi2 (G2-SIE) | PID 1088 S/N | L2 Clear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **L6** | `Roman J173434.90+731511.3` | `B . E1 . [OBJ]` | `261p72x40y68` | 263.645407, +73.253141 | 21.54 / 24.65 | +2.62 | 2.67 (9.5%) | fiducial 1.15 (unconstrained) | 1.200" (2src_k15, 7x) | +5095.8 / +83.9 / -39.6 / -135.4 | -47.56 | 40.5 (r90=-0.2) | 4/4 |
| **L5** | `Roman J173036.49+731402.9` | `B . E1 . [OBJ]` | `261p72x43y68` | 262.652053, +73.234125 | 20.98 / 24.57 | +2.60 | 4.99 (11.5%) | fiducial 1.15 (unconstrained) | 1.164" (1src_k11, 7x) | +974.7 / +70.7 / -3.8 / -6.8 | -31.39 | 22.1 (r90=+1.1) | 4/4 |
| **L8** | `Roman J173241.96+725645.0` | `B . E1 . [OBJ]` | `261p72x41y64` | 263.174818, +72.945846 | 20.77 / 23.38 | +1.95 | 5.43 (8.0%) | 1.275 +/- 0.082 (LS8 fc=1/fq=1) | 0.827" (1src_k11, 7x) | +242.5 / +10.6 / +6.5 / +4.6 | -6.65 | 15.2 (r90=+2.6) | 3/4 |
| **L4** | `Roman J173145.81+725129.8` | `B . E1 . [OBJ]` | `261p72x42y63` | 262.940864, +72.858277 | 21.41 / 24.66 | +2.39 | 6.89 (8.1%) | fiducial 1.15 (unconstrained) | 1.231" (2src_k15, 7x) | +1240.1 / -65.0 / +60.5 / -86.1 | -24.15 | 18.4 (r90=-1.2) | 4/4 |
| **L1** | `Roman J173217.82+725658.6` | `B . E1 . [OBJ]` | `261p72x42y64` | 263.074268, +72.949612 | 20.42 / 22.96 | +1.45 | 3.90 (14.8%) | 0.885 +/- 0.101 (LS8 fc=1/fq=1) | 0.623" (1src_k11, 1x) | +91.2 / -253.1 / -109.0 / -51.6 | -171.30 | 93.1 (r90=+49.1) | 4/4 |
| **PC0** | `Roman J173416.98+731800.9` | `POSITIVE_CONTROL (Credit: @pmcao et al. 2026-12-12; Lines et al. arXiv:2612.29317)` | `261p72x40y69` | 263.570748, +73.300262 | 19.27 / 21.47 | +1.31 | 5.41 (3.7%) | 0.775 +/- 0.065 (LS8 fc=0/fq=0) | 1.260" (1src_k11, 7x) | +153.9 / +101.1 / +85.6 / +18.3 | +3.38 | 7.0 (r90=+0.7) | 4/4 |
| **L7** | `Roman J173551.78+730639.4` | `REJECTED_FINALIST (Undetermined Nearby Galaxy)` | `261p72x38y66` | 263.965739, +73.110948 | 21.04 / 23.83 | +2.17 | 6.71 (7.7%) | 1.154 +/- 0.233 (LS8 fc=0/fq=0) | 1.040" (1src_k11, 1x) | +1172.9 / -8.4 / -36.2 / -64.3 | -9.76 | 10.3 (r90=-0.3) | 4/4 |

![Four New Roman WFI PID 1084 Arc Strong-Lens Candidates (7-Column Plate with Best Rival Residual)](figures/fig1_flagship_gradeA_6col.png)

![Ring Candidate L1, Blind Positive Control PC0, and Rejected Finalist L7](figures/fig2_gradeB_posctrl_rejected.png)

---

## 3. Data, Empirical PSF, Adaptive Parity-Aware Roots, and Modeling Physics

### 3.1 STScI Open S3 Roman WFI Multi-Band & Raw L2 Integrity
All `PID 1084` (`261p72 + 270p72`) and `PID 1088` (`F106`) L3 skycells (`0.055"/px`, `ZP_AB = 26.770`, standard parity `vparity = -1`, `rotation_matrix = diag(-1, 1)`) were streamed from STScI Open S3. In `bundle_p2_v2/`, we removed the duplicated `PID 1088` array previously stored under `L5_F106` (neither `L5`, `L4`, nor `PC0` has usable `PID 1084 F106`; all 5 discoveries have verified independent `PID 1088 F106`), refreshed `DEV_10/HOLD_01 F158` verbatim from STScI S3, and recorded exact per-skycell GWCS `+y` East-of-North rotation angles (`+1.571` to `+2.820 deg`, reflected directly in the rotated compass arrows on Figs. 1-2).

### 3.2 Empirical Field-Star ePSFs (Spatial Variation Untested)
Empirical `25x25` (`1.375" x 1.375"`) ePSFs were constructed from `19-20` isolated, unsaturated stars in skycell `261p72x33y67` and convolved via exact power-of-2 `128x128` PocketFFT (`< 1e-12` vs `scipy.signal.fftconvolve`). Note that **local PSF variation across distinct skycells remains untested** and is not propagated into model uncertainties.

| Band | Isolated Field Stars (261p72x33y67) | Empirical FWHM | FWHM (L3 px) | EE50 Radius |
| --- | --- | --- | --- | --- |
| `F087` | 20 | 0.1595" | 2.90 px | 0.1100" |
| `F106` | 19 | 0.1482" | 2.69 px | 0.1100" |
| `F106_P1088` | 20 | 0.1587" | 2.89 px | 0.1100" |
| `F129` | 20 | 0.1632" | 2.97 px | 0.1230" |
| `F158` | 20 | 0.1866" | 3.39 px | 0.1230" |
| `F184` | 19 | 0.1823" | 3.31 px | 0.1556" |

### 3.3 Adaptive Parity-Aware Root Solver, Sub-Pixel Ray Averaging, and Equal Multi-Start Rivals
1. **Adaptive 1D-Ray + 2D Newton-Hybr Parity-Aware Root Solver:** Exploiting the exact radial scale invariance of `alpha_SIE(r u) = alpha_SIE(u)`, `solve_sie_shear_roots` brackets `det[(I - Gamma) u, beta + alpha_SIE(u)] = 0` on `n_ang = 32,768` rays, adaptively subdivides every near-zero minimum by `256x` (`2^23` effective angular resolution near fold caustics), polishes every positive-radius root in 2D to `< 1e-13"`, and deduplicates strictly within **same-parity** pairs (`< 1e-4"`), **never** merging opposite-parity caustic pairs. Both Astra R1 caustic fold counterexamples (`0.000924"` opposite-parity quad pair -> `4` roots; `+2e-7"` perturbation -> `2` roots) are enforced as mandatory unit tests (`T03`).
2. **Consistent `7x7` (and `13x13`-checked) Sub-Pixel Ray Averaging:** Whenever a pixel-center SIE fit reaches compact source minor width `sigma_minor < 0.030"` (specifically triggered on `L4`!), the engine automatically refits the SIE model directly using `7x7` sub-pixel ray averaging inside the objective and verifies `13x13` consistency (`delta_chi2 = +0.03` on `L4`).
3. **Fair Equal Multi-Start Competing Rivals (`F087` + Independent `PID 1088 F106`):** Every target is evaluated with equal multi-start optimization across `SIE` (`6` starts `1src` + `3` starts `2src`), `Smooth Ring` (`2` starts), `Ring+2C` (`5` starts), `Spiral+2C` (`5` starts covering **both `+kp` and `-kp` pitch signs** and near-circular arms), `G1` (`3` starts, 1 elliptical Gaussian), and `G2` (`5` starts, 2 independent elliptical Gaussians). All `F087`-fitted unconvolved templates are then convolved with `epsf_F106_P1088` and evaluated on the exact finite pixels of independent `PID 1088 F106` within the `F087` mask using one nonnegative amplitude multiplier per template (`sigma^2 = mad_1088^2 + 0.002 max(host_1088, 0)`).

---

## 4. Physical Parameters, Host-Subtraction Sensitivity, and Raw L2 Detector Audit

Conditional circular-equivalent FlatLambdaCDM masses and velocity dispersions (`H_0 = 70 km/s/Mpc`, `Omega_m = 0.30`, 256-node Gauss-Legendre) use `LS DR8 VII/292` `z_phot` for `L8` (`1.275 +/- 0.082`, `fclean=1, fqual=1`), `L1` (`0.885 +/- 0.101`, `fclean=1, fqual=1`), and `PC0` (`0.775 +/- 0.065`, noting **both DR8 flags fail on `PC0`**), and an **illustrative unconstrained fiducial `z_l = 1.15`** for `L6`, `L5`, and `L4` (which all have **detected `F087` deflector cores at `r <= 0.35"` AB `24.65 / 24.57 / 24.66`**, NOT optical dropouts). Co-centered `Sersic + Exponential` bulge+disk host refits in `F158` shift primary feature `A` flux by only `+0.7%` to `-9.8%` (while `L5`'s bulge index drops to `n = 2.22`):

| ID | theta_E | q_mass | gamma_ext | dPA(M-L) | Bounds Hit | R_E | sigma_SIE (z_s=2 / 3) | S+E bulge n (dFlux A) | Cross-PSF Col A/B | Roots src1 (max res) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **L6** | 1.200" | 0.50 | 0.06 | 62.4 deg | q_mass=0.50 | 9.89 kpc | 376 / 313 km/s | 3.38 (+0.7%) | 0.602/0.310 | 2 (1.3e-15") |
| **L5** | 1.164" | 0.50 | 0.12 | 39.0 deg | q_mass=0.50, beta_bound=0.80 | 9.59 kpc | 370 / 308 km/s | 2.22 (-0.5%) | 0.479/-2.162 | 2 (1.7e-16") |
| **L8** | 0.827" | 0.50 | 0.18 | 5.2 deg | q_mass=0.50, shear_bound=0.18 | 6.91 kpc | 344 / 274 km/s | 5.40 (-2.9%) | 0.302/-1.731 | 2 (6.2e-17") |
| **L4** | 1.231" | 0.50 | 0.14 | 77.2 deg | q_mass=0.50, beta_bound=0.80 | 10.14 kpc | 381 / 317 km/s | 6.35 (+0.4%) | 0.302/-1.185 | 2 (3.3e-16") |
| **L1** | 0.623" | 0.50 | 0.19 | 14.2 deg | q_mass=0.50, shear_bound=0.18 | 4.83 kpc | 227 / 203 km/s | 6.20 (-9.8%) | 1.321/0.624 | 4 (1.8e-16") |
| **PC0** | 1.260" | 0.90 | 0.03 | 36.1 deg | none | 9.35 kpc | 303 / 276 km/s | 2.63 (-3.2%) | 0.445/0.632 | 2 (8.3e-17") |

### 4.1 Raw `0.11"/px` Level-2 Multi-Detector & Persistence Chronology Audit
All `28` native `0.11"/px` L2 cutouts (representing `27` products from `21` telescope exposures) show positive `A`-aperture excess without saturation or jump bits (`27/28` preceding-SCA persistence `CLEAR`). Full chronology limitations for `L8` (`WFI16`) and `PC0` (`WFI15`) are detailed in `RED_TEAM_AUDIT.md` §1.4.

| ID | Raw L2 Exposures | Preceding-SCA Persistence Clear | Distinct WFI SCAs | Max L2-GWCS Offset | Min L2 System S/N | Max L2 Arc Peak S/N |
| --- | --- | --- | --- | --- | --- | --- |
| **L6** | 4 | 4 / 4 | wfi11, wfi12, wfi14, wfi15 | 0.0253" | 9.5 | 10.9 |
| **L5** | 4 | 4 / 4 | wfi12, wfi17, wfi18 | 0.0208" | 23.8 | 31.1 |
| **L8** | 4 | 3 / 4 | wfi03, wfi16, wfi17 | 0.0348" | 30.7 | 26.2 |
| **L4** | 4 | 4 / 4 | wfi03, wfi16 | 0.0275" | 14.4 | 6.2 |
| **L1** | 4 | 4 / 4 | wfi03, wfi16, wfi17 | 0.0231" | 80.6 | 31.9 |
| **PC0** | 4 | 4 / 4 | wfi12, wfi14, wfi15 | 0.0225" | 226.5 | 17.6 |
| **L7** | 4 | 4 / 4 | wfi02, wfi10 | 0.0202" | 15.8 | 10.2 |

![Multi-Band Cross-PSF Photometry, PID 1088 Cross-Program Recurrence, and Exact Raw L2 Audit](figures/fig3_multiband_color_and_l2_audit.png)

---

## 5. Seventy-Galaxy Negative-Control Validation (Including 30 Fresh Field-Separated Cells) & Dec 19 Priority Audit

To address the spatial clustering of the original `25` passive controls (which shared `PC0`'s skycell `261p72x40y69`) and the `15` spirals (drawn from the 45-cell sweep top-80), `bundle_p2_v2/` adds a **fresh `30`-galaxy field-separated passive ETG control sample (`FSEP_01-30`) drawn 3-per-skycell (`>= 25"` apart) across `10` spatially distributed distinct non-candidate `PID 1084` skycells** under a frozen deterministic selection rule (`19.5 <= F158 <= 21.6`, `1.30 <= F087-F158 <= 3.20`, `0.14 <= c38 <= 0.45`):

| Control Split | N Galaxies | Distinct Skycells | Reached Stage 2 | Tier-1 FP (CP95) | Tier-1+2 FP (CP95) | Provenance Note |
| --- | --- | --- | --- | --- | --- | --- |
| Original Dev (`DEV_01-15`) | 15 | 5 | 6 | 0/15 (<= 18.10%) | 0/15 (<= 18.10%) | 10 passive in PC0 cell + 5 spirals from 45-cell top-80 |
| Original Held-Out (`HOLD_01-25`) | 25 | 11 | 9 | 0/25 (<= 11.29%) | 1/25 (<= 17.61%) | 15 passive in PC0 cell + 10 top-80 spirals (FP: HOLD_16) |
| Fresh Field-Separated (`FSEP_01-30`) | 30 | 10 | 3 | 0/30 (<= 9.50%) | 1/30 (<= 14.86%) | 3 deterministic red ETGs (>= 25" apart) per skycell across 10 distinct non-candidate cells (FP: FSEP_09) |
| **Combined All Controls** | **70** | **25** | **18** | **0/70 (<= 4.19%)** | **2/70 (<= 8.72%)** | Assumes representative independent negatives |

### 5.1 Priority on 19 December 2026 (`0 / 5` Prior Lens Matches Within `10"`)
Exact great-circle spherical cross-matching on `19 December 2026` (`SkyDex main e6deb22b3b0d`, `13` hunt entries, `15` open PRs; `Lines et al. arXiv:2612.29317 / Zenodo 25235257`, `579` Roman commissioning candidates; `Zenodo 25146635`, `1,373` coordinate rows / `1,287` unique / `558` north of `+65 deg`; `pmcao graded_1084.csv`, `380` coord-bearing of `420` rows & `7` survivors; `lenscat`, `32,838`; `Euclid ECLIPSE`, `26,662`; `DESI-SL`, `2,176`; `GLUE`, `1,346`; `COWLS`, `440`; `HST/JWST lensfoundry`; `4` applicable empty CfA VizieR strong-lens catalogs `J/ApJ/909/27, J/ApJS/243/17, J/A+A/644/A163, J/ApJ/894/78` + SLACS canary `SDSS J0959+0410`; `Karp 2026` `4,110` & `Hsu 2026` `2,306` MRTs; Gaia DR3 `5"`; NED `15"`; AllWISE) yields **`0 / 5` prior lens matches within `10"`** (while catching `PC0` at `0.007"` in SkyDex and `0.033"` in `Lines et al.`). Priority remains provisional; `SIMBAD` remains `UNVERIFIED_SERVICE_UNAVAILABLE` after global CDS/CfA errors on `2026-12-19`.

| ID | Nearest lenscat (32,838) | Nearest Euclid ECLIPSE (26,662) | Nearest SkyDex (13 Roman) | Nearest Lines+ 2026 (Zenodo 25235257, 579) | 4 Applicable VizieR Lens Cats (30") | Gaia DR3 (5") | AllWISE | NED (15") |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **L6** | 4167.1" | 5131.6" | 186.47" | 186.448" | 0 / 4 | 0 | Undetected | WISEA J173432.77+731513.0(IrS,z=); WISEA J173435.40+731523.9(IrS,z=) |
| **L5** | 4106.9" | 6164.9" | 983.29" | 421.322" | 0 / 4 | 0 | W1=16.940, W2=16.071 | WISEA J173036.57+731402.5(IrS,z=) |
| **L8** | 5175.1" | 5792.4" | 1342.62" | 203.906" | 0 / 4 | 0 | W1=17.193, W2=16.564 | WISEA J173241.96+725644.8(IrS,z=); WISEA J173243.14+725653.6(IrS,z=) |
| **L4** | 5469.5" | 6017.1" | 1725.80" | 142.587" | 0 / 4 | 0 | W1=17.093, W2=16.293 | WISEA J173145.51+725130.0(IrS,z=) |
| **L1** | 5151.5" | 5891.9" | 1366.79" | 291.995" | 0 / 4 | 0 | W1=16.891, W2=16.465 | WISEA J173217.77+725658.5(IrS,z=) |
| **PC0** | 3984.0" | 5201.7" | 0.01" | 0.033" | 0 / 4 | 0 | W1=15.322, W2=14.851 | WISEA J173416.72+731801.4(UvS,z=) |
| **L7** | 4747.6" | 4856.0" | 796.95" | 283.829" | 0 / 4 | 0 | W1=16.932, W2=16.077 | WISEA J173551.85+730640.7(IrS,z=) |

![Fair Multi-Start Rival Comparison (F087 vs PID 1088) and 70-Control Screening Validation](figures/fig4_bic_and_controls_validation.png)

---

## 6. Offline Reproducibility (Cold Bare, Cold `--run-tests`, and In-Place Populated Parity)

This bundle executes 100% offline on **bare Python 3.12 (`numpy` + `scipy` + `matplotlib` only)** and reaches `100%` SHA-256 byte-exact parity across cold bare, cold `--run-tests`, and in-place populated `--run-tests` replays:

```bash
python -B -W error::RuntimeWarning reproduce_all.py
python -B -W error::RuntimeWarning reproduce_all.py --run-tests
python -B -W error::RuntimeWarning reproduce_all.py --check-manifest
```
