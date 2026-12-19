# Red-Team Scientific & Instrumental Audit (`20_super_roman_wfi_strong_lenses_v2`)

**Honest Calibrated Grades (Scale v1.0):** **`Overall: A . E1 . [POP]`** | **`L6, L5, L8, L4, L1: B . E1 . [OBJ]`**

## 1. Candid Limitations & Surviving Alternative Hypotheses

### 1.1 Why All Five Discoveries Are Honestly Graded `B . E1 . [OBJ]` (Fair Multi-Start Rivals & `PID 1088` Test)
Under equal multi-start optimization (`5` starts for `Ring+2C`, `5` starts covering BOTH spiral pitch signs for `Spiral+2C`, `5` starts for `G2`, `3` starts for `G1`) and fixed-geometry template projection onto independent `PID 1088 F106`:
- **`L6` (`Roman J173434.90+731511.3`):** Our strongest two-feature candidate, yet fair 5-start `Spiral2C` (`dBIC = -39.6`) and unlensed two-knot `G2` (`dBIC = -135.4`) both beat the 2-source `SIE+Shear` model in `F087`, and `G2` beats `SIE` on `PID 1088 F106` (`dchi2_eff = -47.56`). Exact root offsets from footprints `A/B` are `0.2144" / 0.4043"` (`src1`) and `0.0575" / 0.0884"` (`src2`), so a joint `< 0.05"` match claim is withdrawn. Equal `0.35"` circles give flux ratio `0.568` vs `0.63` modeled (`0.672` in `1088`) and cross-PSF colors `0.574` / `0.487 mag`. Parity reversal of resolved knots remains untested; an inclined clumpy ring, tidal debris, or interacting companions remain viable.
- **`L5` (`Roman J173036.49+731402.9`):** Predicted inner saddle (`r = 0.197"`) puts negligible flux in the opposite `B` aperture; `G2` beats `SIE` on both `F087` (`dBIC = -6.8`) and `PID 1088` (`dchi2_eff = -31.39`). Under `S+E` decomposition, the bulge index drops to `n = 2.22`.
- **`L8` (`Roman J173241.96+725645.0`):** Predicted saddle (`r = 0.218"`) lies inside the `0.35"` inner mask; `B` has `PID 1088 S/N = -0.5`; single free knot `G1` is within `dBIC = +4.12`, and `G2` wins on `PID 1088` (`dchi2_eff = -6.65`).
- **`L4` (`Roman J173145.81+725129.8`):** Consistent `7x7` sub-pixel ray-averaged refit (`13x13` verified: `dchi2 = +0.03`) places both predicted west saddles (`0.262", 0.359"`) inside or right at the `0.35"` core mask edge (withdrawing the inconsistent `0.65"` text in v1). `B` has `PID 1088 S/N = -0.3`, `3` non-finite pixels lie in `L4`'s `1088` mask, and `G2` wins on `PID 1088` (`dchi2_eff = -24.15`).
- **`L1` (`Roman J173217.82+725658.6`):** Thresholded angular fraction is `0.88` (not full `360 deg`). `Ring+2C` strongly outperforms `SIE` in both `F087` (`dBIC = -253.1`) and `PID 1088` (`dchi2_eff = -498.72`).
- **By contrast, `PC0` (`POSITIVE_CONTROL`)** is the sole system where `SIE+Shear` beats `G2`, `Spiral2C`, and `Ring2C` in **BOTH** `F087` (`dBIC_G2 = +18.3`) and `PID 1088 F106` (`dchi2_eff_G2 = +3.38`).

### 1.2 Statistical Modeling & Redshift Caveats
- Scalar `f_corr` variance scaling, shared selection/fitting masks, untested skycell-to-skycell PSF variation (all ePSFs built from `261p72x33y67`), and unpropagated host/parameter uncertainties preclude interpreting `dBIC` as calibrated Bayesian odds.
- Bound hits among modeled systems (`L6, L5, L8, L4, L1, PC0`): `5` touch lower mass axis ratio `q_mass = 0.50` (`L6, L5, L8, L4, L1`), `2` touch shear bound `0.18` (`L8, L1`), and `2` touch source offset bound `0.80"` (`L5, L4`).
- `L6`, `L5`, and `L4` have detected `F087` deflector cores (`AB = 24.65 / 24.57 / 24.66`) and are **not** optical dropouts; `z_l = 1.15` is purely an illustrative fiducial redshift. `DR8 VII/292` `z_phot` on `PC0` (`0.775 +/- 0.065`) fails both `fclean` and `fqual` quality flags.

### 1.3 Control Provenance & Replay-Scope Disclosures
- Original 25 passive ETG controls (10 Dev + 15 Held-Out) share PC0 skycell 261p72x40y69; original 15 field spirals (5 Dev + 10 Held-Out) derive from the 45-cell sweep top-80.
- 30 newly staged passive ETGs drawn 3-per-skycell (>= 25 arcsec mutual separation) across 10 spatially distributed distinct standard-parity PID 1084 skycells (zero overlap with PC0 or any candidate/rejected cell), selected deterministically by highest F158 peak meeting 19.5 <= F158 <= 21.6, 1.30 <= F087-F158 <= 3.20, 0.14 <= c38 <= 0.45.
- **Ring-clause `TIER2_FOLLOWUP` false positives (`2/70` combined):** Zero of `70` controls pass `TIER1_FOLLOWUP` (`CP95 <= 4.19%`), while **`2/70` pass the permissive `TIER2_FOLLOWUP` ring clause** (`CP95 <= 8.72%`): `HOLD_16` (`heldout`, `270p72x68y66`, `ring=0.72`, `dBIC_Ring=+88.6`) and **`FSEP_09` (`field_separated`, `261p72x34y65`, `ring=0.93`, `n_F158=4.17`, `dBIC_Ring=+32.3`, `dBIC_Ring2C=-33.3`)**. Neither was tuned away; this directly quantifies why ring-clause triggers (including `L1`) remain strictly `B . E1 . [OBJ]` pending spectroscopic follow-up.
- **Forced Stage-2 check on `HOLD_05`:** Under normal screening (`V5 = 107.8 < 250`), `HOLD_05` exits cleanly at Stage 1 (`REJECT`). If forced past the `V5 >= 250` gate, `HOLD_05` attains `tier_if_forced = TIER1_FOLLOWUP` (`dBIC_Ring2C = +148.6`, `dBIC_Spiral2C = +21.3`, `dBIC_G2 = +11.1`), demonstrating that Stage-1 `V5` gating carries genuine discriminative load alongside Stage 2.
- Upstream parent-survey selection down to 9 finalists, historical threshold freeze, and blind Rank 1/36 of PC0 cannot be replayed strictly from the sealed cutout archive alone.

### 1.4 Raw L2 Chronology & Incomplete Detector Histories
- **`L8` (`WFI16`):** r0108408001001001001_0001_wfi16_f087 has 15 saturated pixels within 18 px in the cited F158 frame 304,246 s (3.52 d) earlier (nearest 15.49 px from A); peak 696 DN/s converts to 396.7 MJy/sr (6 pixels > 50 MJy/sr converted vs 9 unconverted). MAST lists 466 intervening WFI16 records; a later PID 1028 F146 frame is clear there.
- **`PC0` (`WFI15`):** On WFI15, r0102812013001002001_0002_wfi15_f146 has saturation 0.47 px from PC0 B about 26 h earlier; PC0 B independently recurs on WFI12. Prior DQ counts are imported and full detector exposure histories remain incomplete; neither a ghost nor zero contamination is established.

### 1.5 Rejected Finalists (`L7`, `L2`, `L3`) & External Service Downtime (`SIMBAD`)
1. **`L7` (`Roman J173551.78+730639.4`, `261p72x38y66`):** Evaluated inside `bundle_p2_v2` -> `REJECTED_FINALIST` (`dBIC_Spiral2C = -36.2`, `dBIC_G2 = -64.3`, `PID 1088 dchi2_eff = -9.76`; background identity undetermined).
2. **`L2_rejected` (`261p72x35y70`):** Barred/S0 host substructure in F158 Sersic residual (frac_res=21.0%, rchi2_SIE=2.07, dBIC_Ring2C=-436.1).
3. **`L3_rejected` (`261p72x42y67`):** Diffuse spiral-arm/tidal residual in F158 Sersic subtraction; unlensed spiral+2-clump beats SIE (dBIC_Spiral2C=-116.3).
4. **SIMBAD Downtime:** `UNVERIFIED_SERVICE_UNAVAILABLE (HTTP 404/timeout on 2026-12-19 across CDS and CfA endpoints)` (provisional priority; `4` applicable VizieR lens catalogs verified after dropping `J/ApJS/268/6` blazars and unresolved tables).
