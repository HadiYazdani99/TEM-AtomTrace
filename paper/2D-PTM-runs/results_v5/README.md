# 2D-PTM on the 32 TEM-AtomTrace V5 tutorial images (2026-11-05)

2D-PTM (Britton et al., Mater. Charact. 213, 114017, 2024; BSD-3) run in MATLAB Online with `sampdir='samples_v5'; run_2dptm`,
default settings (RMSD threshold 0.05, edges off), no tuning per image. Inputs: `../samples_v5/` = the case images exactly as
the app loads them (2D-PTM cannot mask a scale bar), plus half-size copies of R5 and R6 (column spacing 66 / 53 px is larger
than 2D-PTM's largest atom template, 50 px). Case list: `../samples_v5_list.csv`.

Per image: `<name>_peaks.png` (detected atoms on the image), `_structure.png` (FCC green / HCP red / BCC / other black),
`_angle.png`, `_rmsd.png`, `_centrosymmetry.png`, `_ptm.csv` (per atom). `summary_2dptm.csv` = counts and run time.
2D-PTM flips the image (flipud): its maps and CSV y axis point up.
`unlabelled_edge` = atoms within the edge margin that 2D-PTM leaves unlabelled (NaN) with edges off.

## First reading
- <110> FCC images: mostly FCC; planar defects appear as rows of HCP atoms (K5b–e: 38–39 HCP atoms each, the ESF as two
  HCP rows; W2d 31; N1a 2098 HCP = the HCP lamellae; N1c 270 = one HCP row per twin plane). 2D-PTM does not say CTB / ISF / ESF,
  gives no spacings and no boundary planes. Boundary-rich and noisy images give many "other" (G2c 279, Z2d 249, R4 438 of 1371).
- <111> FCC images (S3, S4, S8, M2, R1, R2): labelled BCC. A projected FCC <111> column pattern is hexagonal and matches
  2D-PTM's BCC <111> template; it has no FCC <111> template.
- <100> images (S7, S10): almost all "other" (no <100> template).
- R5, R6 at full size: atom finding fails (114 724 / 117 762 peaks, almost all "other"), same as on 2026-10-30.
  Half size works: R5 1052 atoms (636 FCC, 226 HCP), R6 1716 atoms (826 FCC, 187 HCP).
