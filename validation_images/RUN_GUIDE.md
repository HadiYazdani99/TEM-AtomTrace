# Run guide: the 31 tutorial cases

1. Start the app: `start.command` (Mac/Linux) or `start.bat` (Windows) in the TEM-AtomTrace folder; the browser opens http://127.0.0.1:8766.
2. Step 0 → **Tutorial / validation images** → pick a case. The app loads the image and fills in pixels per nm, material and viewing direction (editable), and sets the atoms exactly as in the paper: the designed coordinates for synthetic and atomistic-simulation cases, otherwise detection (step 1) and recovery of weak columns (step 2).
3. ⟨110⟩ cases with stacking faults or twins: step 5 **Detect defects** (types CTB/ISF/ESF/MSF, twin spacings). Boundaries and dislocations, any view: step 6 **Find boundaries & dislocations**.
4. Compare with the expected result on the case card (also in `CASES.txt`). Export images and CSV files with the buttons of each step.
5. Press Reset (or reload the page) before the next case.

`validation/run_cases.py` runs step 5 in batch on the 12 published ⟨110⟩ panels (or on the case IDs given), with the same functions as the app. Step 6 is run in the app.

| # | Case | Title | View | Run |
|---|---|---|---|---|
| 1 | S1 | Coherent twin boundary, ⟨110⟩ (synthetic) | <110> | step 6 |
| 2 | S2 | Incoherent twin boundary, ⟨110⟩ (synthetic) | <110> | step 6 |
| 3 | S11 | Stacking fault ending mid-crystal, ⟨110⟩ (synthetic) | <110> | step 5, then step 6 |
| 4 | S3 | Edge dislocation, ⟨111⟩, rotated 0° (synthetic) | <111> | step 6 |
| 5 | S4 | Edge dislocation, ⟨111⟩, rotated 17° (synthetic) | <111> | step 6 |
| 6 | S5 | Edge dislocation, ⟨110⟩, rotated 8° (synthetic) | <110> | step 6 |
| 7 | S6 | Edge dislocation, ⟨110⟩, rotated 25° (synthetic) | <110> | step 6 |
| 8 | S7 | Edge dislocation, ⟨100⟩, rotated 0° (synthetic) | <100> | step 6 |
| 9 | S8 | Perfect crystal, ⟨111⟩ (synthetic) | <111> | step 6 |
| 10 | S9 | Perfect crystal, ⟨110⟩ (synthetic) | <110> | steps 5 and 6 |
| 11 | S10 | Perfect crystal, ⟨100⟩ (synthetic) | <100> | step 6 |
| 12 | M1 | Al Σ3{112} incoherent twin, viewed along ⟨110⟩ (atomistic simulation, open data) | <110> | step 6 |
| 13 | M2 | Al Σ3{112} incoherent twin, viewed along ⟨111⟩ (atomistic simulation, open data) | <111> | step 6 |
| 14 | R1 | Al Σ3 twin, HAADF ⟨111⟩, orientation I (Zenodo MPIE) | <111> | step 6 |
| 15 | R2 | Al Σ3 twin, HAADF ⟨111⟩, orientation II (Zenodo MPIE) | <111> | step 6 |
| 16 | G2c | Twin lamella with two boundaries, Fe-Mn-Al-Ni-C steel, HAADF ⟨110⟩ (Wang 2022, Fig 2c) | <110> | step 5 |
| 17 | Z4d | Twin boundary, CrMnFeCoNi, HAADF ⟨110⟩ (Zhang 2015, Fig 4d) | <110> | step 5 |
| 18 | K5b | Superlattice extrinsic fault (SESF), CoNi-base superalloy, HAADF ⟨110⟩ (Karpstein 2026, Fig 5b) | <110> | step 5 |
| 19 | K5c | Superlattice extrinsic fault (SESF), CoNi-base superalloy, HAADF ⟨110⟩ (Karpstein 2026, Fig 5c) | <110> | step 5 |
| 20 | K5d | Superlattice extrinsic fault (SESF), CoNi-base superalloy, HAADF ⟨110⟩ (Karpstein 2026, Fig 5d) | <110> | step 5 |
| 21 | K5e | Superlattice extrinsic fault (SESF), CoNi-base superalloy, HAADF ⟨110⟩ (Karpstein 2026, Fig 5e) | <110> | step 5 |
| 22 | W2d | Superlattice intrinsic fault (SISF), Ni-base superalloy, HAADF ⟨110⟩ (Wu 2020, Fig 2d) | <110> | step 5 |
| 23 | W2i | Superlattice intrinsic fault (SISF), Ni-base superalloy, HAADF ⟨110⟩ (Wu 2020, Fig 2i) | <110> | step 5 |
| 24 | W2j | Superlattice extrinsic fault (SESF), Ni-base superalloy, HAADF ⟨110⟩ (Wu 2020, Fig 2j) | <110> | step 5 |
| 25 | N1a | Nanotwins + HCP lamellae, CrCoNi, HAADF ⟨110⟩ (Niu 2018, Fig 1a) | <110> | step 5 (then step 6) |
| 26 | N1c | Nanotwins, CrMnFeCoNi, HAADF ⟨110⟩ (Niu 2018, Fig 1c) | <110> | step 5 (then step 6) |
| 27 | Y5a | AuCu nanowire: two stacking faults, in-situ HRTEM ⟨110⟩ (Yang 2023, Fig 5a) | <110> | step 5 |
| 28 | R3 | As-sputtered Ni50Cr29Fe21, 15 Mx, 3088 (own, unpublished; not included in version 1.0.0; released after publication of the related study) | <110> | step 5 |
| 29 | R4 | As-sputtered Ni50Cr29Fe21, 30 Mx, 3090 (own, unpublished; not included in version 1.0.0; released after publication of the related study) | <110> | step 5 |
| 30 | R5 | As-sputtered Ni50Cr29Fe21, 30 Mx, 3083 (own, unpublished; not included in version 1.0.0; released after publication of the related study) | <110> | step 5 |
| 31 | R6 | Ni54Fe46, ADF-STEM 25 Mx, 0715 (own; film of Yazdani 2026, Acta Mater.) | <110> | step 5 (then step 6) |
