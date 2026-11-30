# 2D-PTM on the test cases

Output of the 2D-PTM code of Britton et al. (Mater. Charact. 213 (2024) 114017; https://github.com/sandialabs/2d-ptm,
commit a1efed7, BSD 3-Clause) for the test cases of TEM-AtomTrace (Fig. 7 and Table 1 of the article), run in MATLAB with
`run_2dptm.m` and its default settings (rms deviation threshold 0.05, edge columns excluded), without tuning per image.
The inputs were the case images as the program loads them (2D-PTM cannot mask a scale bar). Cases 30 and 31 were also run
at half size, because their column spacing (66 and 53 px) exceeds the largest template of 2D-PTM (50 px); the full-size
analysis of these two images failed.

Files, per case `<NN>_<id>`, where `<id>` is the case identifier of `validation_images/cases.json` and `<NN>` is the run
number (not the case number of Table S2; for example, `32_R6` is case 31):
- `<NN>_<id>_ptm.csv` (no header row): one row per column found by 2D-PTM; the first three values are x, y and the
  structure (1 FCC, 2 BCC, 3 HCP, 0 other, NaN for the edge columns that 2D-PTM leaves unlabeled), followed by further
  per-column output of 2D-PTM. 2D-PTM flips the image upside down, so its y axis points up.
- `summary_2dptm.csv`: counts per structure and run time for every case.

The images of cases 28 to 30 are released after the publication of the study to which they belong.
