# Reproducibility of the test cases and of the benchmark

The files in `validation/benchmark_out/` are the results used in the article. Every random choice uses a fixed seed, so
repeated runs in one Python environment give identical files. Between versions of NumPy, SciPy and scikit-image the last
digits of the floating-point results can differ, and close to a decision threshold such a difference can move a single
column or a single defect. Rerunning a script replaces the files in `validation/benchmark_out/`; keep a copy of the
shipped files if you want to compare.

## Comparison made for version 1.0.0 (27 November 2026)

Default settings, macOS on Apple silicon, two environments:

- A: Python 3.9.6, NumPy 1.26.4, SciPy 1.13.1, scikit-image 0.24.0, Pillow 11.3.0
- B: Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0, Pillow 13.0.0

| Test | Environment A | Environment B |
|---|---|---|
| The 28 released test cases, steps 5 and 6 | All columns, defect planes, spacings, boundaries and dislocations of the article reproduce | Same as A. One short step-6 segment of case 26 (not used in the article) is 1.62 nm long instead of 1.69 nm |
| Benchmark, 840 images (`benchmark.py`) against `per_image_full.csv` | All counts, failure flags and defect types identical in all 840 images | Same as A |
| Benchmark summary (`summary_full.json`; Table 2 and Table S5) | Identical at the printed precision in all 42 conditions | Same as A |
| Retention test (`sensitivity.py recov`; Table S6) | All counts as in the shipped file | One count differs: "always drop" at 50 px/nm, pixel SNR 1, 15 % weak columns gives 22 of 79 defects found (72 reported) instead of 23 of 79 (73) |

Floating-point values of single images differ between the environments and from the shipped files by up to about 0.4 %
in the rms position error, 0.1 % in column recall and precision, and 3 % in the undetermined fraction and the spacing
error of an image in which one column changes its label. These differences disappear at the precision printed in the
tables.

## Rerunning

Use the Python of the `.venv` folder created at the first start (`.venv/bin/python`, or `.venv\Scripts\python.exe` on
Windows), from the package folder:

- `validation/benchmark.py` : the 840-image benchmark (about 15 to 45 minutes); `validation/benchmark.py quick` : four images
- `validation/sensitivity.py recov` and `validation/sensitivity.py sens` : Tables S6 and S7 (about 8 minutes each)
- `validation/run_cases.py` : step 5 on the 12 published ⟨110⟩ panels (overlays in `validation/cases_out/`)

To reproduce the shipped numbers as closely as possible, install the versions of environment A.
