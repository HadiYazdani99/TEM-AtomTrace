# 2D-PTM runs (Fig. 7, Table 1 and Table S4 of the article)

This folder holds the scripts and results of the comparison with the 2D-PTM code of Britton et al.
(Mater. Charact. 213 (2024) 114017; https://github.com/sandialabs/2d-ptm, commit a1efed7).

## Third-party code and license
The 2D-PTM code itself is not included. Two of its files are included here in modified form, as needed to run it in
the current MATLAB release: `center_template.m` (the template buffer is indexed per axis) and `plotValues.m` (a window
command not supported in MATLAB Online is commented out). Neither change affects the analysis. Both files remain
under the BSD 3-Clause License of 2D-PTM, Copyright (c) 2024, National Technology & Engineering Solutions of Sandia,
LLC (NTESS); the full license text is in `LICENSE_2D-PTM.txt`. The rest of TEM-AtomTrace is under its own BSD 3-Clause
license (`LICENSE` in the package folder).

## How to rerun
1. Download 2D-PTM at commit a1efed7 into `validation/2D-PTM-main` (the scripts add `../2D-PTM-main` to the MATLAB path;
   the two modified files in this folder take precedence over the originals). 2D-PTM needs the Image Processing,
   Signal Processing and Statistics and Machine Learning toolboxes (Parallel Computing optional).
2. Test cases (Fig. 7, Table 1): copy the case images to `samples_cases/`, then in MATLAB, in this folder:
   `sampdir = 'samples_cases'; run_2dptm` -> `results_cases/`.
3. Benchmark (Table S4), from the `validation` folder:
   - `python3 2D-PTM-runs/export_bench.py` -> `samples_bench/`, `bench_truth/` (the 840 images and their ground truth)
   - in MATLAB: `run_2dptm_bench` -> `results_bench/` (2D-PTM with its own peak finder)
   - `python3 2D-PTM-runs/export_positions.py`, then in MATLAB `run_2dptm_bench_ours` -> `results_bench_ours/`
     (2D-PTM templates on the TEM-AtomTrace columns)
   - `python3 2D-PTM-runs/score_2dptm_bench.py` and `python3 2D-PTM-runs/score_2dptm_bench.py ours` -> the scores
     in `results_bench/` and `results_bench_ours/`.
The per-image outputs of the benchmark runs (about 150 MB) are not included; the scores are. The scoring script
therefore stops without writing anything when the 2D-PTM outputs are absent, so that the shipped scores are not replaced.
`export_bench.py` and `export_positions.py` create their output folders.
