# TEM-AtomTrace 1.0.0

Automated identification of planar defects and dislocations in atomic-resolution images of face-centered cubic metals and alloys.

TEM-AtomTrace converts a single atomic-resolution HRTEM or STEM image into calibrated atomic-column positions and a classified inventory of planar defects (coherent twin boundaries and intrinsic, extrinsic and multilayer stacking faults, with twin spacings), orientation domains, boundaries and dislocations. Every step uses classical image analysis; no training data, machine learning or image simulation is needed. The program runs locally in a web browser, so images never leave the computer.

Authors: M. H. Yazdani and P. S. Branicio, Mork Family Department of Chemical Engineering and Materials Science, University of Southern California.

## How to cite

Software, test cases and benchmark: M. H. Yazdani, P. S. Branicio, TEM-AtomTrace 1.0.0, Zenodo (2026), https://doi.org/10.5281/zenodo.24450376

Article: M. H. Yazdani, P. S. Branicio, TEM-AtomTrace: Automated identification of planar defects and dislocations in atomic-resolution images of face-centered cubic metals and alloys (submitted).

## Start

Needs Python 3.9 or newer. The scripts in `validation/` also need matplotlib, which is listed in `requirements.txt`.

- Mac: double-click `start.command` (first time: right-click, Open)
- Windows: double-click `start.bat`
- Linux or any terminal: `./start.command`

On the first start the scripts create a `.venv` folder and install the packages of `requirements.txt` into it (internet needed once). The browser opens at http://127.0.0.1:8766. Stop with Ctrl+C in the terminal window.

## Contents

- `server.py`, `pipeline.py`, `lattice3.py`, `stack_angle.py`, `src/`, `static/`: the program and its browser interface, with the user manual.
- `validation_images/`: the test cases with their calibration and expected results (`cases.json`, `CASES.txt`) and the source and license of every image (`SOURCES.md`).
- `validation/`: generator of the synthetic structures and of the 840-image benchmark, with its result files.
- `validation/2D-PTM-runs/`: the 2D-PTM results used in Fig. 7, Table 1 and Table S4 of the article (per-case outputs of the 2D-PTM code of Britton et al., BSD 3-Clause, https://github.com/sandialabs/2d-ptm, commit a1efed7; scores on the 840 benchmark images) with the MATLAB and Python scripts that produced them and the two 2D-PTM files modified to run it (`validation/2D-PTM-runs/README.md`).

The benchmark of the article is rerun by `.venv/bin/python validation/benchmark.py` (fixed random seeds, about 15 to 45 minutes); the result files used in the article are in `validation/benchmark_out/` and a rerun replaces them. Repeated runs in one Python environment give identical files. Between versions of NumPy, SciPy and scikit-image the last digits can change: see `validation/REPRODUCIBILITY.md` for the comparison made for this release.

Use the Python of the `.venv` folder created at the first start for these scripts (`.venv/bin/python` on Mac and Linux, `.venv\Scripts\python.exe` on Windows), so that they run with the packages installed for the program.

## Test cases 28 to 30

The test cases are numbered 1 to 31 as in the article. Cases 28 to 30 are images of an as-sputtered Ni50Cr29Fe21 alloy that belong to an unpublished study; they will be added in a later version of this record after that study is published. Until then the program lists them as not yet released.

## Licenses

- Code: BSD 3-Clause license (`LICENSE`).
- Test images and data: Creative Commons Attribution 4.0 International (CC BY 4.0). Panels reproduced from published articles keep their original CC BY 4.0 license and credit lines, listed in `validation_images/SOURCES.md`.
- Third-party code: two modified files of 2D-PTM in `validation/2D-PTM-runs/` (`center_template.m`, `plotValues.m`) remain under the BSD 3-Clause license of 2D-PTM, Copyright (c) 2024 National Technology & Engineering Solutions of Sandia, LLC (`validation/2D-PTM-runs/LICENSE_2D-PTM.txt`). The 2D-PTM code itself is not included; see `validation/2D-PTM-runs/README.md` for how to rerun the comparison.

## Funding

National Science Foundation (NSF), Designing Materials to Revolutionize and Engineer our Future (DMREF) program, Grant No. 2323936.
