"""TEM-AtomTrace columns (detect + recover, default settings, exactly as benchmark.py) for the 840 benchmark images,
written in 2D-PTM's coordinate convention (p2dshift: x + 1, H - y; the image is flipped upside down in 2D-PTM), so that
2D-PTM's template matching can be run on our columns (labeling-only test).
    python3 2D-PTM-runs/export_positions.py  -> 2D-PTM-runs/pos_bench/<name>_pos.csv (no file when detection failed)"""
import sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import pipeline as P
out = H / "pos_bench"; n_ok = n_fail = 0
if not list((H / "samples_bench").glob("*.png")):
    sys.exit("no images in samples_bench/: run export_bench.py first")
out.mkdir(exist_ok=True)
for png in sorted((H / "samples_bench").glob("*.png")):
    t = json.load(open(H / "bench_truth" / f"{png.stem}.json", encoding="utf-8")); W = t["W"]
    s = P.Session(png.read_bytes(), png.stem)
    try:
        d = s.detect({"mask_bar": 0}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": 0})
    except ValueError:
        n_fail += 1; continue
    xy = np.vstack([rc["base_kept"], rc["recovered"]])
    np.savetxt(out / f"{png.stem}_pos.csv", np.c_[xy[:, 0] + 1, W - xy[:, 1]], delimiter=",", fmt="%.3f")
    n_ok += 1
print("positions written", n_ok, "detection failed", n_fail)
