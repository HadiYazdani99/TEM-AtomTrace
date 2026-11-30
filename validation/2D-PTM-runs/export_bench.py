"""Export the 840 synthetic benchmark images (same seeds, angles and noise as validation/benchmark.py) as PNG
for 2D-PTM, plus the ground truth (column positions, layers, defect events) as JSON for scoring.
    python3 2D-PTM-runs/export_bench.py   -> 2D-PTM-runs/samples_bench/*.png, bench_truth/*.json"""
import sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
sys.path.insert(0, str(ROOT / "validation")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
import sensitivity as S                      # make() = benchmark.run_one's image generation, same seeds/angles
(H / "samples_bench").mkdir(exist_ok=True); (H / "bench_truth").mkdir(exist_ok=True)
PX = [30, 50, 100]; SNR = [np.inf, 8.0, 4.0, 2.0, 1.5, 1.0, 0.7]; WEAK = [0.0, 0.15]
n = 0
for px in PX:
    for snr in SNR:
        for wk in WEAK:
            for sd in range(20):
                png, xy, lay, ev, W = S.make(px, snr, wk, sd)
                name = f"b_px{px:03d}_snr{'inf' if not np.isfinite(snr) else ('%g' % snr).replace('.', 'p')}_w{int(wk*100):02d}_s{sd:02d}"
                (H / "samples_bench" / f"{name}.png").write_bytes(png)
                json.dump(dict(pxnm=px, snr=None if not np.isfinite(snr) else snr, weak=wk, seed=sd, W=W, xy=np.round(xy, 3).tolist(),
                               layer=lay.astype(int).tolist(), events=ev), open(H / "bench_truth" / f"{name}.json", "w", encoding="utf-8"))
                n += 1
print("exported", n)
