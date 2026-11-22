# Table 1 (benchmark, images without weak columns) as Markdown, from validation/benchmark_out/
# (summary_full.json + per_image_full.csv written by `python3 validation/benchmark.py`).
import csv, json, math
from collections import defaultdict
from pathlib import Path
B = Path(__file__).resolve().parents[1] / "validation/benchmark_out"
P_NM = 0.357 * math.sqrt(6) / 4
S = {(d["pxnm"], d["snr"]): d for d in json.load(open(B / "summary_full.json")) if d["weak"] == 0}
G = defaultdict(list)
for r in csv.DictReader(open(B / "per_image_full.csv")):
    if float(r["weak"]) == 0: G[(int(float(r["pxnm"])), float(r["snr"]))].append(r)
out = ["| px/nm | SNR (pixel) | SNR_col | Column recall: detection / after recovery | rms error (pm) | Planar defects found | Defect precision | Twin-spacing error, mean / max (nm) | Undetermined columns |",
       "|---|---|---|---|---|---|---|---|---|"]
for (px, snr), rows in sorted(G.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
    d = S[(px, snr)]; ok = [r for r in rows if r["failed"] in ("0", "", "0.0")]
    n = sum(int(r[f"n_{k}"]) for r in rows for k in ("CTB", "ISF", "ESF")) if ok else 79
    f = sum(int(r[f"found_{k}"]) for r in ok for k in ("CTB", "ISF", "ESF")); pr = sum(int(r[f"pred_{k}"]) for r in ok for k in ("CTB", "ISF", "ESF"))
    tp = sum(int(r[f"tp_{k}"]) for r in ok for k in ("CTB", "ISF", "ESF"))
    col = "∞" if math.isinf(snr) else f"{snr * math.sqrt(math.pi) * 0.22 * P_NM * px:.1f}"
    s = "∞" if math.isinf(snr) else f"{snr:g}"
    if not ok:
        out.append(f"| {px} | {s} | {col} | 0.000 / 0.000 ({len(rows)}/{len(rows)}: spacing not found) | – | 0/{n} | – | – | – |"); continue
    nf = len(rows) - len(ok); rec = f"{d['det_recall']:.3f} / {d['rec_recall']:.3f}" + (f" ({nf} failed)" if nf else "")
    sp = f"{d['spacing_mae_nm']:.3f} / {d['spacing_max_nm']:.3f}" if d["spacing_mae_nm"] == d["spacing_mae_nm"] else "–"
    out.append(f"| {px} | {s} | {col} | {rec} | {d['rec_rms_pm']:.1f} | {f}/{n} | {tp / pr if pr else float('nan'):.2f} | {sp} | {d['undet']:.2f} |")
print("\n".join(out))
