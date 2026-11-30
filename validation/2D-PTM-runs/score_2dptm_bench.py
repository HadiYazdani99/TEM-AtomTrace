"""Score 2D-PTM on the 840 synthetic benchmark images with the same defect rules as TEM-AtomTrace.

2D-PTM gives one structure label per column (FCC / HCP / BCC / other). An HCP label means that the two neighboring
layers sit in the same position, i.e. the column is in a hexagonal (h) layer. Here every 2D-PTM column is assigned to
its true layer (nearest true column within 0.35 p), so row finding is done perfectly for 2D-PTM (a best case). A layer
is h if more than half of its labeled columns are HCP, k if more than half are FCC, otherwise undetermined. The h/k
sequence is then typed exactly as in TEM-AtomTrace: 1 h = CTB, 2 adjacent h = ISF, h-k-h = ESF, >= 3 adjacent h = MSF,
and matched to the true defects by type and layer (within 1), as in benchmark.py.

    python3 2D-PTM-runs/score_2dptm_bench.py            -> results_bench/score_2dptm_bench.{json,txt}
    python3 2D-PTM-runs/score_2dptm_bench.py selftest   -> perfect synthetic labels must score 100 %
    python3 2D-PTM-runs/score_2dptm_bench.py ours       -> labeling-only run (2D-PTM templates on TEM-AtomTrace columns):
                                                          results_bench_ours/score_2dptm_bench_ours.{json,txt}
"""
import sys, json, math, csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
H = Path(__file__).resolve().parent
P_NM = 0.357 * np.sqrt(6) / 4


def layer_types(lay_of_col, lab, n_layers):
    t = np.full(n_layers, -1)
    for l in range(n_layers):
        m = lay_of_col == l
        v = lab[m]; v = v[v >= 0]                                # labeled columns only (edge columns are NaN -> -1)
        if len(v) < 3: continue
        if np.mean(v == 3) > 0.5: t[l] = 1                      # h
        elif np.mean(v == 1) > 0.5: t[l] = 0                    # k
    return t


def type_defects(t):
    """h/k/undetermined per layer -> list of (type, center layer). Same grouping as stacking.py."""
    out = []; l = 0; n = len(t)
    while l < n:
        if t[l] != 1: l += 1; continue
        r = l
        while r + 1 < n and t[r + 1] == 1: r += 1
        run = r - l + 1
        if run == 1 and r + 2 < n and t[r + 1] == 0 and t[r + 2] == 1 and (r + 3 >= n or t[r + 3] != 1):
            out.append(("ESF", l + 1.0)); l = r + 3; continue
        out.append(({1: "CTB", 2: "ISF"}.get(run, "MSF"), (l + r) / 2)); l = r + 1
    return out


def score_one(truth, xy_ptm, lab):
    xy_t = np.asarray(truth["xy"]); lay_t = np.asarray(truth["layer"]); px = truth["pxnm"]
    d, i = cKDTree(xy_t).query(xy_ptm); ok = d <= 0.35 * P_NM * px
    lay = np.full(len(xy_ptm), -1); lay[ok] = lay_t[i[ok]]
    t = layer_types(lay, lab, int(lay_t.max()) + 1)
    pred = type_defects(t); ev = [(e[0], float(e[1])) for e in truth["events"]]
    used = set(); found = 0
    for te, tl in ev:
        for j, (tp, pl) in enumerate(pred):
            if j in used: continue
            if abs(pl - tl) <= 1.0:
                if tp == te: used.add(j); found += 1
                break
    return dict(n=len(ev), found=found, pred=len(pred), tp=len(used), undet=float(np.mean(t[1:-1] == -1)), matched=float(ok.mean()))


def load_ptm(csvf, Hpx):
    a = np.genfromtxt(csvf, delimiter=",", ndmin=2)              # writematrix: no header; x, y, structure (NaN = edge)
    xy = np.c_[a[:, 0] - 1, Hpx - a[:, 1]]                       # 2D-PTM: 1-based, y up (flipud) -> image coordinates
    lab = np.nan_to_num(a[:, 2], nan=-1).astype(int)
    return xy, lab


def snr_col(px, snr):
    return float("inf") if snr is None else snr * math.sqrt(math.pi) * 0.22 * P_NM * px


def main(tag=""):
    res = []; tdir = H / "bench_truth"; rdir = H / ("results_bench" + tag)
    truth = sorted(tdir.glob("*.json"))
    # The per-image 2D-PTM outputs are not part of the release (about 150 MB). Without them a run would replace the
    # shipped reference scores by an empty table, so nothing is written unless the inputs are there.
    if not truth:
        sys.exit("no ground-truth files in bench_truth/: run export_bench.py first. The shipped score files were left unchanged.")
    if not any((rdir / f"{jf.stem}_ptm.csv").exists() for jf in truth):
        sys.exit(f"no 2D-PTM output (*_ptm.csv) in {rdir.name}/: run 2D-PTM first (see README.md). The shipped score files were left unchanged.")
    for jf in truth:
        tr = json.load(open(jf, encoding="utf-8")); c = rdir / f"{jf.stem}_ptm.csv"
        row = dict(name=jf.stem, pxnm=tr["pxnm"], snr=tr["snr"], weak=tr["weak"], snr_col=snr_col(tr["pxnm"], tr["snr"]))
        if not c.exists(): row.update(status="missing", n=len(tr["events"]), found=0, pred=0, tp=0); res.append(row); continue
        try:
            xy, lab = load_ptm(c, tr["W"]); row.update(status="ok", **score_one(tr, xy, lab))
        except Exception as e:
            row.update(status=f"error {e}", n=len(tr["events"]), found=0, pred=0, tp=0)
        res.append(row)
    if not any(r["status"] == "ok" for r in res):
        sys.exit(f"no 2D-PTM output in {rdir.name}/ could be scored (empty or unreadable files). The shipped score files were left unchanged.")
    (rdir / f"score_2dptm_bench{tag}.json").write_text(json.dumps(res, indent=0), encoding="utf-8")
    lines = ["px/nm  SNR  weak  SNR_col | found / n  precision | undetermined layers | images ok"]
    keys = sorted({(r["pxnm"], r["snr"] if r["snr"] is not None else 1e9, r["weak"]) for r in res}, key=lambda k: (k[0], -k[1], k[2]))
    for px, s, w in keys:
        R = [r for r in res if r["pxnm"] == px and (r["snr"] if r["snr"] is not None else 1e9) == s and r["weak"] == w]
        n = sum(r["n"] for r in R); f = sum(r["found"] for r in R); p = sum(r["pred"] for r in R); tp = sum(r["tp"] for r in R)
        u = [r["undet"] for r in R if r["status"] == "ok"]
        lines.append(f"{px:4d} {('inf' if s == 1e9 else s):>5} {w:4.2f} {R[0]['snr_col']:6.1f} | {f:3d} / {n:3d}  {tp / p if p else float('nan'):.2f} | "
                     f"{np.mean(u) if u else float('nan'):.2f} | {sum(r['status'] == 'ok' for r in R)}/{len(R)}")
    for thr in (6, 4):
        R = [r for r in res if r["snr_col"] >= thr]
        n = sum(r["n"] for r in R); f = sum(r["found"] for r in R); p = sum(r["pred"] for r in R); tp = sum(r["tp"] for r in R)
        lines.append(f"SNR_col >= {thr}: {f}/{n} = {100 * f / max(n, 1):.1f} % found, precision {100 * tp / max(p, 1):.1f} % ({len(R)} images)")
    (rdir / f"score_2dptm_bench{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))


def selftest():
    """Perfect labels from the ground truth (HCP where the true stacking has an h layer) must give 100 %."""
    tot = dict(n=0, found=0, pred=0)
    for jf in sorted((H / "bench_truth").glob("b_px050_snrinf_w00_s*.json")):
        tr = json.load(open(jf, encoding="utf-8")); lay = np.asarray(tr["layer"]); nl = lay.max() + 1
        hl = set()
        for k, l in tr["events"]:
            if k == "CTB": hl.add(int(l))
            elif k == "ISF": hl |= {int(l - 0.5), int(l + 0.5)}
            else: hl |= {int(l - 1), int(l + 1)}
        lab = np.array([3 if l in hl else 1 for l in lay]); xy = np.asarray(tr["xy"])
        r = score_one(tr, xy, lab)
        for k in tot: tot[k] += r[k]
    print("selftest (perfect labels, 50 px/nm, no noise):", tot)
    if tot["n"] == 0: sys.exit("selftest: no ground-truth files in bench_truth/ (run export_bench.py first)")
    if not (tot["found"] == tot["n"] == tot["pred"]): sys.exit("selftest FAILED: perfect labels must give found = n = pred")


if __name__ == "__main__":
    selftest() if "selftest" in sys.argv[1:] else main("_ours" if "ours" in sys.argv[1:] else "")
