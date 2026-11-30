"""Synthetic benchmark of the image -> columns -> stacking-defect pipeline (Section 3.5 of the article).

Renders <110> FCC images with a known stacking sequence (CTBs, ISFs, ESFs at known layers), known column
positions, slow background, weak columns and white noise, then runs the same calls as the GUI / batch
scripts (detect -> recover -> pick_layer_angle -> auto_knobs -> analyze_array -> defect_planes -> twin_spacings)
and scores them against the ground truth.

    python3 validation/benchmark.py            # (from the package folder) full grid -> validation/benchmark_out/
    python3 validation/benchmark.py quick                   # 1 seed, few conditions

Scores per image: column recall / precision / rms position error (detect only and after recovery), defect-plane
recall and precision per type (matched by type and layer, +-1 layer), twin-boundary recall, twin-spacing error.
SNR = column peak amplitude / per-pixel noise s.d. (before 8-bit quantisation).
"""
import io, sys, csv, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; APP = HERE.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "src"))
import pipeline as P
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, auto_knobs, twin_spacings

A = 0.357; p_nm = A * np.sqrt(6) / 4; d_nm = A / np.sqrt(3)       # in-row period, {111} spacing
OUT = HERE / "benchmark_out"
CODE = {"CTB": 1, "ISF": 2, "ESF": 3}


def stacking(n_layers, rng):
    """Interface signs with CTB / ISF / ESF events at known layers (>= 4 layers apart, away from the ends)."""
    s = np.ones(n_layers - 1, int); o = 1; events = []; l = 3 + int(rng.integers(0, 3))
    while l < n_layers - 5:
        t = rng.choice(["CTB", "CTB", "ISF", "ESF"])
        if t == "CTB":
            s[l:] = -o; o = -o; events.append(("CTB", float(l)))                   # one h layer at l
        elif t == "ISF":
            s[l] = -o; events.append(("ISF", l + 0.5))                             # h at l and l+1
        else:
            s[l:l + 2] = -o; events.append(("ESF", l + 1.0))                       # h at l and l+2
        gap = int(np.clip(round(rng.lognormal(np.log(7), 0.45)), 4, 16))       # log-normal, like sputtered films
        l += gap + (2 if t == "ESF" else 1)
    return s, events


def columns(signs, nx):
    pts, lay, cum = [], [], 0.0
    for l in range(len(signs) + 1):
        if l > 0: cum += signs[l - 1] * p_nm / 3
        x = cum + p_nm * np.arange(-nx // 2, nx // 2 + 1)
        pts += [(xx, l * d_nm) for xx in x]; lay += [l] * len(x)
    return np.array(pts), np.array(lay)


def render(xy_px, shape, sigma_px, amp, rng, snr):
    H, W = shape; img = np.zeros(shape)
    r = int(np.ceil(4 * sigma_px))
    for (x, y), a in zip(xy_px, amp):
        x0, x1, y0, y1 = max(0, int(x) - r), min(W, int(x) + r + 2), max(0, int(y) - r), min(H, int(y) + r + 2)
        if x0 >= x1 or y0 >= y1: continue
        gx = np.exp(-(np.arange(x0, x1) - x) ** 2 / (2 * sigma_px ** 2)); gy = np.exp(-(np.arange(y0, y1) - y) ** 2 / (2 * sigma_px ** 2))
        img[y0:y1, x0:x1] += a * np.outer(gy, gx)
    Y, X = np.mgrid[0:H, 0:W] / max(H, W)
    img += 0.25 + 0.35 * X + 0.15 * np.sin(2 * np.pi * Y)                       # slow thickness / illumination drift
    if np.isfinite(snr): img += rng.normal(0, 1.0 / snr, shape)
    lo, hi = np.percentile(img, [0.1, 99.9])
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def match(truth, pred, tol):
    """Greedy one-to-one nearest matching within tol. Returns (i_truth, i_pred) pairs."""
    if len(pred) == 0 or len(truth) == 0: return np.zeros((0, 2), int)
    d, j = cKDTree(pred).query(truth, distance_upper_bound=tol)
    pairs, used = [], set()
    for i in np.argsort(d):
        if not np.isfinite(d[i]): break
        if j[i] in used: continue
        used.add(j[i]); pairs.append((i, j[i]))
    return np.array(pairs, int).reshape(-1, 2)


def col_scores(truth, pred, inside, tol, pxnm):
    m = match(truth, pred, tol); tin = inside(truth); pin = inside(pred)
    mt = m[tin[m[:, 0]]] if len(m) else m
    rec = len(mt) / max(tin.sum(), 1); prec = (pin[m[:, 1]].sum() if len(m) else 0) / max(pin.sum(), 1)
    err = np.linalg.norm(truth[mt[:, 0]] - pred[mt[:, 1]], axis=1) / pxnm * 1000 if len(mt) else np.array([np.nan])
    return rec, prec, float(np.sqrt(np.mean(err ** 2))), m


def run_one(pxnm, snr, weak, seed, theta, n_layers=40, nx=40, save=None):
    rng = np.random.default_rng(seed)
    signs, events = stacking(n_layers, rng)
    P_nm, lay_t = columns(signs, nx)
    t = np.radians(theta); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    Q = (P_nm - P_nm.mean(0)) @ R.T
    half = 0.5 * min(np.ptp(P_nm[:, 0]), np.ptp(P_nm[:, 1])) * 0.92            # crop a square fully inside the lattice
    W = int(2 * half * pxnm); xy = (Q + half) * pxnm
    keep = (xy > -10).all(1) & (xy < W + 10).all(1); xy, lay_t = xy[keep], lay_t[keep]
    amp = np.where(rng.random(len(xy)) < weak, 0.4, 1.0)
    sigma = 0.22 * p_nm * pxnm                                                    # column s.d. = 0.22 nearest-neighbor distance
    img = render(xy, (W, W), sigma, amp, rng, snr)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "PNG")
    s = P.Session(buf.getvalue(), "bench"); tm = time.time()
    try:
        dd = s.detect({"mask_bar": 0}, 1.0); rc = s.recover(dd["pts"], {}, 1.0, {"mask_bar": 0})
    except ValueError:                                                            # automatic lattice spacing failed: count as a miss
        out = dict(pxnm=pxnm, snr=snr, weak=weak, seed=seed, theta=theta, failed=1, det_recall=0.0, rec_recall=0.0)
        for k in ("CTB", "ISF", "ESF"): out.update({f"n_{k}": sum(e[0] == k for e in events), f"found_{k}": 0, f"pred_{k}": 0, f"tp_{k}": 0})
        out.update(n_twinb=sum(e[0] == "CTB" for e in events), found_twinb=0, pred_twinb=0, n_spacing_true=max(sum(e[0] == "CTB" for e in events) - 1, 0), n_spacing_ok=0)
        return out
    det = dd["pts"]; xyp = np.vstack([rc["base_kept"], rc["recovered"]]); sp = dd["spacing"]
    nn = p_nm * pxnm; tol = 0.35 * nn
    inside = lambda q: ((q > nn) & (q < W - nn)).all(1)
    r0, p0, e0, _ = col_scores(xy, det, inside, tol, pxnm)
    r1, p1, e1, m = col_scores(xy, xyp, inside, tol, pxnm)
    out = dict(pxnm=pxnm, snr=snr, weak=weak, seed=seed, theta=theta, failed=0, n_true=int(inside(xy).sum()), spacing_px=sp,
               spacing_err=sp / nn - 1, det_recall=r0, det_precision=p0, det_rms_pm=e0, rec_recall=r1, rec_precision=p1, rec_rms_pm=e1)
    # stacking analysis exactly as the batch scripts
    pk = pick_layer_angle(xyp, pxnm); th = pk["theta"]
    tk = auto_knobs(xyp, th, 3)
    st = analyze_array(xyp, pxnm, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th)
    planes = defect_planes(st, min_atoms=tk["min_plane_atoms"]); lab = np.asarray(st["label"]); lay_p = st["L"]["layer"]
    tw = twin_spacings(planes, lay_p, st["label"], st["L"]["xp"], pxnm)
    # predicted layer -> true layer (median over matched columns); atoms with no match ignored
    tl = np.full(len(xyp), np.nan); tl[m[:, 1]] = lay_t[m[:, 0]]
    lmap = {}
    for l in np.unique(lay_p):
        v = tl[(lay_p == l) & np.isfinite(tl)]
        if len(v): lmap[int(l)] = float(np.median(v))
    def true_layer(l0, l1):
        v = [lmap[l] for l in range(int(np.floor(l0)), int(np.ceil(l1)) + 1) if l in lmap]
        return float(np.mean(v)) if v else np.nan
    pred = [(pl["type"], true_layer(*pl["layers"])) for pl in planes]
    name = {1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF"}
    pred = [(name[pl["code"]], tlay) for pl, (_, tlay) in zip(planes, pred)]
    ev_used, pr_used = set(), set(); conf = []
    for i, (te, tlv) in enumerate(events):                                       # same type and within 1 layer
        for j, (tp, plv) in enumerate(pred):
            if j in pr_used or not np.isfinite(plv): continue
            if abs(plv - tlv) <= 1.0:
                conf.append((te, tp))
                if tp == te: ev_used.add(i); pr_used.add(j)
                break
    for k in ("CTB", "ISF", "ESF"):
        out[f"n_{k}"] = sum(e[0] == k for e in events)
        out[f"found_{k}"] = sum(1 for i in ev_used if events[i][0] == k)
        out[f"pred_{k}"] = sum(1 for tp, _ in pred if tp == k)
        out[f"tp_{k}"] = sum(1 for j in pr_used if pred[j][0] == k)
    out["pred_MSF"] = sum(1 for tp, _ in pred if tp == "MSF")
    out["confusions"] = ";".join(f"{a}->{b}" for a, b in conf if a != b)
    # twin boundaries and spacings
    tb_true = [l for k, l in events if k == "CTB"]
    tb_pred = [true_layer(b["layer_c"], b["layer_c"]) for b in tw["boundaries"]]
    hit = {}
    for i, l in enumerate(tb_true):
        c = [j for j, q in enumerate(tb_pred) if np.isfinite(q) and abs(q - l) <= 1.0 and j not in hit.values()]
        if c: hit[i] = c[0]
    out["n_twinb"] = len(tb_true); out["found_twinb"] = len(hit); out["pred_twinb"] = len(tb_pred)
    errs = []
    for sp_ in tw["spacings"]:
        if sp_["uncertain"]: continue
        ia = [i for i, j in hit.items() if tw["boundaries"][j] is sp_["a"]]; ib = [i for i, j in hit.items() if tw["boundaries"][j] is sp_["b"]]
        if ia and ib and ib[0] == ia[0] + 1:
            errs.append(sp_["nm"] - (tb_true[ib[0]] - tb_true[ia[0]]) * d_nm)
    out["n_spacing_true"] = max(len(tb_true) - 1, 0); out["n_spacing_ok"] = len(errs)
    out["spacing_mae_nm"] = float(np.mean(np.abs(errs))) if errs else np.nan
    out["spacing_max_nm"] = float(np.max(np.abs(errs))) if errs else np.nan
    out["undetermined_frac"] = float(np.mean(lab == -1)); out["layer_angle"] = float(th); out["sec"] = time.time() - tm
    if save:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        col = {0: "#5b8bd9", 1: "#ff3030", 2: "#ffd21f", 3: "#ff8c1a", 4: "#d050ff", -1: "#6b7280"}
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(img, cmap="gray"); ax[0].scatter(xy[:, 0], xy[:, 1], s=4, c="lime", lw=0); ax[0].scatter(xyp[:, 0], xyp[:, 1], s=8, facecolors="none", edgecolors="r", lw=.6)
        ax[0].set_title(f"{pxnm} px/nm, SNR {snr}, weak {weak}: truth (green) / found (red)", fontsize=9)
        ax[1].imshow(img, cmap="gray")
        for k in (0, -1, 1, 2, 3, 4):
            mk = lab == k
            if mk.any(): ax[1].scatter(xyp[mk, 0], xyp[mk, 1], s=10 if k > 0 else 4, c=col[k], lw=0)
        ax[1].set_title("truth: " + ", ".join(f"{k}@{l:g}" for k, l in events), fontsize=7)
        for a in ax: a.axis("off")
        fig.tight_layout(); fig.savefig(save, dpi=110); plt.close(fig)
    return out


def summarise(rows, fn):
    keys = sorted({(r["pxnm"], r["snr"], r["weak"]) for r in rows}, key=lambda k: (k[0], -k[1] if np.isfinite(k[1]) else -1e9, k[2]))
    lines = ["pxnm  SNR   weak | det rec/prec  rms_pm | +recov rec/prec rms_pm | CTB rec/prec | ISF rec/prec | ESF rec/prec | twinB rec | spacing ok  MAE_nm max_nm | undet  (det/recov means include failed images as recall 0)"]
    agg = []
    for k in keys:
        R = [r for r in rows if (r["pxnm"], r["snr"], r["weak"]) == k]
        S = lambda f: float(np.nanmean([r.get(f, np.nan) for r in R]))
        tot = lambda f: sum(r[f] for r in R)
        rp = lambda t: (tot(f"found_{t}") / max(tot(f"n_{t}"), 1), tot(f"tp_{t}") / max(tot(f"pred_{t}"), 1))
        e = [r["spacing_mae_nm"] for r in R if np.isfinite(r.get("spacing_mae_nm", np.nan))]
        mx = [r["spacing_max_nm"] for r in R if np.isfinite(r.get("spacing_max_nm", np.nan))]
        d = dict(pxnm=k[0], snr=k[1], weak=k[2], n_img=len(R), det_recall=S("det_recall"), det_precision=S("det_precision"), det_rms_pm=S("det_rms_pm"),
                 rec_recall=S("rec_recall"), rec_precision=S("rec_precision"), rec_rms_pm=S("rec_rms_pm"),
                 **{f"{t}_recall": rp(t)[0] for t in CODE}, **{f"{t}_precision": rp(t)[1] for t in CODE},
                 **{f"n_{t}": tot(f"n_{t}") for t in CODE}, twinb_recall=tot("found_twinb") / max(tot("n_twinb"), 1),
                 spacing_ok=f"{tot('n_spacing_ok')}/{tot('n_spacing_true')}", spacing_mae_nm=float(np.mean(e)) if e else np.nan,
                 spacing_max_nm=float(np.max(mx)) if mx else np.nan, undet=S("undetermined_frac"), n_failed=tot("failed"))
        agg.append(d)
        lines.append(f"{k[0]:4.0f} {k[1]:5.1f} {k[2]:4.2f} | {d['det_recall']:.3f}/{d['det_precision']:.3f} {d['det_rms_pm']:6.1f} | {d['rec_recall']:.3f}/{d['rec_precision']:.3f} {d['rec_rms_pm']:6.1f} | "
                     + " | ".join(f"{d[t+'_recall']:.2f}/{d[t+'_precision']:.2f}" for t in CODE)
                     + f" | {d['twinb_recall']:.2f} | {d['spacing_ok']:>7} {d['spacing_mae_nm']:.3f} {d['spacing_max_nm']:.3f} | {d['undet']:.3f}" + (f"  spacing failed {d['n_failed']}" if d['n_failed'] else ""))
    Path(fn).write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))
    return agg


if __name__ == "__main__":
    quick = "quick" in sys.argv[1:]
    OUT.mkdir(exist_ok=True)
    PX = [30, 50, 100]; SNR = [np.inf, 8.0, 4.0, 2.0, 1.5, 1.0, 0.7]; WEAK = [0.0, 0.15]; SEEDS = range(1) if quick else range(20)
    if quick: PX, SNR = [50], [np.inf, 1.0]
    rows = []
    for px in PX:
        for snr in SNR:
            for wk in WEAK:
                for sd in SEEDS:
                    th = float(np.random.default_rng(1000 + sd).uniform(-25, 25))
                    sv = OUT / f"overlay_px{px}_snr{snr:g}_weak{wk:g}.png" if sd == 0 else None
                    r = run_one(px, snr, wk, sd, th, save=sv); rows.append(r)
                    if r["failed"]: print(f"px {px} snr {snr} weak {wk} seed {sd}: automatic spacing FAILED", flush=True); continue
                    print(f"px {px} snr {snr} weak {wk} seed {sd}: rec {r['rec_recall']:.3f} prec {r['rec_precision']:.3f} rms {r['rec_rms_pm']:.1f} pm | "
                          f"CTB {r['found_CTB']}/{r['n_CTB']} ISF {r['found_ISF']}/{r['n_ISF']} ESF {r['found_ESF']}/{r['n_ESF']} "
                          f"twinB {r['found_twinb']}/{r['n_twinb']} sp {r['n_spacing_ok']}/{r['n_spacing_true']} {r['confusions']} ({r['sec']:.1f}s)", flush=True)
    tag = "quick" if quick else "full"
    with open(OUT / f"per_image_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(r for r in rows if not r["failed"]).keys()), restval=""); w.writeheader(); w.writerows(rows)
    agg = summarise(rows, OUT / f"summary_{tag}.txt")
    json.dump(agg, open(OUT / f"summary_{tag}.json", "w", encoding="utf-8"), indent=1, default=float)
