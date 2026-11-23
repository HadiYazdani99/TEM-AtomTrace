# Table S2 of the article: positional uncertainty of each experimental <110> image, after Britton et al. 2024 (Table 1):
# a 2D primitive lattice (basis (a/4)<112>: equal lengths a*sqrt(6)/4, 70.53 deg apart) is least-squares fitted to the
# columns of a defect-free patch inside one twin domain; sigma = mean distance of the columns from the fitted lattice.
# Patch: the disc (radius 3 -> 0.8 nm, first size that works) with the most columns, no column labeled as a defect by
# step 5 and at most 10 % undetermined, centers on a grid; columns are the default positions (detect + recover).
# Usage: python3 paper/figures/make_table2_sigma.py   -> prints a Markdown table and writes table2_sigma.csv
import sys, json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; APP = ROOT
sys.path.insert(0, str(APP)); sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from scipy.spatial import cKDTree
import pipeline as P
from stack_angle import pick_layer_angle
from stacking import analyze_array, auto_knobs

def fit_lattice(xy, a_px):
    c = xy.mean(0); i0 = np.argmin(((xy - c) ** 2).sum(1)); T = cKDTree(xy)
    d, j = T.query(xy, k=5); v = (xy[j[:, 1:5]] - xy[:, None]).reshape(-1, 2); d = d[:, 1:5].ravel()
    v = v[np.abs(d - a_px * np.sqrt(6) / 4) < 0.2 * a_px * np.sqrt(6) / 4]
    ang = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 180
    h, e = np.histogram(ang, 180, (0, 180)); p1 = e[np.argmax(h)]
    h2 = h.copy(); idx = np.arange(180); h2[np.abs(((idx - p1 + 90) % 180) - 90) < 20] = 0; p2 = e[np.argmax(h2)]
    B = []
    for pk in (p1, p2):
        m = np.abs(((ang - pk + 90) % 180) - 90) < 10; w = v[m]
        w = np.where((w @ np.array([np.cos(np.radians(pk)), np.sin(np.radians(pk))]))[:, None] < 0, -w, w); B.append(w.mean(0))
    B = np.array(B).T; o = xy[i0]
    for _ in range(4):
        ij = np.round(np.linalg.solve(B, (xy - o).T).T)
        A = np.c_[np.ones(len(xy)), ij]                                   # x = o + i*b1 + j*b2
        sol, *_ = np.linalg.lstsq(A, xy, rcond=None); o = sol[0]; B = sol[1:].T
    res = xy - (o + ij @ B.T); r = np.hypot(res[:, 0], res[:, 1])
    l1, l2 = np.linalg.norm(B[:, 0]), np.linalg.norm(B[:, 1])
    angle = np.degrees(np.arccos(abs(B[:, 0] @ B[:, 1]) / l1 / l2)); angle = angle if angle < 90 else 180 - angle
    return r.mean(), max(l1, l2) / min(l1, l2), angle, (l1 + l2) / 2

cases = json.load(open(APP / "validation_images/cases.json")); rows = []
for n, c in enumerate(cases, 1):
    if n < 16 or c["zone"] != "<110>": continue
    if c.get("released") is False: rows.append(dict(n=n, id=c["id"], pxnm=c["pxnm"], N="not released")); continue
    px = float(c["pxnm"]); a = float(c["material"]); mb = int(bool(c.get("mask_bar")))
    s = P.Session((APP / "validation_images" / c["file"]).read_bytes(), c["id"])
    d = s.detect({"mask_bar": mb}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": mb}); xy = np.vstack([rc["base_kept"], rc["recovered"]])
    th = pick_layer_angle(xy, px)["theta"]; tk = auto_knobs(xy, th, 3)
    st = analyze_array(xy, px, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th); lab = np.asarray(st["label"])
    T = cKDTree(xy); best = None
    for R_nm in (3.0, 2.0, 1.5, 1.0, 0.8):
        R = R_nm * px; lo, hi = xy.min(0) + R, xy.max(0) - R
        if (hi <= lo).any(): continue
        g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 25), np.linspace(lo[1], hi[1], 25)), -1).reshape(-1, 2)
        for ctr in g:
            ii = T.query_ball_point(ctr, R)
            if len(ii) < 30 or (lab[ii] > 0).any() or np.mean(lab[ii] == -1) > 0.1: continue
            if best is None or len(ii) > len(best[1]): best = (R_nm, ii)
        if best: break
    if not best: rows.append(dict(n=n, id=c["id"], pxnm=px, N="–")); print(c["id"], "no clean patch"); continue
    R_nm, ii = best; sig, ratio, ang, L = fit_lattice(xy[ii], a * px)
    sig_pm = sig / px * 1000; p_pm = a * np.sqrt(6) / 4 * 1000
    rows.append(dict(n=n, id=c["id"], pxnm=px, N=len(ii), R=R_nm, sig_pm=round(sig_pm, 1), sig_p=round(sig_pm / p_pm, 3),
                     sig_a=round(sig_pm / (a * 1000), 3), ratio=round(ratio, 4), angle=round(ang, 2), L_nm=round(L / px, 4)))
    print(rows[-1])
with open(Path(__file__).resolve().parent / "table2_sigma.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(max(rows, key=len).keys())); w.writeheader(); [w.writerow(r) for r in rows]
