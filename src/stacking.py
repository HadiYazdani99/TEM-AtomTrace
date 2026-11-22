"""ABC-stacking analysis from digitized atom positions.

Layer l -> l+1 lateral shift has a sign (+/-) of ~1/3 of the in-row period.
  cubic  (k) layer : sign above == sign below  (straight, tilted line)
  hexag. (h) layer : sign above != sign below  (zigzag / break)
Vertical runs of h layers at the same x give the defect:
  1 h            -> coherent twin boundary (CTB)   : direction of the tilt reverses
  2 adjacent h   -> intrinsic stacking fault (ISF) : single wrong shift, direction restored
  h k h          -> extrinsic stacking fault (ESF) : (= thin twin lamella, 2 CTBs 2 layers apart)
  >=3 adjacent h -> multilayer stacking fault / hexagonal (zigzag) segment (MSF)
Label codes: 0 cubic bulk, 1 CTB, 2 ISF, 3 ESF, 4 MSF, -1 undetermined
"""
import numpy as np
from layers import load, assign_layers, layer_period, shifts_to_next, shifts_to_prev

NAMES = {0: "bulk (cubic)", 1: "coherent twin boundary", 2: "intrinsic SF", 3: "extrinsic SF", 4: "multilayer SF", -1: "undetermined"}


def interface_field(L, p, sig_p=2.5, min_abs=0.12):
    """For each interface l|l+1 return (x, signed value) samples from both layers' atoms."""
    xp, lay = L["xp"], L["layer"]
    nxt, prv = shifts_to_next(L, p), shifts_to_prev(L, p)
    nl = lay.max() + 1
    samples = [([], []) for _ in range(nl - 1)]
    for i in range(len(xp)):
        l = lay[i]
        if l < nl - 1 and not np.isnan(nxt[i]) and abs(nxt[i]) > min_abs:
            samples[l][0].append(xp[i]); samples[l][1].append(np.sign(nxt[i]))
        if l > 0 and not np.isnan(prv[i]) and abs(prv[i]) > min_abs:
            samples[l - 1][0].append(xp[i]); samples[l - 1][1].append(-np.sign(prv[i]))  # shift l-1 -> l
    return [(np.array(a), np.array(b)) for a, b in samples]


def smooth_sign(field, x, sig):
    xs, v = field
    if len(xs) == 0: return 0.0
    w = np.exp(-(x - xs) ** 2 / (2 * sig ** 2))
    return float((w * v).sum() / (w.sum() + 1e-9)) if w.sum() > 1e-3 else 0.0


def auto_knobs(xy, theta=None, deg_poly=3):
    """Estimate the data-dependent step-5 knobs for a given layer angle (None = find it automatically).
    period_px  : median in-row gap between atoms
    min_abs    : 0.4 x the typical shift size (ideal ABC shift = 1/3 -> 0.13, close to the old fixed 0.12)
    min_len    : 15 % of the typical atoms per row (old fixed 8 for ~55 atoms per row)
    min_plane  : 22 % of the typical atoms per row (old fixed 12)"""
    L = assign_layers(xy, deg_poly=deg_poly, theta=theta); p = layer_period(L)
    s = shifts_to_next(L, p); a = np.abs(s[~np.isnan(s)])
    big = a[a > 0.15]; mag = float(np.median(big)) if len(big) >= 20 else 1 / 3
    mag = min(max(mag, 0.2), 0.5)
    cnt = np.bincount(L["layer"]); med = float(np.median(cnt[cnt >= 0.3 * cnt.max()]))
    return dict(theta=float(L["theta"]), period_px=float(p), row_spacing_px=float(L["d"]), shift_size=mag,
                atoms_per_row=med, min_abs=float(np.clip(0.4 * mag, 0.05, 0.2)),
                min_len=int(np.clip(round(0.15 * med), 3, 12)), min_plane_atoms=int(np.clip(round(0.22 * med), 4, 30)))


def candidate_info(xy, pxnm, top=5):
    """For each candidate row direction: the numbers needed to decide which one is the {111} family."""
    from layers import angle_candidates
    out = []
    for c in angle_candidates(xy, top=top):
        L = assign_layers(xy, theta=c["angle"]); p = layer_period(L)
        s = shifts_to_next(L, p); s = np.abs(s[~np.isnan(s)])
        out.append(dict(angle=c["angle"], sharpness_rel=round(c["rel"], 3), row_spacing_nm=round(L["d"] / pxnm, 4),
                        in_row_nm=round(p / pxnm, 4), band_third=round(float(np.mean((s > .25) & (s <= .42))), 3),
                        band_half=round(float(np.mean(s > .42)), 3)))
    return out


def analyze(n, tag="iter3", **kw):
    a = load(n, tag)
    r = analyze_array(a[:, :2], float(np.median(a[:, 0] / a[:, 2])), **kw)
    r["atoms"] = a
    return r


def analyze_array(xy, pxnm, conf=0.35, min_len=8, sig_p=2.5, min_abs=0.12, deg_poly=3,
                  theta=None, period_px=None, extent_p=6.0, gap_p=3.0):
    """Stacking analysis on a plain (N,2) array of x,y in pixels. All knobs exposed for the GUI."""
    xy = np.asarray(xy, float)
    L = assign_layers(xy, deg_poly=deg_poly, theta=theta)
    p = float(period_px) if period_px else layer_period(L)
    F = interface_field(L, p, min_abs=min_abs)
    lay, xp = L["layer"], L["xp"]; nl = lay.max() + 1
    sig = sig_p * p
    # per-atom h/k from smoothed signs of the interface below and above
    T = np.zeros(len(xp), int)  # 1 = h, 0 = k, -1 = unknown
    for i in range(len(xp)):
        l = lay[i]
        if l == 0 or l == nl - 1: T[i] = -1; continue
        mb, ma = smooth_sign(F[l - 1], xp[i], sig), smooth_sign(F[l], xp[i], sig)
        if abs(mb) < conf or abs(ma) < conf: T[i] = -1
        else: T[i] = 1 if mb * ma < 0 else 0
    # label lookup T_l(x): nearest atom of layer l
    byl = [np.where(lay == l)[0] for l in range(nl)]
    xs_l = [np.sort(xp[b]) for b in byl]
    ord_l = [b[np.argsort(xp[b])] for b in byl]

    def Tat(l, x):
        if l < 0 or l >= nl or len(xs_l[l]) == 0: return -1
        k = np.searchsorted(xs_l[l], x); k = min(max(k, 1), len(xs_l[l]) - 1) if len(xs_l[l]) > 1 else 0
        j = k - 1 if abs(xs_l[l][k - 1] - x) < abs(xs_l[l][min(k, len(xs_l[l]) - 1)] - x) else min(k, len(xs_l[l]) - 1)
        if abs(xs_l[l][j] - x) > 1.5 * p: return -1
        return T[ord_l[l][j]]

    lab = np.zeros(len(xp), int); runlen = np.zeros(len(xp), int)
    for i in range(len(xp)):
        if T[i] == -1: lab[i] = -1; continue
        if T[i] == 0:
            # ESF: this k layer sits between two h layers
            l, x = lay[i], xp[i]
            if Tat(l - 1, x) == 1 and Tat(l + 1, x) == 1 and Tat(l - 2, x) != 1 and Tat(l + 2, x) != 1:
                lab[i] = 0  # the middle layer itself stays bulk-coloured; ESF marks the two h layers
            continue
        l, x = lay[i], xp[i]
        up = 0
        while Tat(l + up + 1, x) == 1: up += 1
        dn = 0
        while Tat(l - dn - 1, x) == 1: dn += 1
        n_run = up + dn + 1; runlen[i] = n_run
        if n_run == 1:
            # ESF only if the partner h two layers away is ALSO an isolated h (h k h, flanked by k)
            esf = (Tat(l - 1, x) == 0 and Tat(l - 2, x) == 1 and Tat(l - 3, x) != 1) or \
                  (Tat(l + 1, x) == 0 and Tat(l + 2, x) == 1 and Tat(l + 3, x) != 1)
            lab[i] = 3 if esf else 1
        elif n_run == 2: lab[i] = 2
        else: lab[i] = 4
    # extent filter: a planar defect must span several atoms of its own layer, else undetermined
    for k in (1, 2, 3, 4):
        for l in range(nl):
            idx = ord_l[l]
            if len(idx) == 0: continue
            m = (lab[idx] == k)
            if not m.any(): continue
            xs_k = xp[idx][m]
            for j in idx[m]:
                if (np.abs(xs_k - xp[j]) < extent_p * p).sum() < min_len:
                    lab[j] = -1
    # gap fill: an undetermined atom with the SAME defect label on both sides in its layer (<= 3 p) takes it
    for l in range(nl):
        idx = ord_l[l]
        if len(idx) < 3: continue
        for pos, j in enumerate(idx):
            if lab[j] != -1: continue
            left = [lab[q] for q in idx[:pos][::-1] if xp[j] - xp[q] <= gap_p * p and lab[q] > 0]
            right = [lab[q] for q in idx[pos + 1:] if xp[q] - xp[j] <= gap_p * p and lab[q] > 0]
            if left and right and left[0] == right[0]: lab[j] = left[0]
    return dict(xy=xy, L=L, p=p, T=T, label=lab, runlen=runlen, n_layers=nl, pxnm=float(pxnm))


def planes_from_arrays(xp, yp, lay, lab, pxnm, min_atoms=12):
    """Planar defects from per-atom layer index, label and layer-aligned coordinates (px).
    Contiguous layers with the same label form one plane. An extrinsic fault (h-k-h) is two h layers
    2 layers apart: they are merged into ONE plane so spacings are between faults, not inside a fault."""
    out = []
    # in-row period (px), as layer_period: needed to decide which layers of a plane lie at the same lateral position
    ps = [np.median(np.diff(np.sort(xp[lay == l]))) for l in np.unique(lay) if (lay == l).sum() > 5]
    p = float(np.median(ps)) if ps else 1.0
    for k in (1, 2, 3, 4):
        layers = sorted(int(l) for l in np.unique(lay[lab == k]) if ((lab == k) & (lay == l)).sum() >= min_atoms)
        grp = []
        for l in layers:
            if grp and l == grp[-1][-1] + 1: grp[-1].append(l)
            else: grp.append([l])
        for g in grp:
            m = (lab == k) & np.isin(lay, g)
            # n_h = hexagonal layers stacked at the SAME lateral position (median over the plane's columns of the number
            # of its layers with a column within 1.5 p). A boundary that steps by one layer along the image touches two
            # layers but is one h layer everywhere: n_h = 1, not 2 (else the parity rule would call a stepped CTB a fault).
            if len(g) > 1:
                xs = {l: np.sort(xp[m & (lay == l)]) for l in g}; idx = np.where(m)[0]
                cnt = [sum(1 for l in g if len(xs[l]) and np.min(np.abs(xs[l] - xp[i])) <= 1.5 * p) for i in idx]
                n_h = int(round(float(np.median(cnt))))
            else: n_h = 1
            out.append(dict(type=NAMES[k], code=k, layers=(g[0], g[-1]), n_layers=len(g), n_h=n_h, n_atoms=int(m.sum()),
                            x0_nm=float(xp[m].min() / pxnm), x1_nm=float(xp[m].max() / pxnm), y_nm=float(yp[m].mean() / pxnm)))
    esf = sorted([d for d in out if d["code"] == 3], key=lambda d: d["y_nm"])
    rest = [d for d in out if d["code"] != 3]; i = 0
    while i < len(esf):
        d = esf[i]
        if i + 1 < len(esf) and (esf[i + 1]["layers"][0] - d["layers"][1]) <= 2:
            e = esf[i + 1]
            rest.append(dict(type=d["type"], code=3, layers=(d["layers"][0], e["layers"][1]), n_layers=e["layers"][1] - d["layers"][0] + 1, n_h=d["n_h"] + e["n_h"],
                             n_atoms=d["n_atoms"] + e["n_atoms"], x0_nm=min(d["x0_nm"], e["x0_nm"]), x1_nm=max(d["x1_nm"], e["x1_nm"]),
                             y_nm=(d["y_nm"] + e["y_nm"]) / 2))
            i += 2
        else:
            rest.append(d); i += 1
    return sorted(rest, key=lambda d: d["y_nm"])


def twin_spacings(planes, lay, lab, xp, pxnm, max_k_gap=1, undet_frac=0.5):
    """Twin spacing from the HANDEDNESS of the stacking (A->B->C vs A->C->B), not from CTB labels.

    Physical rules (FCC <110>, every hexagonal layer reverses the stacking direction once):
      1. Hexagonal layers that touch or are separated by <= max_k_gap cubic layer form ONE defect
         (so h-k-h is one extrinsic fault, not two boundaries).
      2. A defect with an ODD number of hexagonal layers flips the handedness -> twin boundary
         (1 = CTB, 3, 5 ... = thick twin boundary). An EVEN number (ISF, ESF, even MSF) is a fault: no flip.
      3./4. A twin spacing is the distance between CONSECUTIVE twin boundaries. Two CTBs with only even
         defects between them give one spacing (faults inside are allowed); any odd defect between them
         is itself a twin boundary and splits the distance.
      5. A defect touching a CTB is merged with it; the parity of the total decides. If the group has one odd
         member, the boundary is placed at that member (the even faults next to it do not flip anything).
      6. Faults do not shorten the spacing: centre-to-centre distance including faulted layers.
      7. If a layer between two boundaries is mostly undetermined (> undet_frac in the shared x range)
         the parity is unknown: the spacing is flagged uncertain and left out of the statistics.
      8. Defects are merged only if they overlap laterally (same x range).
    planes: from planes_from_arrays/defect_planes (each needs layers, n_h, y_nm, x0_nm, x1_nm, type; optional id)."""
    P = sorted(planes, key=lambda p: p["layers"][0])
    groups = []
    for p in P:
        nh = int(p.get("n_h", p.get("n_layers", 1)))
        if groups:
            g = groups[-1]
            gap = p["layers"][0] - g["l1"] - 1
            overlap = min(g["x1"], p["x1_nm"]) - max(g["x0"], p["x0_nm"])
            if gap <= max_k_gap and overlap > 0:
                g["members"].append(p); g["l1"] = max(g["l1"], p["layers"][1]); g["h"] += nh
                g["x0"] = min(g["x0"], p["x0_nm"]); g["x1"] = max(g["x1"], p["x1_nm"])
                g["yw"] += p["y_nm"] * nh; g["lw"] += (p["layers"][0] + p["layers"][1]) / 2 * nh
                continue
        groups.append(dict(members=[p], l0=p["layers"][0], l1=p["layers"][1], h=nh, x0=p["x0_nm"], x1=p["x1_nm"],
                           yw=p["y_nm"] * nh, lw=(p["layers"][0] + p["layers"][1]) / 2 * nh))
    out = []
    for g in groups:
        y = g["yw"] / g["h"]; lc = g["lw"] / g["h"]; flips = g["h"] % 2 == 1
        names = [m["type"] for m in g["members"]]
        odd = [m for m in g["members"] if int(m.get("n_h", m.get("n_layers", 1))) % 2 == 1]
        if flips and len(odd) == 1:
            # the flip comes from the single odd member (even faults never flip): place the boundary there
            o = odd[0]; y = o["y_nm"]; lc = (o["layers"][0] + o["layers"][1]) / 2
            base = "CTB" if o["code"] == 1 else "thick twin boundary (%d hexagonal layers: %s)" % (int(o.get("n_h", o["n_layers"])), o["type"])
            adj = [m["type"] for m in g["members"] if m is not o]
            kind = base if not adj else base + " with adjacent " + " + ".join(adj)
        elif flips: kind = "thick twin boundary (%d hexagonal layers: %s)" % (g["h"], " + ".join(names))
        else: kind = "fault, no handedness change (%d hexagonal layers: %s)" % (g["h"], " + ".join(names))
        out.append(dict(flips=flips, n_h=g["h"], kind=kind, layers=(g["l0"], g["l1"]), layer_c=lc, y_nm=y,
                        x0_nm=g["x0"], x1_nm=g["x1"], ids=[m.get("id") for m in g["members"]], types=names))
    B = [g for g in out if g["flips"]]
    sp = []
    for a, b in zip(B, B[1:]):
        inside = [g for g in out if not g["flips"] and g["layers"][0] > a["layers"][1] and g["layers"][1] < b["layers"][0]]
        lo, hi = max(a["x0_nm"], b["x0_nm"]) * pxnm, min(a["x1_nm"], b["x1_nm"]) * pxnm
        worst = 0.0; uncertain = hi <= lo
        if not uncertain:
            for l in range(a["layers"][1] + 1, b["layers"][0]):
                m = (lay == l) & (xp >= lo) & (xp <= hi)
                if m.sum() >= 3:
                    f = float(np.mean(lab[m] == -1)); worst = max(worst, f)
            uncertain = worst > undet_frac
        sp.append(dict(a=a, b=b, nm=b["y_nm"] - a["y_nm"], layers=b["layer_c"] - a["layer_c"], faults_inside=inside,
                       uncertain=bool(uncertain), worst_undetermined=worst, no_overlap=hi <= lo))
    ctb_not_boundary = [g for g in out if not g["flips"] and any(t == NAMES[1] for t in g["types"])]
    return dict(groups=out, boundaries=B, spacings=sp, ctb_not_boundary=ctb_not_boundary)


def layer_spacing_check(r, pxnm, a_nm, tol=0.08):
    """Measured {111} layer spacing (row period of the stacking analysis) against a/sqrt(3). A deviation above tol
    (same 8 % as the lattice-fringe check of the zone step) means a wrong scale or material, or an image distorted by
    drift along the layer normal; the stacking labels may then be wrong. Warning only: nothing is changed."""
    if not a_nm or not pxnm: return None
    d = float(r["L"]["d"]) / float(pxnm); dexp = float(a_nm) / np.sqrt(3.0); dev = d / dexp - 1.0
    return dict(d_nm=round(d, 4), expected_nm=round(dexp, 4), deviation_pct=round(100 * dev, 1), warning=bool(abs(dev) > tol))


def defect_planes(r, min_atoms=12):
    """Group labelled atoms into planar defects (see planes_from_arrays)."""
    return planes_from_arrays(r["L"]["xp"], r["L"]["yp"], r["L"]["layer"], r["label"], r["pxnm"], min_atoms)


if __name__ == "__main__":
    import sys, csv
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "data/out/stacking"; out.mkdir(parents=True, exist_ok=True)
    for n in sys.argv[1:] or ["img1", "img2", "img3", "img4", "img5", "img6"]:
        r = analyze(n); planes = defect_planes(r)
        c = {k: int((r["label"] == k).sum()) for k in NAMES}
        print(n, "layers", r["n_layers"], {NAMES[k]: v for k, v in c.items()})
        a = r["atoms"]
        np.savetxt(out / f"{n}_atoms_labelled.csv", np.c_[a[:, :4], r["L"]["layer"], r["label"]], delimiter=",",
                   header="x_px,y_px,x_nm,y_nm,layer,label", comments="", fmt="%.3f")
        with open(out / f"{n}_defects.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "type", "layers", "n_atoms", "x_from_nm", "x_to_nm", "y_nm", "gap_to_previous_nm"])
            prev = None
            for i, d in enumerate(planes, 1):
                gap = "" if prev is None else f"{d['y_nm'] - prev:.2f}"
                w.writerow([i, d["type"], f"{d['layers'][0]}-{d['layers'][1]}", d["n_atoms"], f"{d['x0_nm']:.1f}", f"{d['x1_nm']:.1f}", f"{d['y_nm']:.2f}", gap])
                prev = d["y_nm"]
