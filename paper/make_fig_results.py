# Figs. 4 to 6 of the article, drawn from the released code on the tutorial cases (same calls as the GUI; atoms from the case's
# _atoms.csv when it has one, as the GUI loads them, otherwise detect + recover with default knobs).
#   fig_boundaries.png : (a) S1 CTB, (b) S2 ITB, (c) M1 MD Sigma3{112}: columns colored by local orientation, fitted
#                        boundary line, type, angle, planes, misorientation; (d, e) S5 edge dislocation: FS/RH circuit on
#                        the image and on the perfect reference (Q->M = b); (f) S11 ISF ending inside the crystal: step-5
#                        labels and the Shockley partial found at its end
#   fig_published.png  : four published panels (K5b, W2d, G2c, Y5a): input and step-5 result
#   fig_films.png      : sputtered alloy R4: image, step-5 defect types + twin spacings, defect inventory of five images, twin-spacing histogram
# Usage: python3 paper/figures/make_fig_results.py
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; APP = ROOT; CASES = APP / "validation_images"
sys.path.insert(0, str(APP)); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); import journal_style as js; js.setup()   # journal size, fonts, 500 dpi
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import pipeline as P, lattice3 as L
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, auto_knobs, twin_spacings
OUT = Path(__file__).resolve().parent
cases = {c["id"]: c for c in json.load(open(CASES / "cases.json"))}
DEF_COL = {0: "#5b8bd9", 1: "#ff3030", 2: "#ffd21f", 3: "#ff8c1a", 4: "#d050ff", -1: "#6b7280"}
DEF_NAME = {1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF", -1: "undetermined"}

def load(cid):
    c = cases[cid]; f = CASES / c["file"]; s = P.Session(f.read_bytes(), cid); csv = f.with_name(f.stem + "_atoms.csv")
    if csv.exists(): xy = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=(0, 1))
    else:
        mb = int(bool(c.get("mask_bar"))); d = s.detect({"mask_bar": mb}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": mb})
        xy = np.vstack([rc["base_kept"], rc["recovered"]])
    g = s.gray; lo, hi = np.percentile(g, [0.5, 99.5]); return c, np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1), xy, float(c["pxnm"])

def step5(xy, px):
    th = pick_layer_angle(xy, px)["theta"]; tk = auto_knobs(xy, th, 3)
    st = analyze_array(xy, px, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th)
    pl = defect_planes(st, min_atoms=tk["min_plane_atoms"]); tw = twin_spacings(pl, st["L"]["layer"], st["label"], st["L"]["xp"], px)
    return st, pl, tw

def tag(ax, t, sub, fs=None):
    js.panel(ax, t, sub)

def scale(ax, cid, gi, px, nm):
    """Source labels/bars under black boxes, then the figure's own scale bar (journal_style)."""
    js.scalebar(ax, nm, px, cover=js.source_cover(ax, cid, gi.shape))

note = js.note

def short(cls):
    for k, v in (("incoherent twin", "ITB"), ("coherent twin", "CTB"), ("translation", "translation"), ("Sigma3 candidate", "translation")):
        if k in cls: return v
    return cls.split(" (")[0]

# ======================= Fig. 4: boundaries and dislocations with known geometry (six equal square panels)
PW = (js.WMM - 10) / 3; K = PW / 60                                              # panel width (60 mm at 190 mm wide)
fig = plt.figure(figsize=(js.W2, (26 + 3.5 * js.INCH + 8.0 + 2 * PW) * js.MM)); axs = js.grid_axes(fig, 2, 3, PW, PW, 1.0, 6.0, 4.0, 12.0)
for ax, cid, t, sub in ((axs[0], "S1", "a", "Synthetic CTB, ⟨110⟩"), (axs[1], "S2", "b", "Synthetic ITB, ⟨110⟩"), (axs[2], "M1", "c", "Atomistic Al Σ3{112}, ⟨110⟩")):
    c, gi, xy, px = load(cid); r = L.analyze_lattice(xy, px, c["zone"], float(c["material"]))
    js.image_panel(ax, gi)
    th = np.asarray(r["theta"], float); ok = np.isfinite(th)
    ax.scatter(xy[ok, 0], xy[ok, 1], s=3.0 * K ** 2, c=th[ok] % 180, cmap="twilight", vmin=0, vmax=180, lw=0)
    for b in r["boundaries"]:
        ax.plot([b["p0"][0], b["p1"][0]], [b["p0"][1], b["p1"][1]], "-", c="#ff3030" if short(b["cls"]) == "CTB" else "#ff40ff", lw=1.5)
    b = max(r["boundaries"], key=lambda q: q["length_px"])
    pn = lambda s: s.replace("{211}", "{112}")                                    # same family; the paper writes {112}
    note(ax, f"{short(b['cls'])} {b['phi']:.1f}°, Δθ {b['misorientation']:.1f}°\n{pn(b['plane_left'])} | {pn(b['plane_right'])}, scatter {b['fit_rms_L1']:.2f} $L_1$", alpha=1.0)
    js.scalebar(ax, 2, px)
    kind = short(b["cls"])
    hh, ee = np.histogram(th[ok] % 180, bins=90, range=(0, 180)); i1 = int(np.argmax(hh))
    hh2 = hh.copy(); hh2[[(i1 + d) % 90 for d in range(-10, 11)]] = 0; i2 = int(np.argmax(hh2))
    cm = plt.get_cmap("twilight"); dom = [cm(((ee[i] + 1) % 180) / 180) for i in sorted((i1, i2))]
    js.key_below(ax, [js.line("#ff3030" if kind == "CTB" else "#ff40ff", f"fitted {kind}", lw=1.5),
                      js.dot(dom[0], "domain 1"), js.dot(dom[1], "domain 2")], columnspacing=0.8)
    tag(ax, t, sub); print(cid, short(b["cls"]), b["phi"], b["misorientation"], b["plane_left"], b["plane_right"], b["fit_rms_L1"])
# (d, e) S5 circuit
c, gi, xy, px = load("S5"); r = L.analyze_lattice(xy, px, c["zone"], float(c["material"]))
q = next(d for d in r["dislocations"] if d.get("circuit")); ci = q["circuit"]; p = np.array(ci["path"]); cr = np.array(ci["corners"])
ax = axs[3]
pad = 0.9 * np.ptp(p, 0).max(); cx, cy = p.mean(0); X, Y = (cx - pad, cx + pad), (cy - pad, cy + pad)
js.image_panel(ax, gi, X, Y); ax.scatter(xy[:, 0], xy[:, 1], s=6 * K ** 2, c="#4cc9f0", lw=0)
ax.plot(p[:, 0], p[:, 1], "-", c="white", lw=1.5); ax.plot(p[:, 0], p[:, 1], "o", c="white", ms=2.5 * K)
for k, (x, y) in zip("MNOP", cr): ax.text(x, y, f" {k}", color="white", fontsize=8, fontweight="bold", va="bottom")
ax.plot(q["x"], q["y"], "s", ms=9 * K, mfc="none", mec="#7CFF4D", mew=1.5)
js.scalebar(ax, 0.5, px); tag(ax, "d", "FS/RH circuit, ⟨110⟩")
js.key_below(ax, [js.dot("#4cc9f0", "column"), js.square("#7CFF4D", "dislocation core")])
ax = axs[4]; ref = np.array(ci["ref_path"]); Bm = np.array(ci["ref_basis"]).T
g = np.arange(-4, max(ci["n_legs"]) + 5); G = np.array([[i, j] for i in g for j in g], float) @ Bm.T
lo, hi = ref.min(0) - 1.5 * np.abs(Bm).max(), ref.max(0) + 1.5 * np.abs(Bm).max()
ax.scatter(G[:, 0], G[:, 1], s=9 * K ** 2, c="0.6"); ax.plot(ref[:, 0], ref[:, 1], "k-", lw=1.4)
for k, i in zip("MNOP", ci["corner_idx"]): ax.text(*ref[i], f" {k}", fontsize=8, fontweight="bold", va="bottom")
Q = ref[-1]; ax.text(Q[0], Q[1], "Q ", fontsize=8, fontweight="bold", color="#e63946", va="bottom", ha="right")
ax.annotate("", xy=ref[0], xytext=Q, arrowprops=dict(arrowstyle="-|>", color="#e63946", lw=1.5, mutation_scale=14))
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([])
ax.text(0.5, -0.025, f"$\\mathbf{{b}}$ = Q→M, |$\\mathbf{{b}}$| = {q['b_mag_nm']:.3f} nm (built in: 0.219 nm)\n" + ("same $\\mathbf{b}$ as loop search" if ci["matches_detection"] else "differs from loop search"),
        transform=ax.transAxes, ha="center", va="top", fontsize=7)
tag(ax, "e", "Same steps, perfect lattice, ⟨110⟩")
js.key_below(ax, [js.dot("0.6", "perfect lattice"), js.line("black", "circuit"), js.arrow("#e63946", "closure failure = $\\mathbf{b}$")], gap_mm=8.4, ncol=2 if js.INCH else None)
print("S5", q["b_lattice"], q["b_mag_nm"], ci["b_lattice"], ci["matches_detection"])
# (f) S11 ISF end + Shockley partial (square window around the partial)
c, gi, xy, px = load("S11"); st, pl, tw = step5(xy, px); lab = np.asarray(st["label"])
pts, skipped = L.sf_partials(st["L"]["xp"], st["L"]["yp"], st["L"]["layer"], st["label"], st["p"], st["L"]["theta"], px)
ax = axs[5]; Hs, Ws = gi.shape; sp = pts[0]; hw = min(0.28 * Ws, Hs / 2)
zx = float(np.clip(sp["x"], hw, Ws - hw)); zy = float(np.clip(sp["y"], hw, Hs - hw))
js.image_panel(ax, gi, (zx - hw, zx + hw), (zy - hw, zy + hw))
for k in (0, -1, 2):
    m = lab == k; ax.scatter(xy[m, 0], xy[m, 1], s=(6 if k == 0 else 9) * K ** 2, c=DEF_COL[k], lw=0)
ax.plot(sp["x"], sp["y"], "s", ms=11 * K, mfc="none", mec="#7CFF4D", mew=1.6)
ax.text(0.5, -0.025, f"Shockley partial: jump {sp['registry_jump']:.3f}$p$ (≈ $p$/3)\nminimum length {sp['b_mag_nm']:.3f} nm ($p$/3 = 0.073 nm)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7)
js.scalebar(ax, 0.5, px)
print("S11", sp["registry_jump"], sp["b_mag_nm"], sp["x"] / px, sp["y"] / px)
tag(ax, "f", "ISF ending in the crystal, ⟨110⟩")
js.key_below(ax, [js.dot(DEF_COL[0], "cubic ($k$)"), js.dot(DEF_COL[2], "ISF"), js.dot(DEF_COL[-1], "undetermined"), js.square("#7CFF4D", "partial")], gap_mm=8.4, ncol=2 if js.INCH else None)
js.save(fig, "fig_boundaries", 4); plt.close(fig)

# ======================= Fig. 5: published images (eight equal square panels, one shared key)
PUB = [("K5b", "CoNi-base superalloy,\nsuperlattice ESF", 1), ("W2d", "Ni-base superalloy,\nsuperlattice ISF", 1), ("G2c", "Steel,\ntwin lamella", 2), ("Y5a", "AuCu nanowire,\ntwo stacking faults", 0.5)]
PW5 = (js.WMM - 2 - 3 * 3) / 4; K5 = PW5 / 44.75
fig = plt.figure(figsize=(js.W2, (31.0 + 2 * PW5) * js.MM)); A = js.grid_axes(fig, 2, 4, PW5, PW5, 1.0, 9.5, 3.0, 8.5)
axs = np.array(A).reshape(2, 4)
from collections import Counter
for k, (cid, sub, nm) in enumerate(PUB):
    c, gi, xy, px = load(cid); st, pl, tw = step5(xy, px); lab = np.asarray(st["label"]); H, W = gi.shape
    if W / H > 1.6:                                                                 # wide strip: square crop around the faults
        m = lab > 0; cx = float(np.median(xy[m, 0])) if m.any() else W / 2; X = (max(0, cx - H / 2), min(W, cx + H / 2)); Y = (0, H)
    else: X, Y = (0, W), (0, H)
    for row in (0, 1):
        ax = axs[row, k]; js.image_panel(ax, gi, X, Y); scale(ax, cid, gi, px, nm)
    ax = axs[1, k]
    for v in (0, -1, 4, 2, 3, 1):
        mm = lab == v; ax.scatter(xy[mm, 0], xy[mm, 1], s=(3 if v == 0 else 6) * K5 ** 2, c=DEF_COL[v], lw=0)
    ct = Counter(q["type"].replace("coherent twin boundary", "CTB").replace("intrinsic SF", "ISF").replace("extrinsic SF", "ESF") for q in pl)
    res = ", ".join(f"{v} × {t}" if v > 1 else t for t, v in ct.items())
    if tw["spacings"]: res += "; spacing " + " / ".join(f"{q['nm']:.2f}" for q in tw["spacings"]) + " nm"
    if not tw["spacings"] and len(pl) == 2:                                      # distance between the two plane centers
        ys = sorted(q["y_nm"] for q in pl); res += f", {ys[-1] - ys[0]:.2f} nm apart"
    if cid == "G2c" and len(tw["spacings"]) == 1:                               # two lines, so it does not run into (h)
        res = f"two CTBs,\ntwin spacing {tw['spacings'][0]['nm']:.2f} nm"
    if cid == "Y5a" and len(pl) == 2:                                           # the square crop shows one of the two ISFs
        res = f"ISF (one of two,\n{ys[-1] - ys[0]:.2f} nm apart)"
    axs[0, k].annotate(f"$\\bf{{({'abcd'[k]})}}$ " + sub, (0, 1), xycoords="axes fraction", xytext=(0, 3.0), textcoords="offset points",
                       fontsize=js.LABEL_PT, va="bottom", ha="left", multialignment="left", annotation_clip=False)
    js.panel(axs[1, k], "efgh"[k], "TEM-AtomTrace")
    axs[1, k].text(0.0, -0.025, "Result: " + res, transform=axs[1, k].transAxes, fontsize=7, va="top")
    print(cid, res)
js.key_figure(fig, [js.dot(DEF_COL[v], "cubic ($k$)" if v == 0 else js.DEF_NAME[v]) for v in (0, 1, 2, 3, -1)]
               + [js.line("#9e9e9e", "marker line of the original figure", lw=1.2)])
js.save(fig, "fig_published", 5); plt.close(fig)

# ======================= Fig. 6: defect inventory of the sputtered Ni50Cr29Fe21 alloy
# (a) image R4, (b) step-5 defect types with twin spacings, (c) defect inventory of the five images (GUI exports
# *_defects.csv and *_defect_spacings.txt in validation_images/NiCrFe_inventory, released with the images), (d) the certain twin spacings of the five images (handedness rules) with a log-normal fit
import csv as _csv, re as _re
from collections import Counter
from scipy import stats as _stats
if not (CASES / cases["R4"]["file"]).is_file() or not (CASES / "NiCrFe_inventory").is_dir():
    print("Fig. 6 uses the as-sputtered Ni50Cr29Fe21 images, which are released after publication of the related study; Fig. 6 skipped."); raise SystemExit(0)
c, gi, xy, px = load("R4"); st, pl, tw = step5(xy, px); lab = np.asarray(st["label"]); H, W = gi.shape
GD = CASES / "NiCrFe_inventory"                                             # *_defects.csv, *_defect_spacings.txt
inv = Counter(); nb = 0; v = []
for f in sorted(GD.glob("*_defects.csv")): inv += Counter(r["type"] for r in _csv.DictReader(open(f)))
for f in sorted(GD.glob("*_defect_spacings.txt")):
    t_ = f.read_text(); nb += int(_re.search(r"Twin boundaries \((\d+)\)", t_).group(1))
    v += [float(a) for a in _re.search(r"values \(nm, certain only\): ([^\n]*)", t_).group(1).split(",")]
v = np.array(v); mu, sg = np.log(v).mean(), np.log(v).std(ddof=1)
F6 = js.WMM / 190; P6 = 47 * F6                                                # 47 mm panels at 190 mm wide
fig = plt.figure(figsize=(js.W2, (19 + P6) * js.MM)); FW6, FH6 = js.W2 / js.MM, 19 + P6
a0, a1 = js.grid_axes(fig, 1, 2, P6, P6, 1.0, 6.0, 3.0, 0)                    # two equal square image panels
y6 = (FH6 - 6.0 - P6) / FH6                                                    # plots share the images' top and bottom
a2 = fig.add_axes([112 * F6 / FW6, y6, 26 * F6 / FW6, P6 / FH6]); a3 = fig.add_axes([153 * F6 / FW6, y6, 35.5 * F6 / FW6, P6 / FH6])
for ax in (a0, a1): js.image_panel(ax, gi)
for vv in (0, -1, 4, 2, 3, 1):
    mm = lab == vv; a1.scatter(xy[mm, 0], xy[mm, 1], s=(1.5 if vv == 0 else 3) * F6 ** 2, c=DEF_COL[vv], lw=0)
L_ = st["L"]
def ly(l):
    m = L_["layer"] == l; return float(np.median(xy[m, 1])) if m.any() else np.nan
for sp in tw["spacings"]:
    if sp["uncertain"]: continue
    ya, yb = ly(int(round(sp["a"]["layer_c"]))), ly(int(round(sp["b"]["layer_c"]))); xr = 0.9 * W
    tk_ = 0.022 * W                                                              # dimension line: two end ticks + one vertical line
    for lw_, c_ in ((1.5, "black"), (0.7, "white")):                             # white on a thin black outline, readable on any contrast
        a1.plot([xr, xr], [ya, yb], c=c_, lw=lw_, solid_capstyle="butt")
        for y_ in (ya, yb): a1.plot([xr - tk_, xr + tk_], [y_, y_], c=c_, lw=lw_, solid_capstyle="butt")
    a1.text(xr - 0.045 * W, (ya + yb) / 2, f"{sp['nm']:.2f}", color="white", fontsize=7, ha="right", va="center",
            bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.55))
import matplotlib._mathtext as _mt; _mt.SHRINK_FACTOR = 0.75                  # subscripts 6 pt at 8 pt (journal minimum)
js.panel(a0, "a", "Ni$_{50}$Cr$_{29}$Fe$_{21}$, 147 px/nm")
js.panel(a1, "b", "Defect types; twin spacings (nm)")
for ax_ in (a0, a1): scale(ax_, "R4", gi, px, 1)
js.key_below(a1, [js.dot(DEF_COL[0], "cubic ($k$)"), js.dot(DEF_COL[1], "CTB")])
# (c) inventory
names = [("CTB", "coherent twin boundary", 1), ("ISF", "intrinsic SF", 2), ("ESF", "extrinsic SF", 3), ("MSF", "multilayer SF", 4)]
cnt = [inv.get(full, 0) for _, full, _ in names]; yy = np.arange(len(names))[::-1]
a2.barh(yy, cnt, color=[DEF_COL[k] for *_, k in names], height=0.62, ec="white", lw=0.5)
for y_, n_ in zip(yy, cnt): a2.text(n_ + 0.8, y_, str(n_), va="center", fontsize=7)
a2.set_yticks(yy, [n for n, *_ in names]); a2.set_xlim(0, max(cnt) * 1.25); a2.set_xlabel("Planar defects (5 images)")
js.boxed(a2); a2.tick_params(axis="y", which="both", left=False, right=False)   # categories: no y ticks
js.panel(a2, "c", f"Inventory: {sum(cnt)} defects")
# (d) twin spacings
d111 = 0.357 / np.sqrt(3); bins = np.arange(0.5, 7.0, 2 * d111); wb = bins[1] - bins[0]
a3.hist(v, bins=bins, color="#5b8bd9", ec="white", lw=0.5, label=f"measured, n = {len(v)}")
xx = np.linspace(0.3, 7, 300)
a3.plot(xx, len(v) * wb * _stats.lognorm.pdf(xx, sg, scale=np.exp(mu)), c="#222", lw=1.0,
        label="log-normal fit\n(rejected at\nthe 5% level)")
a3.set_xlabel("Twin spacing (nm)"); a3.set_ylabel("Count"); js.boxed(a3)
js.key_plot(a3, handlelength=1.4, handletextpad=0.4)
js.panel(a3, "d", "Twin spacings"); a3.set_ylim(0, 18); a3.set_yticks([0, 5, 10, 15])
js.save(fig, "fig_films", 6); plt.close(fig)
print("inventory", dict(inv), "twin boundaries", nb, "spacings", len(v), round(np.median(v), 2), round(np.exp(mu), 2), round(sg, 2))
print("R4 spacings", [round(q["nm"], 2) for q in tw["spacings"]])
