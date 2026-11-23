# Step-by-step method figure (the counterpart of Britton et al. 2024, Figs. 1-5, for TEM-AtomTrace).
# Every panel is drawn from the real outputs of the released code on one image (default: R3, own Ni50Cr29Fe21 film, <110>):
#   (a) step 0  input + calibration      (b) steps 1-2  detected + recovered columns
#   (c) step 5  {111} layers              (d) step 5  sign of the lateral shift between neighboring layers
#   (e) step 5  cubic (k) / hexagonal (h) layers + stacking letters
#   (f) step 5  defect type from the run of h layers (no spacing labels: user, 2026-11-06)
# Output: paper/figures/fig_method.png (+ .pdf).   Usage: python3 paper/figures/make_fig_method.py [case_id]
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; APP = ROOT
sys.path.insert(0, str(APP)); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent)); import journal_style as js; js.setup()   # journal size, fonts, 500 dpi
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
import pipeline as P
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, auto_knobs, twin_spacings, interface_field, smooth_sign
from layers import shifts_to_next

CID = sys.argv[1] if len(sys.argv) > 1 else "R3"
DEF_COL = {0: "#5b8bd9", 1: "#ff3030", 2: "#ffd21f", 3: "#ff8c1a", 4: "#d050ff", -1: "#6b7280"}
DEF_NAME = {1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF"}
H_COL, K_COL, PLUS, MINUS = "#ff3030", "#5b8bd9", "#00d26a", "#ff4fd8"

c = {q["id"]: q for q in json.load(open(APP / "validation_images/cases.json"))}[CID]
if not (APP / "validation_images" / c["file"]).is_file():
    sys.exit(f"Fig. 2 uses test case {CID} (as-sputtered Ni50Cr29Fe21), which is released after publication of the related study.")
px = float(c["pxnm"]); mb = int(bool(c.get("mask_bar")))
s = P.Session((APP / "validation_images" / c["file"]).read_bytes(), CID); g = s.gray; H, W = g.shape
lo, hi = np.percentile(g, [0.5, 99.5]); gi = np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)
d = s.detect({"mask_bar": mb}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": mb})
base, rec = rc["base_kept"], rc["recovered"]; xy = np.vstack([base, rec])
th = pick_layer_angle(xy, px)["theta"]; tk = auto_knobs(xy, th, 3)
st = analyze_array(xy, px, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th)
pl = defect_planes(st, min_atoms=tk["min_plane_atoms"]); Lr = st["L"]; lay, xp = Lr["layer"], Lr["xp"]; p = st["p"]
tw = twin_spacings(pl, lay, st["label"], xp, px); lab = st["label"]; T = st["T"]
sh = shifts_to_next(Lr, p)
print(f"{CID}: {len(base)} detected + {len(rec)} recovered, theta {th:.1f} deg, p {p:.1f} px, d {Lr['d']:.1f} px, "
      f"{st['n_layers']} layers, {len(pl)} defect planes")

# ---- zoom windows (in image pixels), picked around the defect planes
by_l = {l: np.where(lay == l)[0] for l in range(st["n_layers"])}
def layer_y(l, x0, x1):
    i = by_l.get(l, []); i = [j for j in i if x0 <= xy[j, 0] <= x1]
    return float(np.median(xy[i, 1])) if len(i) else np.nan
order = sorted(pl, key=lambda q: q["layers"][0])
first = order[0]["layers"][0] if order else st["n_layers"] // 2
cx = W / 2
l0d = max(1, first - 2); l1d = l0d + 11                                       # ~12 layers
ZDy = (layer_y(l0d, cx - 5.5 * p, cx + 5.5 * p) - 0.6 * Lr["d"], layer_y(l1d, cx - 5.5 * p, cx + 5.5 * p) + 0.6 * Lr["d"])
ZDy = (ZDy[0], ZDy[1] + 1.6 * Lr["d"])                                         # extra strip at the bottom for the scale bar
ZD = (cx - (ZDy[1] - ZDy[0]) / 2, cx + (ZDy[1] - ZDy[0]) / 2)                  # (b), (d), (e): square window
l1f = min(st["n_layers"] - 2, l0d + 40)
ZF = (cx - 0.5 * (layer_y(l1f, cx - 9 * p, cx + 9 * p) - layer_y(l0d, cx - 9 * p, cx + 9 * p)) - 0.6 * Lr["d"], 0)
ZFy = (layer_y(l0d, cx - 9 * p, cx + 9 * p) - 0.6 * Lr["d"], layer_y(l1f, cx - 9 * p, cx + 9 * p) + 0.6 * Lr["d"])
hw = (ZFy[1] - ZFy[0]) / 2; ZF = (cx - hw, cx + hw)
ZC = ZF; ZCy = ZFy

def inwin(a, X, Y, e=0.0): return (a[:, 0] >= X[0] + e) & (a[:, 0] <= X[1] - e) & (a[:, 1] >= Y[0] + e) & (a[:, 1] <= Y[1] - e)
EDGE = 0.32 * p                                                                 # ring radius in px: no ring cut by the frame
def show(ax, X=None, Y=None):
    js.image_panel(ax, gi, X, Y)
def tag(ax, t, sub):
    js.panel(ax, t, sub)
def sbar(ax, X, Y, nm, alpha=1.0):
    js.scalebar(ax, nm, px, alpha=alpha)

PW = (js.WMM - 10) / 3; K2 = (PW / 60) ** 2                                      # panel width (60 mm at 190 mm wide)
fig = plt.figure(figsize=(js.W2, (27 + 2 * PW) * js.MM))                        # six equal square panels on a grid
axs = js.grid_axes(fig, 2, 3, PW, PW, 1.0, 6.0, 4.0, 11.5)

# (a) input + calibration
ax = axs[0]; show(ax); tag(ax, "a", "Step 0: image and scale")
js.note(ax, f"{px:g} px/nm\n{{111}} spacing {Lr['d'] / px:.3f} nm\nexpected {float(c['material']) / np.sqrt(3):.3f} nm\nfor $a$ = {c['material']} nm")
ax.add_patch(Rectangle((ZF[0], ZFy[0]), ZF[1] - ZF[0], ZFy[1] - ZFy[0], fill=False, ec="#ffd21f", lw=1.0))
bb = s.bar(1.0)
if bb:                                                                          # burned-in scale bar + label of the micrograph
    x0b, yb, x1b = bb["bbox"]; js.black_box(ax, 0, max(0, yb - 120), min(W, x1b + 25), min(H, yb + 20))
js.scalebar(ax, 2, px, cover=(min(W, x1b + 25), max(0, yb - 120)) if bb else None)

# (b) detected + recovered (zoom)
ax = axs[1]; X, Y = ZD, ZDy; show(ax, X, Y); tag(ax, "b", "Steps 1 and 2: atomic columns")
m = inwin(base, X, Y, EDGE); ax.scatter(base[m, 0], base[m, 1], s=34 * K2, facecolors="none", edgecolors="#ff3030", lw=1.1)
m = inwin(rec, X, Y, EDGE); ax.scatter(rec[m, 0], rec[m, 1], s=34 * K2, facecolors="none", edgecolors="#00e5ff", lw=1.3)
sbar(ax, X, Y, 0.5, 0.65)
js.key_below(ax, [js.ring("#ff3030", "detected (step 1)"), js.ring("#00e5ff", "recovered (step 2)")])

# (c) {111} layers along the picked angle
ax = axs[2]; X, Y = ZC, ZCy; show(ax, X, Y); tag(ax, "c", "Step 5: edge-on {111} layers")
for l, idx in by_l.items():
    idx = idx[np.argsort(xy[idx, 0])]; idx = idx[(xy[idx, 0] > X[0] - p) & (xy[idx, 0] < X[1] + p)]
    if len(idx) < 2 or not (Y[0] - p < np.median(xy[idx, 1]) < Y[1] + p): continue
    ax.plot(xy[idx, 0], xy[idx, 1], "-", c="#ffd21f" if l % 2 else "#00e5ff", lw=0.9, alpha=0.9)
ins = 0.012 * (ZCy[1] - ZCy[0])                                                  # keep the top edge inside the frame
for ec, lw, ls in (("black", 2.0, "-"), ("white", 1.0, "--")):
    ax.add_patch(Rectangle((ZD[0], ZDy[0] + ins), ZD[1] - ZD[0], ZDy[1] - ZDy[0] - ins, fill=False, ec=ec, lw=lw, ls=ls))
sbar(ax, X, Y, 1)

# (d) shift sign layer l -> l+1
ax = axs[3]; X, Y = ZD, ZDy; show(ax, X, Y); tag(ax, "d", "Step 5: shift to the next layer")
F = interface_field(Lr, p, min_abs=tk["min_abs"])                              # sign field the program uses (averaged over 2.5 p)
ARR = {}; QUAL = []
for i in np.where(inwin(xy, X, Y))[0]:
    l = lay[i]; nb = by_l.get(l + 1, [])
    if len(nb) == 0 or l >= len(F) or l < 0: continue
    m_ = smooth_sign(F[l], xp[i], 2.5 * p)
    if abs(m_) < 0.35: continue                                                  # below conf: undetermined, no arrow
    if np.isnan(sh[i]) or abs(sh[i]) < tk["min_abs"]: QUAL.append((i, m_)); continue   # own offset ambiguous: typical arrow
    j = nb[np.argmin(np.abs(xp[nb] - (xp[i] + sh[i] * p)))]
    L0 = np.hypot(p / 3, Lr["d"]); Lij = np.hypot(*(xy[j] - xy[i]))
    QUAL.append((i, m_))                                                         # column with a confident layer sign
    if not (0.75 * L0 < Lij < 1.25 * L0) or abs(xp[j] - (xp[i] + sh[i] * p)) > 0.2 * p: continue   # no clean partner
    if np.sign(sh[i]) != np.sign(m_): continue                                   # local shift against the layer's sign
    err = abs(xp[j] - (xp[i] + sh[i] * p))
    if j not in ARR or err < ARR[j][0]: ARR[j] = (err, i, m_)                    # one arrow per target column
drawn = {i: (j, m_) for j, (err, i, m_) in ARR.items()}
vec = {s_: np.median([xy[j] - xy[i] for i, (j, m_) in drawn.items() if np.sign(m_) == s_], axis=0)
       for s_ in (1, -1) if any(np.sign(m_) == s_ for _, m_ in drawn.values())}
seen_i = set()
for i, m_ in QUAL:                                                               # every confident column gets one arrow
    if i in seen_i: continue
    seen_i.add(i); s_ = np.sign(m_)
    if s_ not in vec: continue
    v0 = vec[s_]; end = xy[drawn[i][0]] if i in drawn else xy[i] + v0
    v = end - xy[i]; cosang = v @ v0 / (np.hypot(*v) * np.hypot(*v0) + 1e-9)
    if abs(np.hypot(*v) / np.hypot(*v0) - 1) > 0.2 or cosang < np.cos(np.radians(15)):
        end = xy[i] + v0                                                         # outlier (wrong partner): typical shift instead
    ax.add_patch(FancyArrowPatch(xy[i], end, arrowstyle="-|>", mutation_scale=7, lw=1.0, color=PLUS if m_ > 0 else MINUS,
                                 shrinkA=2, shrinkB=3))
sbar(ax, X, Y, 0.5, 0.65)
js.key_below(ax, [js.arrow(PLUS, "shift +$p$/3"), js.arrow(MINUS, "shift −$p$/3")])

# (e) h / k per atom + stacking letters
ax = axs[4]; X, Y = ZD, ZDy; show(ax, X, Y); tag(ax, "e", "Step 5: layer type ($h$ or $k$)")
m = inwin(xy, X, Y, 0.25 * p)
m &= xy[:, 0] < X[1] - 0.09 * (X[1] - X[0])                                 # keep a strip free for the letters
for v, col in ((0, K_COL), (1, H_COL), (-1, "#9e9e9e")):
    q = m & (T == v); ax.scatter(xy[q, 0], xy[q, 1], s=26 * K2, c=col, edgecolors="white", lw=0.4)
xc = float(np.median(xp[m])); letters = "ABC"; cur = 0
for l in range(l0d, l1d + 4):
    y = layer_y(l, *X)
    if np.isnan(y) or y > Y[1] - 0.45 * Lr["d"]: continue
    tl = T[by_l[l]][np.argmin(np.abs(xp[by_l[l]] - xc))] if len(by_l[l]) else -1
    ax.text(X[1] - 0.02 * (X[1] - X[0]), y, letters[cur % 3], color="white", fontsize=7,
            ha="right", va="center", fontweight="bold", bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.55))
    if l < len(F): cur += 1 if smooth_sign(F[l], xc, 2.5 * p) > 0 else -1
sbar(ax, X, Y, 0.5, 0.65)
js.key_below(ax, [js.dot(K_COL, "cubic ($k$)"), js.dot(H_COL, "hexagonal ($h$)")] + ([js.dot("#9e9e9e", "undetermined")] if (m & (T == -1)).any() else []))

# (f) defect types
ax = axs[5]; X, Y = ZF, ZFy; show(ax, X, Y); tag(ax, "f", "Step 5: defect type")
m = inwin(xy, X, Y)
for k in (0, -1, 4, 2, 3, 1):
    q = m & (lab == k); ax.scatter(xy[q, 0], xy[q, 1], s=(7 if k == 0 else 11) * K2, c=DEF_COL[k], lw=0)
seen = [0] + sorted({int(k) for k in np.unique(lab[m]) if k > 0}) + ([-1] if (m & (lab == -1)).any() else [])
sbar(ax, X, Y, 1)
js.key_below(ax, [js.dot(js.DEF_COL[k], js.DEF_NAME[k] if k else "cubic ($k$)") for k in seen], ncol=3)
out = Path(__file__).resolve().parent / "fig_method"
js.save(fig, out.name, 2)
print("spacings in zoom:", [round(q["nm"], 2) for q in tw["spacings"]], "->", out.with_suffix(".png"))
