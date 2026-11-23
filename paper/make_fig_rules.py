# Fig. 1 (workflow) and Fig. 3 (stacking rules) of the article.
#   fig_workflow.png : steps 0-6 of TEM-AtomTrace with input -> output of each step (counterpart of Britton 2024 Fig. 1)
#   fig_rules.png    : edge-on {111} stacks for perfect FCC, CTB, ISF, ESF and a 3-layer MSF; every column colored by
#                      the rule the program applies (k = shift sign kept, h = reversed), the shift sign of each interface,
#                      the defect type from the run of h layers and whether the twin variant flips (counterpart of their Fig. 3)
# Usage: python3 paper/figures/make_fig_rules.py
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import journal_style as js; js.setup()   # journal size, fonts (Arial; DejaVu only for ⟨ ⟩), 500 dpi
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = Path(__file__).resolve().parent
K_COL, H_COL = "#5b8bd9", "#ff3030"

# ---------------- workflow (single column, top-to-bottom flow; each step = small picture + title + one line)
import numpy as np
from matplotlib.patches import Rectangle, Circle
ACC, INK, GREY = "#c0392b", "#222222", "#555555"
BAND1, BAND2, EDGE1, EDGE2 = "#e8f0fb", "#fdf1e2", "#2c5a9e", "#a0521c"
steps = [("0", "Image and scale", "pixel size from the scale bar,\nchecked on the lattice"),
         ("1", "Detect columns", "sub-pixel column positions"),
         ("2", "Recover weak columns", "faint columns added,\nfalse ones removed"),
         ("3–4", "Edit, save, load", "positions as CSV;\ncorrect by hand if needed"),
         ("5", "Read the stacking", "h / k layers → CTB, ISF,\nESF, MSF, twin spacings"),
         ("6", "Lattice analysis", "domains, boundaries and planes,\ndislocations (b)")]
W_, H_ = 10.0, 15.8                                                          # data units; equal aspect (90 x 147.6 mm)
fig, ax = plt.subplots(figsize=(js.W1, js.W1 * H_ / W_)); fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.set_aspect("equal"); ax.axis("off")
ROW, BOXH, X0, X1 = 2.62, 2.1, 1.05, 9.85                                    # row pitch, box height, box left/right
ytop = lambda k: H_ - 0.35 - k * ROW                                         # top edge of box k

# stage bands on the left: steps 0-3/4 make the point set, steps 5-6 read defects from it
for (k0, k1, fc, ec, lab) in ((0, 3, BAND1, EDGE1, "image → columns"), (4, 5, BAND2, EDGE2, "columns → defects")):
    yb, yt = ytop(k1) - BOXH - 0.12, ytop(k0) + 0.12
    ax.add_patch(FancyBboxPatch((0.12, yb), 0.62, yt - yb, boxstyle="round,pad=0,rounding_size=0.25", fc=fc, ec="none"))
    ax.text(0.43, (yb + yt) / 2, lab, rotation=90, ha="center", va="center", fontsize=7.5, fontweight="bold", color=ec)

rng = np.random.default_rng(3)
def lattice(n=4, a=0.42, shift=0.5):
    """small 2D close-packed patch (rows shifted by half a period)"""
    return np.array([(c * a + (r % 2) * a * shift, r * a * 0.87) for r in range(n) for c in range(n)])
def patch_img(ax, x0, y0, s):
    """synthetic noisy lattice image of size s x s (data units) at (x0, y0)"""
    g = np.zeros((80, 80)); yy, xx = np.mgrid[0:80, 0:80]
    for r in range(8):
        for c in range(9):
            cx, cy = c * 10 + (r % 2) * 5 + 2, r * 10 + 4
            g += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 9.0)
    g += rng.normal(0, 0.18, g.shape); g[:, 50:] *= 0.75
    ax.imshow(g, cmap="gray", extent=(x0, x0 + s, y0, y0 + s), origin="lower", zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((x0, y0), s, s, fill=False, ec=INK, lw=0.6, zorder=4))
    return [(x0 + (c * 10 + (r % 2) * 5 + 2) / 80 * s, y0 + (r * 10 + 4) / 80 * s) for r in range(8) for c in range(9)
            if 0 < c * 10 + (r % 2) * 5 + 2 < 79]

def icon(k, x0, y0, s):
    if k == 0:                                                               # image with a scale bar
        patch_img(ax, x0, y0, s)
        ax.add_patch(Rectangle((x0 + 0.1 * s, y0 + 0.08 * s), 0.35 * s, 0.05 * s, fc="white", ec="none", zorder=5))
        ax.text(x0 + 0.275 * s, y0 + 0.15 * s, "1 nm", fontsize=7, color="white", ha="center", va="bottom", zorder=5)
    elif k in (1, 2):                                                        # detected (red) and recovered (cyan) columns
        pts = patch_img(ax, x0, y0, s); xs, ys = zip(*pts)
        cyan = [i for i in range(len(pts)) if xs[i] > x0 + 0.62 * s and (i % 3 == 0)] if k == 2 else []
        red = [i for i in range(len(pts)) if i not in cyan and not (k == 1 and xs[i] > x0 + 0.62 * s and i % 3 == 0)]
        ax.scatter([xs[i] for i in red], [ys[i] for i in red], s=14, facecolors="none", edgecolors="#ff3030", lw=0.8, zorder=5)
        if cyan: ax.scatter([xs[i] for i in cyan], [ys[i] for i in cyan], s=16, facecolors="none", edgecolors="#00b8d4", lw=1.0, zorder=5)
    elif k == 3:                                                             # point set + CSV sheet
        L = lattice(4, 0.22) + (x0 + 0.04 * s, y0 + 0.28 * s)
        ax.scatter(L[:, 0], L[:, 1], s=11, c="#5b8bd9", zorder=5)
        ax.add_patch(FancyBboxPatch((x0 + 0.6 * s, y0 + 0.12 * s), 0.38 * s, 0.76 * s, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="white", ec=INK, lw=0.7, zorder=4))
        for q in range(5):
            ax.plot([x0 + 0.66 * s, x0 + 0.92 * s], [y0 + (0.66 - 0.11 * q) * s] * 2, c=GREY, lw=0.7, zorder=5)
        ax.text(x0 + 0.79 * s, y0 + 0.78 * s, "CSV", fontsize=7, ha="center", va="center", fontweight="bold", zorder=5)
    elif k == 4:                                                             # ABC stacking with one hexagonal layer
        seq = "ABCBAC"; off = {"A": 0.0, "B": 1 / 3, "C": 2 / 3}; a = 0.3 * s / 1.2
        for r, ch in enumerate(seq):
            h = 0 < r < len(seq) - 1 and seq[r - 1] == seq[r + 1]
            xs = [x0 + 0.06 * s + (c + off[ch]) * a for c in range(3)]; yv = y0 + 0.1 * s + r * 0.155 * s
            ax.scatter(xs, [yv] * 3, s=16, c=ACC if h else "#5b8bd9", zorder=5, edgecolors="white", lw=0.3)
            ax.text(x0 + 0.86 * s, yv, ch + (" h" if h else ""), fontsize=7, va="center", ha="left", color=ACC if h else INK,
                    fontweight="bold" if h else "normal", zorder=5)
    elif k == 5:                                                             # two orientation domains, boundary, dislocation
        a = 0.15 * s; xm = x0 + 0.52 * s                                    # boundary position
        for r in range(6):
            for c in range(7):
                x, y = x0 + 0.06 * s + c * a + (r % 2) * a / 2, y0 + 0.1 * s + r * a * 0.92
                if abs(x - xm) < 0.06 * s or (abs(x - (x0 + 0.24 * s)) < 0.1 * s and abs(y - (y0 + 0.47 * s)) < 0.1 * s): continue
                if x < xm: ax.scatter([x], [y], s=10, c="#5b8bd9", zorder=5)                 # domain 1
                else: ax.scatter([x], [y + 0.03 * s], s=10, c="#d050ff", marker="D", zorder=5)  # domain 2, rotated motif
        ax.plot([xm, xm], [y0 + 0.04 * s, y0 + 0.96 * s], c=ACC, lw=1.3, zorder=6)
        ax.text(x0 + 0.24 * s, y0 + 0.47 * s, "⊥", fontsize=13, ha="center", va="center", color=INK, fontweight="bold", zorder=7)

for k, (n, title, line) in enumerate(steps):
    yt = ytop(k); yb = yt - BOXH; core = n == "5"
    ax.add_patch(FancyBboxPatch((X0, yb), X1 - X0, BOXH, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=ACC if core else "#444444", lw=1.5 if core else 0.7, zorder=2))
    s = BOXH - 0.36; icon(k, X0 + 0.2, yb + 0.18, s)
    tx = X0 + 0.2 + s + 0.35
    if len(n) > 1:
        ax.add_patch(FancyBboxPatch((tx, yt - 0.62), 0.78, 0.4, boxstyle="round,pad=0,rounding_size=0.2", fc=INK, ec="none", zorder=3))
        ax.text(tx + 0.39, yt - 0.42, n, fontsize=7.5, color="white", fontweight="bold", ha="center", va="center", zorder=4)
        ttx = tx + 0.92
    else:
        ax.scatter([tx + 0.22], [yt - 0.42], s=150, c=ACC if core else INK, lw=0, zorder=3)
        ax.text(tx + 0.22, yt - 0.42, n, fontsize=8, color="white", fontweight="bold", ha="center", va="center", zorder=4)
        ttx = tx + 0.55
    ax.text(ttx, yt - 0.42, title, fontsize=9, fontweight="bold", va="center", color=ACC if core else INK, zorder=4)
    ax.text(tx, yt - 0.85, line, fontsize=8, va="top", color=INK, linespacing=1.25, zorder=4)
    if k < len(steps) - 1:                                                   # identical straight arrows between the boxes
        xa = X0 + 0.2 + s / 2
        ax.add_patch(FancyArrowPatch((xa, yb - 0.02), (xa, ytop(k + 1) + 0.02), arrowstyle="-|>", mutation_scale=9,
                                     lw=1.1, color=INK, zorder=3, shrinkA=0, shrinkB=0))
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995); js.save(fig, "fig_workflow", 1); plt.close(fig)

# ---------------- stacking rules
def hk(seq):
    idx = ["ABC".index(c) for c in seq]
    sgn = [1 if (b - a) % 3 == 1 else -1 for a, b in zip(idx, idx[1:])]          # shift sign of each interface
    t = [None] + [("h" if sgn[i - 1] != sgn[i] else "k") for i in range(1, len(seq) - 1)] + [None]
    return idx, sgn, t
stacks = [("Perfect FCC", "ABCABCABC", "no $h$ layer", "unchanged"),
          ("Coherent twin\nboundary (CTB)", "ABCABACBA", "1 $h$ layer", "reversed"),
          ("Intrinsic stacking\nfault (ISF)", "ABCABABCA", "2 adjacent $h$ layers", "unchanged"),
          ("Extrinsic stacking\nfault (ESF)", "ABCACBCAB", "$h$ $k$ $h$ layers", "unchanged"),
          ("Multilayer stacking\nfault (MSF)", "ABCABABAC", "3 adjacent $h$ layers", "reversed")]
TM, BM = (0.45, 0.62) if js.INCH else (0.31, 0.51)                               # top / bottom margin (in); 6 in set: two-line titles and key
H3 = 3.35 if js.INCH else 3.1                                                   # = 2.28 in of panels + margins
fig, axs = plt.subplots(1, 5, figsize=(js.W2, H3))
fig.subplots_adjust(left=0.045, right=0.99, top=1 - TM / H3 if js.INCH else 0.9, bottom=BM / H3 if js.INCH else 0.165, wspace=0.08)
for n_, (ax, (name, seq, run, flip)) in enumerate(zip(axs, stacks)):
    idx, sgn, t = hk(seq); ax.set_xlim(-0.6, 4.6); ax.set_ylim(-0.7, len(seq) - 0.3); ax.axis("off")
    for l, (j, tt) in enumerate(zip(idx, t)):
        col = H_COL if tt == "h" else (K_COL if tt == "k" else "#bdbdbd")
        xs = [k + j / 3 for k in range(3)]
        ax.scatter(xs, [l] * 3, s=70 * (js.WMM / 190) ** 2, c=col, edgecolors="black", lw=0.4, zorder=3)
        ax.text(3.35, l, seq[l], fontsize=8, va="center", fontweight="bold" if tt == "h" else "normal")
        if tt == "h": ax.text(3.97, l, "h", fontsize=8, va="center", fontweight="bold", fontstyle="italic")
    for l, sg in enumerate(sgn):                                                   # shift sign between layers l and l+1
        ax.text(-0.45, l + 0.5, "+" if sg > 0 else "−", fontsize=8, va="center", ha="center", color="#00a050" if sg > 0 else "#d0209c",
                fontweight="bold")
    if js.INCH:                                                                   # 6 in set: title on two lines, left-aligned
        ax.text(0, 1, f"$\\bf{{({'abcde'[n_]})}}$ " + (name if "\n" in name else name + "\n "), transform=ax.transAxes, fontsize=js.LABEL_PT,
                va="bottom", ha="left", multialignment="left")
    else: js.panel(ax, "abcde"[n_], name, pad=0)
    ax.text(1.9, -0.65, f"{run}\ntwin variant: {flip}", fontsize=7, ha="center", va="top")
a0 = axs[0]; y0d, y1d = a0.transData.transform((0, 0))[1], a0.transData.transform((0, len(stacks[0][1]) - 1))[1]
inv = fig.transFigure.inverted(); fy0, fy1 = inv.transform((0, y0d))[1], inv.transform((0, y1d))[1]
fig.patches.append(FancyArrowPatch((0.012, fy0), (0.012, fy1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8,
                                   lw=0.9, color="black", shrinkA=0, shrinkB=0))
fig.text(0.026, (fy0 + fy1) / 2, "reading direction", rotation=90, fontsize=7, ha="center", va="center")
from matplotlib.lines import Line2D as _L
_c = lambda col, lab: _L([], [], ls="", marker="o", ms=js.MS + 1, mfc=col, mec="black", mew=0.4, label=lab)
_t = lambda txt, col, lab: _L([], [], ls="", marker=txt, ms=js.MS, mfc=col, mec=col, label=lab)
_k = [_c(K_COL, "$k$ layer (shift sign kept, cubic)"), _c(H_COL, "$h$ layer (sign reversed, hexagonal)"),
      _c("#bdbdbd", "first / last layer"), _t("$+$", "#00a050", "shift +$p$/3"), _t("$-$", "#d0209c", "shift −$p$/3")]
if js.INCH: _k = [_k[0], _k[3], _k[1], _k[4], _k[2]]                            # two rows, read left to right
js.key_figure(fig, _k, y_mm=1.0, ncol=3 if js.INCH else None)
js.save(fig, "fig_rules", 3); plt.close(fig)
print("wrote fig_workflow.png, fig_rules.png")
