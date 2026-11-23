# Paper Fig. 7: 2D-PTM (Britton et al. 2024) vs TEM-AtomTrace on identical input, four tutorial cases in a 2 x 2 grid.
# Each case = two panels over the same gray image: 2D-PTM structure labels | TEM-AtomTrace result. Drawn natively at the
# journal size (190 mm wide, 500 dpi, text >= 7 pt; journal_style.py) from the same computation as the per-case
# comparison figures (make_compare_2dptm.compute: 2D-PTM's own output, TEM-AtomTrace with the GUI calls and default knobs).
#   (a) K5b  Co superalloy, extrinsic fault: 2D-PTM shows two HCP rows; TEM-AtomTrace names an ESF        (step 5)
#   (b) N1c  CrMnFeCoNi nanotwins: one HCP row per twin plane; TEM-AtomTrace gives CTBs and spacings     (step 5)
#   (c) R6   own Ni54Fe46 at 253.5 px/nm: 2D-PTM half-size run (full size failed); TEM-AtomTrace 8 CTBs (step 5)
#   (d) S3   synthetic edge dislocation, <111>: 2D-PTM labels FCC<111> as BCC; TEM-AtomTrace finds it   (step 6)
# Usage: python3 paper/figures/make_fig_compare.py      -> fig_compare_2dptm.png/.pdf, submission/Figure_7.*
import sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import numpy as np
import journal_style as js
import make_compare_2dptm as M                      # sets matplotlib up; js.setup() below overrides the style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
js.setup()
import matplotlib._mathtext as _mt; _mt.SHRINK_FACTOR = 0.75                  # subscripts 6 pt at 8 pt (journal minimum)

PICK = [("K5b", "CoNi-base superalloy, case 18", False), ("N1c", "CrMnFeCoNi, case 26", False),
        ("R6", "Ni$_{54}$Fe$_{46}$, 253.5 px/nm, case 31", False), ("S3", "Synthetic edge dislocation, ⟨111⟩, case 4", True)]
BAR_NM = {"K5b": 1, "N1c": 2, "R6": 2, "S3": 2}
ABBR = {"coherent twin boundary": "CTB", "intrinsic SF": "ISF", "extrinsic SF": "ESF", "multilayer SF": "MSF"}
num = {c["id"]: k for k, c in enumerate(M.cases, 1)}
D = [(M.compute(num[cid], next(c for c in M.cases if c["id"] == cid)), title, s6) for cid, title, s6 in PICK]

F7 = js.WMM / 190; PW = 44.5 * F7 * js.MM            # panel width (4 panels + gaps = 190 mm)
fig = plt.figure(figsize=(js.W2, 5.42 + 0.22 - 2 * 44.5 * (1 - F7) * js.MM))
FW, FH = fig.get_size_inches()
x0s = [1.5 * js.MM, 1.5 * js.MM + PW + 1.2 * js.MM]  # left edges of the two panels of a case, relative to the case
cx = [0, 95 * F7 * js.MM]                                   # case column offsets
top = [FH - 0.30, FH - 0.30 - 2.37 - 0.10 + 44.5 * (1 - F7) * js.MM]                   # top of the panels in each case row (in)


def dot(n):
    return float(np.clip(0.28 * (PW * 72) ** 2 / max(n, 1), 0.4, 18))


for k, (d, title, s6) in enumerate(D):
    col, row = k % 2, k // 2; H, W = d["H"], d["W"]; ph = PW                    # square panels
    axs = [fig.add_axes([(cx[col] + x0s[j]) / FW, (top[row] - ph) / FH, PW / FW, ph / FH]) for j in range(2)]
    for ax, t in zip(axs, ["2D-PTM (half size)" if d["half"] else "2D-PTM", "TEM-AtomTrace"]):
        js.image_panel(ax, d["gi"], (0, W), (0, H))
        cid = PICK[k][0]                                            # source labels/scale bar: black boxes, own scale bar
        js.scalebar(ax, BAR_NM[cid], d["px"], cover=js.source_cover(ax, cid, d["gi"].shape))
        ax.text(0.02, 0.98, t, transform=ax.transAxes, ha="left", va="top", fontsize=7, color="white",
                bbox=dict(boxstyle="square,pad=0.2", fc="black", ec="none", alpha=0.6), zorder=8)
    fig.text((cx[col] + x0s[0]) / FW, (top[row] + 0.05) / FH, f"({'abcd'[k]})", fontsize=js.LABEL_PT, fontweight="bold", va="bottom")
    fig.text((cx[col] + x0s[0] + 5 * js.MM) / FW, (top[row] + 0.05) / FH, title, fontsize=js.LABEL_PT, va="bottom")
    # 2D-PTM labels
    st = d["st_ptm"]; s = dot(len(st))
    for v in (-1, 1, 3, 2, 0):
        m = st == v
        if m.any(): axs[0].scatter(d["px_ptm"][m], d["py_ptm"][m], s=s * (1.4 if v in (0, 3) else 1), c=M.PTM_COL[v][0], lw=0)
    # TEM-AtomTrace
    xy, lab = d["xy"], d["lab"]; s = dot(len(xy))
    if lab is not None:
        for v in (0, -1, 4, 2, 3, 1):
            m = lab == v
            if m.any(): axs[1].scatter(xy[m, 0], xy[m, 1], s=s * (1.6 if v > 0 else 1), c=M.DEF_COL[v], lw=0)
    else:
        axs[1].scatter(xy[:, 0], xy[:, 1], s=s, c=M.DEF_COL[0], lw=0)
    r = d["r"]
    if s6:
        for b in r["boundaries"]:
            axs[1].plot([b["p0"][0], b["p1"][0]], [b["p0"][1], b["p1"][1]], "-", c=M.bcol(b["cls"]), lw=1.2)
        for q in r["dislocations"]:
            axs[1].plot(q["x"], q["y"], marker="s", ms=8 * F7, mfc="none", mec="black", mew=1.9)
            axs[1].plot(q["x"], q["y"], marker="s", ms=8 * F7, mfc="none", mec="white", mew=1.2)
            axs[1].annotate("", xy=(q["x"] + q["b_nm"][0] * d["px"] * 3, q["y"] + q["b_nm"][1] * d["px"] * 3), xytext=(q["x"], q["y"]),
                            arrowprops=dict(arrowstyle="->", color="#7CFF4D", lw=1.2))
    # result lines under the pair
    c_ = d["cnt"]; n = len(st)
    nan_ = n - c_[-1]
    ptm = f"2D-PTM: FCC {c_[1]}, HCP {c_[3]}, BCC {c_[2]}, other {c_[0]}" + (" (half-size input)" if d["half"] else "") + \
          f"\n({nan_} analyzed, {c_[-1]} edge columns excluded)"
    ct = Counter(ABBR.get(q["type"], q["type"]) for q in d["planes"])
    ours = ", ".join(f"{v} {k_}" for k_, v in ct.items()) if ct else ("no stacking analysis (not ⟨110⟩)" if lab is None else "no planar defect")
    if d["tw"] and d["tw"].get("spacings") and not s6 and len(d["tw"]["spacings"]) <= 4:
        ours += "; twin spacings " + " / ".join(f"{q['nm']:.2f}" for q in d["tw"]["spacings"]) + " nm"
    if s6 or r["dislocations"]:
        nd = len(r["dislocations"])
        ours = (ours + "; " if ct else "") + f"{nd} dislocation{'s' if nd != 1 else ''}" + \
            (f", |$\\mathbf{{b}}$| = {r['dislocations'][0]['b_mag_nm']:.3f} nm" if nd else "")
    yb = top[row] - ph - 0.05
    fig.text((cx[col] + x0s[0]) / FW, yb / FH, ptm, fontsize=7, va="top")
    fig.text((cx[col] + x0s[0]) / FW, (yb - 0.25) / FH, "TEM-AtomTrace: " + ours, fontsize=7, va="top")

# shared legends
PTM_LAB = {1: "FCC", 3: "HCP", 2: "BCC", 0: "other", -1: "edge, not analyzed"}
hp = [Line2D([], [], ls="", marker="o", ms=js.MS, c=M.PTM_COL[v][0], label=PTM_LAB[v]) for v in (1, 3, 2, 0, -1)]
TAT_LAB = {0: "cubic ($k$)", 1: "CTB", 3: "ESF", -1: "undetermined"}                # only the classes that occur in the panels
ht = [Line2D([], [], ls="", marker="o", ms=js.MS, c=M.DEF_COL[v], label=TAT_LAB[v]) for v in (0, 1, 3, -1)]
from matplotlib.legend_handler import HandlerTuple
class _Sq:                                                                         # key entry: the panel's two-layer square
    def get_label(self): return "dislocation"
_sq = (Line2D([], [], ls="", marker="s", ms=js.MS + 1, mfc="none", mec="black", mew=1.9),
       Line2D([], [], ls="", marker="s", ms=js.MS + 1, mfc="none", mec="white", mew=1.2))
ht.append(js.arrow("#7CFF4D", "$\\mathbf{b}$ × 3"))
kw = dict(frameon=False, handletextpad=0.3, columnspacing=1.2, borderaxespad=0, fontsize=7, title_fontsize=7, alignment="center")
js.key_figure(fig, hp, y_mm=10.5, title="2D-PTM")
lg = js.key_figure(fig, ht, y_mm=1.0, title="TEM-AtomTrace")
hm = dict(lg.get_legend_handler_map()); hm[tuple] = HandlerTuple(ndivide=1)
fig.legends.remove(lg)
kw_ = dict(js.KEY_KW); kw_.update(title="TEM-AtomTrace", title_fontsize=js.SMALL_PT, alignment="center")
hs_ = ht[:-1] + [_sq] + ht[-1:]; ls_ = [h.get_label() for h in ht[:-1]] + ["dislocation", ht[-1].get_label()]
fig.legend(hs_, ls_, loc="lower center", bbox_to_anchor=(0.5, 1.0 / (FH / js.MM)), ncol=len(hs_), handler_map=hm, **kw_)
js.save(fig, "fig_compare_2dptm", 7)
for d, title, _ in D: print(d["tag"], "|", d["ptm_line"].splitlines()[0], "|", " | ".join(d["us"]))
