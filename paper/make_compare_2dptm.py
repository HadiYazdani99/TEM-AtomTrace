# Three-column comparison per tutorial case: input image | 2D-PTM (Britton et al. 2024) | TEM-AtomTrace TEM-AtomTrace
# -> paper/compare_2dptm/{step5,step6}/<NN>_<id>_compare.png  (TEM-AtomTrace stopped after step 5 / run to step 6)
# 2D-PTM: its own per-atom output (2D-PTM-runs/results_cases/<NN>_<id>_ptm.csv: x, y, structure 1 FCC / 2 BCC / 3 HCP /
#   0 other / NaN edge atom not analyzed), default settings. 2D-PTM flips the image (flipud): y_image = H - y_ptm, x - 1.
#   R5, R6: the full-size run failed (column spacing > 2D-PTM's largest template), so the half-size run is drawn (x2).
# TEM-AtomTrace: the same calls as the GUI (detect -> recover -> step 5 automatic {111} angle + auto knobs for <110> -> step 6
#   boundaries and Burgers-circuit dislocations), default knobs, scale bar masked as in the app.
# Usage: python3 paper/figures/make_compare_2dptm.py [ids...]
import sys, json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; APP = ROOT; CASES = APP / "validation_images"
sys.path.insert(0, str(APP)); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})   # journal font; DejaVu only for glyphs Arial lacks (⟨ ⟩)
from matplotlib.lines import Line2D
import pipeline as P, lattice3 as L
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, auto_knobs, twin_spacings

RES = Path(__file__).resolve().parent / "2D-PTM-runs/results_cases"; OUT = Path(__file__).resolve().parent / "compare_2dptm"; OUT.mkdir(exist_ok=True)
PTM_COL = {1: ("#2ca02c", "FCC"), 3: ("#e31a1c", "HCP"), 2: ("#1f78b4", "BCC"), 0: ("black", "other"), -1: ("#9e9e9e", "edge, not analyzed")}
DEF_COL = {0: "#5b8bd9", 1: "#ff3030", 2: "#ffd21f", 3: "#ff8c1a", 4: "#d050ff", -1: "#6b7280"}   # GUI colors
DEF_NAME = {0: "bulk (cubic)", 1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF", -1: "undetermined"}
SUMMARY = {r["image"]: r for r in csv.DictReader(open(RES / "summary_2dptm.csv"))}


def bcol(cls):                                                                                    # GUI boundary colors
    if "incoherent twin" in cls: return "#ff40ff"
    if "coherent twin" in cls: return "#ff3030"
    if "translation" in cls or "Sigma3 candidate" in cls: return "#00e5ff"
    if "low-angle" in cls: return "#7CFC00"
    return "white"


def short(cls):
    for k, v in (("incoherent twin", "ITB"), ("coherent twin", "CTB"), ("translation", "translation"), ("Sigma3 candidate", "translation"),
                 ("low-angle", "low-angle"), ("boundary (one", "unclassified")):
        if k in cls: return v
    return "general"


def dot(n, ax_px):                                                       # marker area so dots stay visible but separate
    return float(np.clip(9.0 * (ax_px ** 2 / 4.0e5) * (2500.0 / max(n, 1)), 0.6, 30))


def leg(ax, hs):                                                          # legend rows just under the panel; returns its height (pt)
    if not hs: return 0
    nc = len(hs) if len(hs) <= 5 else 4; ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=nc, fontsize=7.5, frameon=False,
                                    handlelength=1.2, columnspacing=1.0, borderaxespad=0.3)
    return 12 * -(-len(hs) // nc)


def below(ax, txt, off=12):                                               # result text under the legend, wrapped
    import textwrap
    txt = "\n".join(textwrap.fill(t, 74) for t in txt.split("\n"))
    ax.annotate(txt, xy=(0, 0), xycoords="axes fraction", xytext=(2, -8 - off), textcoords="offset points", va="top", fontsize=8.5)


def draw(stage, c, tag, gi, H, W, px, zone, st_ptm, px_ptm, py_ptm, ptm_line, xy, lab, r, us):
    """stage "step5": TEM-AtomTrace panel stops after step 5 (defect labels only); "step6": adds step-6 boundaries + dislocations."""
    (OUT / stage).mkdir(exist_ok=True)
    pw = 5.2; ph = pw * H / W; ph = min(max(ph, 1.4), 7.5)
    FH = ph + 2.0
    fig, axs = plt.subplots(1, 3, figsize=(3 * pw, FH))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.6 / FH, bottom=1.4 / FH, wspace=0.03)
    axpx = pw * 100; s6 = stage == "step6"
    for ax, t in zip(axs, ["Image", "2D-PTM (Britton et al. 2024)",
                           "TEM-AtomTrace (steps 1 to 6)" if s6 else "TEM-AtomTrace (steps 1 to 5)"]):
        ax.imshow(gi, cmap="gray", vmin=0, vmax=1); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(t, fontsize=11, fontweight="bold")
    below(axs[0], f"{px:g} px/nm, {zone}, a = {c['material']} nm")
    # 2D-PTM
    hs = []
    for k in (-1, 1, 3, 2, 0):
        m = st_ptm == k
        if m.any():
            axs[1].scatter(px_ptm[m], py_ptm[m], s=dot(len(st_ptm), axpx) * (1.3 if k in (0, 3) else 1), c=PTM_COL[k][0], lw=0)
            hs.append(Line2D([], [], ls="", marker="o", ms=5, c=PTM_COL[k][0], label=PTM_COL[k][1]))
    below(axs[1], ptm_line, leg(axs[1], hs))
    # TEM-AtomTrace
    sz = dot(len(xy), axpx); ax = axs[2]; hs = []
    if lab is not None:
        for k in (0, -1, 4, 2, 3, 1):
            m = lab == k
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=sz * (1.6 if k > 0 else 1), c=DEF_COL[k], lw=0)
                if k != 0: hs.append(Line2D([], [], ls="", marker="o", ms=5, c=DEF_COL[k], label=DEF_NAME[k]))
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=sz, c=DEF_COL[0], lw=0)
    if not s6:                                                            # stop after step 5: no boundaries / dislocations
        u5 = us[:-1] + ([] if lab is not None or len(us) > 2 else ["step 5 (stacking) applies to <110> only: no defect coloring"])
        below(ax, "\n".join(["; ".join(u5[:3])] + u5[3:]), leg(ax, hs))
        fig.suptitle(f"{c['title']}", fontsize=12, y=0.995)
        fig.savefig(OUT / stage / f"{tag}_compare.png", dpi=130, facecolor="white"); plt.close(fig); return
    for b in r["boundaries"]:
        ax.plot([b["p0"][0], b["p1"][0]], [b["p0"][1], b["p1"][1]], "-", c=bcol(b["cls"]), lw=2.2)
    for lb in sorted({short(b["cls"]) for b in r["boundaries"]}):
        col = next(bcol(b["cls"]) for b in r["boundaries"] if short(b["cls"]) == lb); hs.append(Line2D([], [], c=col, lw=2.2, label=f"boundary: {lb}"))
    for q in r["dislocations"]:
        ax.plot(q["x"], q["y"], marker="s", ms=13, mfc="none", mec="white", mew=1.8)
        ax.annotate("", xy=(q["x"] + q["b_nm"][0] * px * 3, q["y"] + q["b_nm"][1] * px * 3), xytext=(q["x"], q["y"]),
                    arrowprops=dict(arrowstyle="->", color="#7CFF4D", lw=1.8))
    if r["dislocations"]: hs.append(Line2D([], [], ls="", marker="s", ms=7, mfc="none", mec="#444", label="dislocation (b x3)"))
    below(ax, "\n".join(["; ".join(us[:3])] + us[3:]), leg(ax, hs))
    fig.suptitle(f"{c['title']}", fontsize=12, y=0.995)
    fig.savefig(OUT / stage / f"{tag}_compare.png", dpi=130, facecolor="white"); plt.close(fig)


cases = json.load(open(CASES / "cases.json"))


def compute(num, c):
    """2D-PTM output and the TEM-AtomTrace analysis (GUI calls, default knobs) for one tutorial case; used here and by make_fig_compare.py"""
    cid = c["id"]
    px = float(c["pxnm"]); zone = c["zone"]; mb = int(bool(c.get("mask_bar")))
    s = P.Session((CASES / c["file"]).read_bytes(), cid); g = s.gray; H, W = g.shape
    lo, hi = np.percentile(g, [0.5, 99.5]); gi = np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)

    # ---------------- 2D-PTM
    tag = f"{num:02d}_{cid}"; half = cid in ("R5", "R6")
    full_name = next(f for f in RES.glob("[0-9][0-9]_*_ptm.csv") if f.name[3:].split("_ptm")[0].replace("_half", "") == cid).name[:3] + cid           # 2D-PTM files keep the numbering of the 32-case run
    ptm_name = full_name + ("_half" if half else "")
    a = np.genfromtxt(RES / f"{ptm_name}_ptm.csv", delimiter=",", ndmin=2); f = 2.0 if half else 1.0
    Hp = H / f
    px_ptm, py_ptm = (a[:, 0] - 1) * f, (Hp - a[:, 1]) * f
    st_ptm = np.nan_to_num(a[:, 2], nan=-1).astype(int)
    cnt = {k: int((st_ptm == k).sum()) for k in PTM_COL}
    ptm_line = f"{len(st_ptm)} atoms: FCC {cnt[1]}, HCP {cnt[3]}, BCC {cnt[2]}, other {cnt[0]}, edge (not analyzed) {cnt[-1]}"
    if half:
        full = SUMMARY[full_name]; ptm_line += f"\nhalf-size input (full size failed: {int(full['n_atoms']):,} peaks, {int(full['other']):,} 'other')"

    # ---------------- TEM-AtomTrace TEM-AtomTrace
    csv = (CASES / c["file"]).with_name(Path(c["file"]).stem + "_atoms.csv")   # designed coordinates, as the GUI and make_fig_results use
    if csv.exists(): xy = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=(0, 1))
    else: d = s.detect({"mask_bar": mb}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": mb}); xy = np.vstack([rc["base_kept"], rc["recovered"]])
    lab = None; planes = []; tw = None; note5 = ""
    if zone == "<110>":
        try:
            pk = pick_layer_angle(xy, px); th = pk["theta"]; tk = auto_knobs(xy, th, 3)
            st = analyze_array(xy, px, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th)
            planes = defect_planes(st, min_atoms=tk["min_plane_atoms"]); lab = np.asarray(st["label"])
            tw = twin_spacings(planes, st["L"]["layer"], st["label"], st["L"]["xp"], px)
        except Exception as e:
            note5 = f"step 5 failed: {e!r}"[:80]
    r = L.analyze_lattice(xy, px, zone, float(c["material"]))
    us = [f"{len(xy)} atoms"]
    if lab is not None:
        from collections import Counter
        ct = Counter(q["type"] for q in planes)
        us.append(("defect planes: " + ", ".join(f"{v} {k}" for k, v in ct.items())) if ct else "no defect plane")
        us.append(f"undetermined {np.mean(lab == -1):.0%}")
        if tw and tw.get("spacings"): us.append("twin spacings " + " / ".join(f"{q['nm']:.2f}" for q in tw["spacings"]) + " nm")
    elif note5: us.append(note5)
    nb, nd = len(r["boundaries"]), len(r["dislocations"])
    bl = ", ".join(f"{v} {k}" for k, v in sorted({short(b["cls"]): sum(short(q["cls"]) == short(b["cls"]) for q in r["boundaries"]) for b in r["boundaries"]}.items()))
    us.append(f"boundaries: {bl if nb else 'none'}; dislocations: {nd}"
              + ("" if not nd else " (b = " + ", ".join(f"{q['b_mag_nm']:.3f}" for q in r["dislocations"][:3]) + " nm)"))

    return dict(c=c, tag=tag, gi=gi, H=H, W=W, px=px, zone=zone, st_ptm=st_ptm, px_ptm=px_ptm, py_ptm=py_ptm, ptm_line=ptm_line,
                xy=xy, lab=lab, r=r, us=us, planes=planes, tw=tw, cnt=cnt, half=half)


if __name__ == "__main__":
  only = sys.argv[1:]
  SUMM = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}   # merged, so a run on a few ids keeps the rest
  for num, c in enumerate(cases, 1):
    if only and c["id"] not in only: continue
    d_ = compute(num, c); tag, ptm_line, us = d_["tag"], d_["ptm_line"], d_["us"]; cid = c["id"]
    for stage in ("step5", "step6"):
        draw(stage, c, tag, *(d_[k] for k in ("gi", "H", "W", "px", "zone", "st_ptm", "px_ptm", "py_ptm", "ptm_line", "xy", "lab", "r", "us")))
    print(f"{tag}: PTM {ptm_line.splitlines()[0]} | TEM-AtomTrace {' | '.join(us)}")
    SUMM[tag] = dict(id=cid, ptm=ptm_line, v5=us)
  json.dump(SUMM, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
