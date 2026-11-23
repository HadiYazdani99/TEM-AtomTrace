# Materials Characterization / Elsevier artwork rules (paper/JOURNAL_REQUIREMENTS.md, section 8), shared by all figure scripts.
#   widths: single column 90 mm, 1.5 column 140 mm, full width 190 mm; max height ~240 mm (printed page)
#   combination art (micrographs + text/lines): 500 dpi; text >= 7 pt at final size (6 pt for sub/superscripts);
#   line weights 0.1-1.5 pt; fonts Arial (DejaVu Sans only for glyphs Arial lacks, e.g. ⟨ ⟩), embedded in PDFs (TrueType, fonttype 42).
# Figures are drawn at their final printed size, so font sizes in pt are the printed sizes.
# save() writes <name>.png (review copy, 500 dpi), <name>.pdf (vector text, embedded fonts) and, with a number,
# paper/figures/Figure_<n>.tif (500 dpi, LZW, RGB) + Figure_<n>.pdf; it then checks width, height, font sizes and line widths.
import os
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D

MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM          # figure widths in inches
H_MAX = 240 * MM
DPI = 500
MIN_PT, MAX_LW = 7.0, 1.5
HERE = Path(__file__).resolve().parent
SUB = HERE / "out"          # figures are written to paper/out/Figure_<n>.tif/.pdf
# Draft set (2026-11-13, user): figures 3 in (single column) or 6 in (double column) wide, written to
# paper/draftv1/figures; run a figure script with TEM_FIG_SET=inch. The text sizes (pt) stay the same.
INCH = os.environ.get("TEM_FIG_SET", "inch") == "inch"   # the article uses the 3 in / 6 in set
if INCH:
    W1, W15, W2 = 3.0, 4.5, 6.0
    SUB = HERE / "out"
    LOCAL = HERE / "out"; LOCAL.mkdir(exist_ok=True)
WMM = W2 / MM                                         # full width in mm (190, or 152.4 for the 6 in set)
W1MM = W1 / MM                                        # single-column width in mm (90 or 76.2)


def setup():
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5,
        "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        # plots: closed black frame, ticks inside on all four sides (2026-11-13, user); images have no ticks
        "axes.edgecolor": "black", "axes.grid": False,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "xtick.color": "black", "ytick.color": "black",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 100,
    })


def check(fig, name):
    w, h = fig.get_size_inches(); msg = []
    if min(abs(w - x) for x in (W1, W15, W2)) > 0.5 * MM:
        msg.append(f"width {w / MM:.1f} mm is not {W1 / MM:.1f}/{W15 / MM:.1f}/{W2 / MM:.1f} mm")
    if h > H_MAX + 0.5 * MM:
        msg.append(f"height {h / MM:.1f} mm > 240 mm")
    small = sorted({(round(t.get_fontsize(), 2), t.get_text()[:30]) for t in fig.findobj(Text)
                    if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_PT - 1e-6})
    if small:
        msg.append(f"{len(small)} text item(s) below {MIN_PT} pt: {small[:4]}")
    thick = sorted({round(l.get_linewidth(), 2) for l in fig.findobj(Line2D)
                    if l.get_visible() and l.get_linestyle() not in ("None", "", " ") and l.get_linewidth() > MAX_LW + 1e-6})
    if thick:
        msg.append(f"line widths above {MAX_LW} pt: {thick}")
    print(f"[journal] {name}: {w / MM:.0f} x {h / MM:.0f} mm at {DPI} dpi -> {round(w * DPI)} x {round(h * DPI)} px; "
          + ("OK" if not msg else "CHECK: " + "; ".join(msg)))
    return msg


def save(fig, name, number=None, out=HERE):
    """Save at final size. name without extension; number -> also submission/Figure_<number>.tif/.pdf"""
    check(fig, name)
    if INCH: out = LOCAL                                     # keep the 90/190 mm review copies untouched
    fig.savefig(out / f"{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    if number is not None:
        SUB.mkdir(exist_ok=True)
        fig.savefig(SUB / f"Figure_{number}.pdf", facecolor="white")
        fig.savefig(SUB / f"Figure_{number}.tif", dpi=DPI, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
        from PIL import Image                                      # RGB without alpha channel (submission systems)
        im = Image.open(SUB / f"Figure_{number}.tif").convert("RGB")
        im.save(SUB / f"Figure_{number}.tif", dpi=(DPI, DPI), compression="tiff_lzw")


# ---------------------------------------------------------------- shared panel style (2026-11-12)
# Panel label: bold "(a)" followed by the panel title in regular type, 8 pt Arial, above the top-left corner of the
# panel (Elsevier: consistent lowercase labels; captions refer to panels as (a), (b), ...).
LABEL_PT, TEXT_PT, SMALL_PT = 8.0, 7.5, 7.0


def panel(ax, letter, title="", pad=3.0, fs=LABEL_PT):
    t = ax.annotate(f"({letter})", (0, 1), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points",
                    fontsize=fs, fontweight="bold", va="bottom", ha="left", annotation_clip=False)
    if title:
        ax.annotate(title, xy=(1, 0), xycoords=t, xytext=(3, 0), textcoords="offset points", fontsize=fs,
                    va="bottom", ha="left", multialignment="left", annotation_clip=False)
    return t


def black_box(ax, x0, y0, x1, y1):
    """Solid black rectangle in data coordinates (covers labels / burned-in scale bars of source images)."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fc="black", ec="none", zorder=5))


def scale_bar(ax, x0, y0, length_px, label, h_px=None, fs=SMALL_PT):
    """White scale bar with an Arial label above it, (x0, y0) = left end of the bar in data coordinates (y down)."""
    from matplotlib.patches import Rectangle
    h_px = h_px or max(length_px * 0.06, 1.0)
    ax.add_patch(Rectangle((x0, y0 - h_px), length_px, h_px, fc="white", ec="none", zorder=6))
    ax.annotate(label, (x0 + length_px / 2, y0 - h_px), xycoords="data", xytext=(0, 1.5), textcoords="offset points",
                ha="center", va="bottom", fontsize=fs, color="white", zorder=7,
                bbox=dict(boxstyle="square,pad=0.1", fc="black", ec="none", alpha=0.5))


# ---------------------------------------------------------------- one figure standard (2026-11-13)
# Applied to every figure so they read as one set:
#   * image panels in a row have the same size and are aligned (fixed axes boxes, grid_axes); a window that is not
#     square is widened to the box (adjustable="datalim"), the area outside the image is black;
#   * one scale bar style (scalebar): white bar + white 7 pt label on an opaque black box, bottom left, fixed mm inset;
#   * one note style (note): 7 pt white text on a black box (65 %), bottom corner;
#   * keys never sit on a micrograph: a key for one panel goes centered under that panel (key_below), a key shared by
#     the whole figure goes centered under the figure (key_figure); one row, no frame, 7 pt, same marker sizes;
#     on plots (axes with ticks) the key sits inside the plot area, no frame (key_plot);
#   * defect colors and names are the GUI's (DEF_COL, DEF_NAME) in every figure.
DEF_COL = {0: "#5b8bd9", 1: "#ff3030", 2: "#ffd21f", 3: "#ff8c1a", 4: "#d050ff", -1: "#6b7280"}
DEF_NAME = {0: "bulk (cubic)", 1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF", -1: "undetermined"}
KEY_KW = dict(frameon=False, fontsize=SMALL_PT, handletextpad=0.4, columnspacing=1.3, borderaxespad=0.0,
              handlelength=1.3, borderpad=0.0, labelspacing=0.3)
MS = 5.0                                                      # key marker size (pt)


def grid_axes(fig, rows, cols, w_mm, h_mm, left_mm, top_mm, wgap_mm, hgap_mm):
    """rows x cols axes of identical size w_mm x h_mm, aligned on a grid (top_mm = top of the first row)."""
    FW, FH = fig.get_size_inches() / MM; out = []
    for r in range(rows):
        for c in range(cols):
            x = left_mm + c * (w_mm + wgap_mm); y = FH - top_mm - h_mm - r * (h_mm + hgap_mm)
            out.append(fig.add_axes([x / FW, y / FH, w_mm / FW, h_mm / FH]))
    return out


def image_panel(ax, img, X=None, Y=None, interpolation="lanczos"):
    """Gray micrograph filling the whole axes box (limits widened to the box shape), no ticks, black outside."""
    H, W = img.shape[:2]
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation=interpolation)
    ax.set_xlim(*(X or (0, W))); ax.set_ylim(*((Y[1], Y[0]) if Y else (H, 0)))
    ax.set_adjustable("datalim"); ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    return ax


def _ax_mm(ax):
    fw, fh = ax.figure.get_size_inches() / MM; b = ax.get_position()
    return b.width * fw, b.height * fh


def scalebar(ax, nm, px_per_nm, label=None, cover=None, alpha=1.0):
    """White bar of nm nanometres with its label, on an opaque black box in the bottom-left corner.
    cover = (x_right, y_top) in data coordinates: the box is enlarged to hide a burned-in scale bar up to there."""
    from matplotlib.patches import Rectangle
    ax.apply_aspect(); wmm, hmm = _ax_mm(ax); x0, x1 = ax.get_xlim()
    L = nm * px_per_nm / abs(x1 - x0)                         # bar length in axes fraction
    fx, fy = 1 / wmm, 1 / hmm                                 # 1 mm in axes fraction
    pad, bar, txt = 1.0, 0.45, 2.6                            # mm: box padding, bar height, label height
    bw = max(L + 2 * pad * fx, 9 * fx); bh = (pad + bar + 0.5 + txt + 0.4) * fy
    T = ax.transAxes
    if cover is not None:
        cx, cy = ax.transAxes.inverted().transform(ax.transData.transform(cover))
        bw, bh = max(bw, min(cx, 1.0)), max(bh, min(1 - cy if cy > 1 else cy, 1.0))
    ax.add_patch(Rectangle((0, 0), bw, bh, transform=T, fc="black", ec="none", zorder=6, clip_on=False, alpha=alpha))
    xb = (bw - L) / 2
    ax.add_patch(Rectangle((xb, pad * fy), L, bar * fy, transform=T, fc="white", ec="none", zorder=7))
    ax.text(bw / 2, (pad + bar + 0.5) * fy, label or f"{nm:g} nm", transform=T, ha="center", va="bottom",
            fontsize=SMALL_PT, color="white", zorder=7)


def note(ax, text, loc="lower right", alpha=0.65):
    """Measured values written on a panel: 7 pt white text on a black box (65 %), in a bottom corner."""
    x, ha = (0.015, "left") if "left" in loc else (0.985, "right")
    y, va = (0.985, "top") if "upper" in loc else (0.015, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=SMALL_PT, color="white", zorder=8,
            bbox=dict(boxstyle="square,pad=0.3", fc="black", ec="none", alpha=alpha))


def dot(color, label, ms=MS):
    return Line2D([], [], ls="", marker="o", ms=ms, mfc=color, mec="none", label=label)


def ring(color, label, ms=MS):
    return Line2D([], [], ls="", marker="o", ms=ms, mfc="none", mec=color, mew=1.1, label=label)


def square(color, label, ms=MS + 1):
    return Line2D([], [], ls="", marker="s", ms=ms, mfc="none", mec=color, mew=1.1, label=label)


def line(color, label, lw=1.2, ls="-", marker=None):
    return Line2D([], [], c=color, lw=lw, ls=ls, marker=marker, ms=MS - 0.5, mec="white", mew=0.5, label=label)


def arrow(color, label):
    """Key entry drawn as a short arrow."""
    from matplotlib.patches import FancyArrow
    return _ArrowHandle(color, label)


class _ArrowHandle:
    def __init__(self, color, label): self.color, self._label = color, label
    def get_label(self): return self._label


def _arrow_handler():
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.patches import FancyArrowPatch
    class H(HandlerBase):
        def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
            a = FancyArrowPatch((-xd, h / 2 - yd), (-xd + w, h / 2 - yd), arrowstyle="-|>", mutation_scale=7,
                                lw=1.0, color=orig.color, transform=trans)
            return [a]
    return {_ArrowHandle: H()}


def key_below(ax, handles, gap_mm=1.4, ncol=None, **kw):
    """Key of one panel, centered just under it (one row, no frame)."""
    _, hmm = _ax_mm(ax); k = dict(KEY_KW); k.update(kw)
    return ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -gap_mm / hmm), ncol=ncol or len(handles),
                     handler_map=_arrow_handler(), **k)


def key_figure(fig, handles, y_mm=1.5, ncol=None, x=0.5, title=None):
    """Key shared by the whole figure, centered under all panels (one row, no frame)."""
    FH = fig.get_size_inches()[1] / MM
    kw = dict(KEY_KW)
    if title: kw.update(title=title, title_fontsize=SMALL_PT, alignment="center")
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(x, y_mm / FH), ncol=ncol or len(handles),
                      handler_map=_arrow_handler(), **kw)


def key_plot(ax, handles=None, loc="upper right", **kw):
    """Key inside a plot (axes with ticks), no frame."""
    k = dict(KEY_KW); k.update(borderaxespad=0.4, columnspacing=1.0); k.update(kw)
    if handles is None: return ax.legend(loc=loc, handler_map=_arrow_handler(), **k)
    return ax.legend(handles=handles, loc=loc, handler_map=_arrow_handler(), **k)


# Burned-in scale bars / labels of the source images (image pixels x0, y0, x1, y1; measured 2026-11-13), hidden with
# solid black boxes (never blurred); the new scale bar is drawn over the bottom-left one (cover point = its top right).
SOURCE_BOXES = {
    "K5b": [("f", 0.70, 0.0, 1.0, 0.145), ("f", 0.0, 0.83, 0.31, 1.0)],
    "W2d": [("p", 0, 388, 114, 430)],
    "G2c": [("p", 738, 796, 848, 824)],
    "N1c": [("p", 0, 536, 100, 592)],
    "R4": [("p", 0, 833, 236, 1024)],
    "R6": [("p", 0, 1791, 659, 2048)],
}


def source_cover(ax, cid, shape):
    """Black boxes over the source image's own scale bar/labels; returns the cover point for scalebar(cover=...)."""
    H, W = shape[:2]; cov = None
    for kind, x0, y0, x1, y1 in SOURCE_BOXES.get(cid, []):
        if kind == "f": x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H
        black_box(ax, x0, y0, x1, y1)
        if x0 <= 1 and y1 >= H - 1: cov = (x1, y0)
    return cov



def boxed(ax):
    """Plot frame: all four spines black (0.6 pt), major and minor ticks inside on all four sides, no grid."""
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("black"); sp.set_linewidth(0.6)
    ax.grid(False)
    ax.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True, color="black")
    ax.tick_params(which="major", length=3.0, width=0.6); ax.tick_params(which="minor", length=1.6, width=0.5)
    return ax
