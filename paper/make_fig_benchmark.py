# Fig. (benchmark): column-position error and defect-typing recall vs column SNR, from
# validation/benchmark_out/summary_full.json (python3 validation/benchmark.py).
# Column SNR = matched-filter SNR of one Gaussian column = SNR_px * sqrt(pi) * sigma_px.
import json
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "validation/benchmark_out/summary_full.json"))
P_NM = 0.357 * np.sqrt(6) / 4
COL = {30: ("#2a78d6", "o"), 50: ("#eb6834", "s"), 100: ("#1baf7a", "^")}
import journal_style as js; js.setup()
import matplotlib._mathtext as _mt; _mt.SHRINK_FACTOR = 0.8                   # SNR_col subscript 6 pt at 7.5 pt
fig, ax = plt.subplots(2, 1, figsize=(js.W1, 5.2))   # single column (90 mm), panels stacked
for px, (c, mk) in COL.items():
    R = sorted([d for d in S if d["pxnm"] == px and d["weak"] == 0 and np.isfinite(d["snr"])], key=lambda d: d["snr"])
    csnr = np.array([d["snr"] * np.sqrt(np.pi) * 0.22 * P_NM * px for d in R])
    rms = np.array([d["rec_rms_pm"] for d in R])
    n = np.array([sum(d[f"n_{t}"] for t in ("CTB", "ISF", "ESF")) for d in R])
    rec = np.array([sum(d[f"{t}_recall"] * d[f"n_{t}"] for t in ("CTB", "ISF", "ESF")) for d in R]) / n
    ok = np.isfinite(rms)
    ax[0].plot(csnr[ok], rms[ok], "-", c=c, lw=1.2, marker=mk, ms=4.5, mec="white", mew=.6)
    ax[1].plot(csnr, rec, "-", c=c, lw=1.2, marker=mk, ms=4.5, mec="white", mew=.6)
for a in ax:
    a.set_xscale("log"); a.set_xlabel("Column SNR, SNR$_\\mathrm{col}$")
    a.axvspan(1, 4.0, color="#bbb", alpha=.25, lw=0); js.boxed(a)
ax[0].set_yscale("log"); ax[0].set_ylabel("Column position rms error (pm)")
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
for a_ in ax:
    a_.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); a_.xaxis.set_major_formatter(FormatStrFormatter("%g"))
ax[0].yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); ax[0].yaxis.set_major_formatter(FormatStrFormatter("%g")); ax[0].yaxis.set_minor_locator(NullLocator())
ax[1].set_ylabel("Fraction of planar defects found"); ax[1].set_ylim(-0.03, 1.05)
js.panel(ax[0], "a", "Position error")
js.panel(ax[1], "b", "Defect typing recall")
ax[1].text(1.1, 0.45, "breakdown,\nSNR$_\\mathrm{col}$\nbelow about 4", fontsize=7, color="black")
xs_ = np.logspace(np.log10(2.5), np.log10(80), 50)
ax[0].plot(xs_, 120 / xs_, ls=":", c="black", lw=1.0); ax[0].plot(xs_, 96 / xs_, ls="--", c="black", lw=1.0)
h = [js.line(c, f"{px} px/nm", marker=mk) for px, (c, mk) in COL.items()]
h += [js.line("black", "fit, 120 pm / SNR$_\\mathrm{col}$", lw=1.0, ls=":"), js.line("black", "Cramér-Rao bound,\n96 pm / SNR$_\\mathrm{col}$", lw=1.0, ls="--")]
js.key_plot(ax[0], h, loc="lower left", title="images without weak columns", title_fontsize=7, alignment="left")
ax[0].set_ylim(0.55, 60)
fig.tight_layout(); js.save(fig, "fig_benchmark", 8)
for px in COL:
    for d in S:
        if d["pxnm"] == px and d["weak"] == 0 and np.isfinite(d["snr"]):
            print(px, d["snr"], round(d["snr"] * np.sqrt(np.pi) * 0.22 * P_NM * px, 2), round(d["rec_rms_pm"], 1) if d["rec_rms_pm"] == d["rec_rms_pm"] else None)
