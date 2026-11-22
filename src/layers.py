"""Group digitized atoms into atomic layers (rows) and measure inter-layer lateral shifts."""
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent


def load(n, tag="iter3"):
    return np.loadtxt(R / f"data/out/iter/{n}_{tag}_atoms.csv", delimiter=",", skiprows=1)


def _sharpness(xy, th):
    """How sharply the atoms line up into rows when rotated by th degrees (variance of a 1-px histogram of y')."""
    t = np.deg2rad(th); yp = -xy[:, 0] * np.sin(t) + xy[:, 1] * np.cos(t)
    h, _ = np.histogram(yp, bins=np.arange(yp.min(), yp.max(), 1.0))
    return h.var()


def best_angle(xy, rng=90.0, prefer=12.0, prefer_ratio=0.9, step=0.25):
    """Layer angle in degrees. Searches -rng..+rng. The near-horizontal best (within +-prefer) is kept
    when it is at least prefer_ratio as sharp as the global best, so images whose layers are almost
    horizontal give the same angle as the old +-12 deg search. rng <= prefer = old behaviour."""
    ths = np.arange(-rng, rng + 0.01, step)
    S = np.array([_sharpness(xy, t) for t in ths])
    near = np.abs(ths) <= prefer
    if rng <= prefer or (near.any() and S[near].max() >= prefer_ratio * S.max()):
        return float(ths[near][np.argmax(S[near])])
    return float(ths[np.argmax(S)])


def angle_candidates(xy, top=5, step=0.5):
    """Local maxima of the row-sharpness curve over -90..90 deg, strongest first (angle, sharpness, relative)."""
    from scipy.signal import find_peaks
    ths = np.arange(-90, 90 + 0.01, step)
    S = np.array([_sharpness(xy, t) for t in ths])
    Sx = np.r_[S, S[1:]]; tx = np.r_[ths, ths[1:] + 180]               # the curve repeats every 180 deg: wrap so peaks at the ends are found
    pk, _ = find_peaks(Sx, prominence=0.05 * S.max())
    out = {}
    for i in pk:
        ang = ((tx[i] + 90) % 180) - 90
        out[round(float(ang), 2)] = float(Sx[i])
    c = sorted(out.items(), key=lambda kv: -kv[1])[:top]
    return [dict(angle=a, sharpness=v, rel=v / S.max()) for a, v in c]


def row_spacing(yp):
    h, _ = np.histogram(yp, bins=np.arange(yp.min(), yp.max() + 1, 1.0))
    f = np.abs(np.fft.rfft(h - h.mean())); k = np.argmax(f[3:]) + 3
    return len(h) / k


def assign_layers(xy, deg_poly=3, iters=4, theta=None):
    """Rotate so layers are horizontal, then give every atom an integer layer index.
    A smooth baseline g(x) (polynomial) absorbs slight bending/drift of layers."""
    th = best_angle(xy) if theta is None else float(theta); t = np.deg2rad(th)
    xp = xy[:, 0] * np.cos(t) + xy[:, 1] * np.sin(t)
    yp = -xy[:, 0] * np.sin(t) + xy[:, 1] * np.cos(t)
    d = row_spacing(yp)
    g = np.zeros_like(yp)
    for _ in range(iters):
        res = yp - g
        # phase of each atom within a row period; pick offset where rows sit
        ph = np.angle(np.exp(2j * np.pi * res / d).mean())
        off = ph / (2 * np.pi) * d
        idx = np.round((res - off) / d)
        resid = res - off - idx * d
        # fit baseline to the residual (smooth in x), keep it small
        c = np.polyfit(xp / xp.max(), resid, deg_poly)
        g = g + np.polyval(c, xp / xp.max())
    res = yp - g
    ph = np.angle(np.exp(2j * np.pi * res / d).mean()); off = ph / (2 * np.pi) * d
    idx = np.round((res - off) / d).astype(int)
    idx -= idx.min()
    return dict(theta=th, xp=xp, yp=yp, d=d, layer=idx, resid=res - off - idx * d)


def layer_period(L):
    ps = []
    for l in range(L["layer"].max() + 1):
        x = np.sort(L["xp"][L["layer"] == l])
        if len(x) > 5: ps.append(np.median(np.diff(x)))
    return float(np.median(ps))


def shifts_to_next(L, p):
    """For every atom in layer l: signed lateral shift (in units of p, in (-.5,.5]) to the
    nearest atom of layer l+1 (NaN if none close).  Uses the atom's x only (layers are edge-on)."""
    xp, lay = L["xp"], L["layer"]
    nl = lay.max() + 1
    out = np.full(len(xp), np.nan)
    by = [np.where(lay == l)[0] for l in range(nl)]
    for l in range(nl - 1):
        ia, ib = by[l], by[l + 1]
        if len(ia) == 0 or len(ib) == 0: continue
        xb = xp[ib]; order = np.argsort(xb); xb = xb[order]
        for i in ia:
            k = np.searchsorted(xb, xp[i])
            cands = xb[max(0, k - 2):k + 2]
            if len(cands) == 0: continue
            dx = cands - xp[i]
            # nearest after wrapping by period p (the nearest atom of the shifted sublattice)
            dxw = (dx + p / 2) % p - p / 2
            j = np.argmin(np.abs(dx - np.round(dx / p) * p)) if False else np.argmin(np.abs(dxw))
            out[i] = dxw[j] / p
    return out


def shifts_to_prev(L, p):
    """Like shifts_to_next but towards layer l-1 (signed shift of the nearest atom below minus this atom)."""
    xp, lay = L["xp"], L["layer"]
    out = np.full(len(xp), np.nan)
    nl = lay.max() + 1
    by = [np.where(lay == l)[0] for l in range(nl)]
    for l in range(1, nl):
        ia, ib = by[l], by[l - 1]
        if len(ia) == 0 or len(ib) == 0: continue
        xb = np.sort(xp[ib])
        for i in ia:
            k = np.searchsorted(xb, xp[i]); c = xb[max(0, k - 2):k + 2]
            if len(c) == 0: continue
            dxw = ((c - xp[i]) + p / 2) % p - p / 2
            out[i] = dxw[np.argmin(np.abs(dxw))] / p
    return out
