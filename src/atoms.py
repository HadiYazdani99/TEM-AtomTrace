"""Unsupervised atom-column detection for atomic-resolution TEM/STEM images.

Pipeline (no training, no labels): load -> find scale bar -> mask it ->
background subtraction -> estimate lattice spacing from autocorrelation ->
band-pass (DoG) -> local maxima -> sub-pixel refinement (center of mass).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import io, feature


def load_gray(path):
    im = io.imread(path)
    if im.ndim == 3:
        im = im[..., :3].mean(-1)
    return im.astype(np.float64)


def bar_search_image(gray, eight_bit):
    """Image on the 8-bit intensity scale (0..255) on which the white scale bar is searched.

    gray is the gray image as analyzed (float, finite). 8-bit files (eight_bit True) are used as they are. Other bit
    depths (16-bit and floating-point TIFF, 1-bit images) are mapped linearly from their own minimum..maximum to
    0..255, so that the white threshold of find_scale_bar means the same thing for every file type. Only the bar
    search uses this image; the column analysis keeps the original values."""
    a = np.asarray(gray, np.float64)
    if eight_bit: return a
    lo, hi = a.min(), a.max()
    if not (hi > lo): return np.zeros(a.shape)                  # flat image: nothing can be a bar
    return (a - lo) / (hi - lo) * 255.0


def find_scale_bar(im, scale_nm):
    """Locate the white scale bar in the bottom-left; return (px_per_nm, mask, bbox).
    im is on the 8-bit intensity scale (see bar_search_image); white = 225 or more."""
    h, w = im.shape
    sub = im[int(0.80 * h):, : int(0.40 * w)]
    if sub.size == 0 or sub.max() <= sub.min():                 # flat search region (also an all-white one): no bar
        return 0.0, np.zeros_like(im, bool), (int(0.80 * h), 0, 0)
    white = sub >= 225
    # longest horizontal run of white pixels = the bar
    best = (0, 0, 0, 0)
    for r in range(white.shape[0]):
        row = np.r_[0, white[r].astype(int), 0]
        d = np.diff(row)
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(s):
            k = np.argmax(e - s)
            if e[k] - s[k] > best[0]:
                best = (e[k] - s[k], r, s[k], e[k])
    length, r, x0, x1 = best
    y_off = int(0.80 * h)
    mask = np.zeros_like(im, bool)
    # mask only the bar and its label text (box just above/around the bar)
    yb = y_off + r
    mask[max(0, yb - 75): yb + 20, : x1 + 25] = True
    return length / scale_nm, mask, (y_off + r, x0, x1)


def estimate_spacing(im, mask):
    """Dominant nearest-neighbor period (px) from the autocorrelation of the image.

    Strong, single-orientation lattices give clear autocorrelation peaks (fixed threshold 0.05, the
    original behavior). Images made of slightly rotated lattice patches give weak peaks, so if none
    reach 0.05 the threshold adapts to the image's own noise floor (median + 6 robust sigma)."""
    x = im.copy()
    x[mask] = x[~mask].mean()
    x = x - ndi.gaussian_filter(x, 25)
    win = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    F = np.fft.fft2(x * win)
    ac = np.fft.fftshift(np.fft.ifft2(np.abs(F) ** 2).real)
    ac /= ac.max()
    ac = ndi.gaussian_filter(ac, 1.0)
    c = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    r = np.hypot(yy - c[0], xx - c[1])

    def nearest(thr, dmin):
        pk = feature.peak_local_max(ac, min_distance=3, threshold_abs=thr, exclude_border=False)
        d = np.hypot(pk[:, 0] - c[0], pk[:, 1] - c[1])
        d = d[d > dmin]
        return float(np.min(d)) if len(d) else None

    v = nearest(0.05, 3)
    if v is not None:
        return v
    ring = ac[(r > 6) & (r < min(ac.shape) / 4)]
    med = np.median(ring); sig = 1.4826 * np.median(np.abs(ring - med))
    v = nearest(max(0.008, med + 6 * sig), 6)
    if v is not None:
        return v
    v = ring_period(x, win)
    if v is None:
        raise ValueError("could not measure the lattice spacing automatically; untick 'Lattice spacing: auto' and set it by hand")
    return v


def ring_period(x, win, pmin=8, pmax=150, min_strength=1.5):
    """Last resort: period of the strongest ring in the azimuthally averaged power spectrum (ignores
    orientation, so it works for patchwork lattices). On images where the autocorrelation works this
    agrees with it to ~2% (median ratio 0.98)."""
    P = np.abs(np.fft.fftshift(np.fft.fft2(x * win))) ** 2
    H, W = P.shape; n = max(H, W)
    yy, xx = np.indices(P.shape)
    # radial frequency in units of 1/n px: each axis is scaled by its own length, so that a rectangular image gives the
    # same period as a square one (for a square image both factors are exactly 1 and nothing changes)
    r = np.hypot((yy - H // 2) * (n / H), (xx - W // 2) * (n / W)).astype(int)
    prof = np.bincount(r.ravel(), P.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    kmax = n // 2
    prof = prof[:kmax]
    z = np.log(prof + 1e-12) - ndi.gaussian_filter1d(np.log(prof + 1e-12), 12)
    lo, hi = int(np.ceil(n / pmax)), int(n / pmin)
    hi = min(hi, len(z))
    if hi <= lo: return None
    k = lo + int(np.argmax(z[lo:hi]))
    return float(n / k) if z[k] >= min_strength else None


def detect_atoms(im, mask, spacing=None, thresh_rel=0.15):
    if spacing is None:
        spacing = estimate_spacing(im, mask)
    x = im.copy()
    x[mask] = np.median(x[~mask])
    # band-pass: remove slow background, suppress noise
    sig_hi = spacing * 0.18
    sig_lo = spacing * 0.9
    bp = ndi.gaussian_filter(x, sig_hi) - ndi.gaussian_filter(x, sig_lo)
    # local contrast normalisation so dim regions are not lost
    loc_std = np.sqrt(ndi.gaussian_filter(bp ** 2, spacing * 3)) + 1e-6
    n = bp / loc_std
    pts = feature.peak_local_max(
        n, min_distance=max(2, int(round(spacing * 0.45))),
        threshold_abs=thresh_rel * n.max() + 0.3, exclude_border=int(spacing * 0.5))
    keep = ~mask[pts[:, 0], pts[:, 1]]
    pts = pts[keep].astype(float)
    pts = refine_com(bp, pts, int(round(spacing * 0.4)))
    pts = regularity_filter(pts, spacing)
    return pts[:, ::-1], spacing, n  # (x, y)


def refine_com(img, pts, r):
    """Iterated center-of-mass on the positive part of the band-passed image."""
    out = pts.copy()
    h, w = img.shape
    for i, (y, x) in enumerate(pts):
        for _ in range(3):
            y0, x0 = int(round(y)), int(round(x))
            ya, yb = max(0, y0 - r), min(h, y0 + r + 1)
            xa, xb = max(0, x0 - r), min(w, x0 + r + 1)
            patch = np.clip(img[ya:yb, xa:xb], 0, None)
            if patch.sum() <= 0:
                break
            yy, xx = np.mgrid[ya:yb, xa:xb]
            y, x = (patch * yy).sum() / patch.sum(), (patch * xx).sum() / patch.sum()
        out[i] = (y, x)
    return out


def regularity_filter(pts, spacing, min_nb=3):
    """Drop isolated peaks (vacuum/noise): a real column has several neighbors
    at roughly one lattice spacing. Iterate once so edge atoms survive."""
    from scipy.spatial import cKDTree
    t = cKDTree(pts)
    nb = np.array([len(t.query_ball_point(p, 1.6 * spacing)) - 1 for p in pts])
    return pts[nb >= min_nb]
