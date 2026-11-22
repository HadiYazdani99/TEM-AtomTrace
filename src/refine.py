"""Iterative, label-free improvements to atom detection.

iter1: windowed Bragg filter  -> denoised, lattice-only image -> peaks -> compare to baseline
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import feature


def windowed_bragg(x, spacing, win=None, step=None, n_spots=14, spot_sigma=1.3, rel_thr=0.08):
    """Local Fourier filtering. In every overlapping window keep only the strongest
    Fourier spots (the local lattice), inverse-transform, overlap-add with a Hann taper."""
    win = win or int(round(7 * spacing)) // 2 * 2
    pad = win // 2
    x = np.pad(x, pad, mode="reflect")
    H, W = x.shape
    step = step or win // 4
    hann = np.outer(np.hanning(win), np.hanning(win))
    out = np.zeros_like(x)
    wsum = np.zeros_like(x)
    ky = np.fft.fftfreq(win)[:, None] * win
    kx = np.fft.fftfreq(win)[None, :] * win
    kr = np.hypot(ky, kx)
    kmin = 0.45 * win / spacing  # ignore everything slower than ~2 spacings
    kmax = 3.2 * win / spacing    # and faster than ~1/3 spacing (pure noise)
    ring = (kr > kmin) & (kr < kmax)
    ys = list(range(0, H - win + 1, step))
    xs = list(range(0, W - win + 1, step))
    if ys[-1] != H - win: ys.append(H - win)
    if xs[-1] != W - win: xs.append(W - win)
    for y in ys:
        for xx in xs:
            p = x[y:y + win, xx:xx + win]
            p = (p - p.mean()) * hann
            F = np.fft.fft2(p)
            mag = np.abs(F) * ring
            sm = ndi.maximum_filter(mag, size=3)
            pk = np.argwhere((mag == sm) & (mag > rel_thr * mag.max()))
            if len(pk) == 0:
                continue
            order = np.argsort(-mag[pk[:, 0], pk[:, 1]])[:n_spots]
            M = np.zeros((win, win))
            for (iy, ix) in pk[order]:
                dy = (np.arange(win)[:, None] - iy + win // 2) % win - win // 2
                dx = (np.arange(win)[None, :] - ix + win // 2) % win - win // 2
                M = np.maximum(M, np.exp(-(dy ** 2 + dx ** 2) / (2 * spot_sigma ** 2)))
            rec = np.fft.ifft2(F * M).real
            out[y:y + win, xx:xx + win] += rec * hann
            wsum[y:y + win, xx:xx + win] += hann ** 2
    res = out / np.maximum(wsum, 1e-6)
    return res[pad:-pad, pad:-pad]


def peaks_on(img, spacing, mask, min_dist_f=0.5, thr_rel=0.25):
    loc = np.sqrt(ndi.gaussian_filter(img ** 2, spacing * 3)) + 1e-9
    n = img / loc
    pts = feature.peak_local_max(
        n, min_distance=max(2, int(round(spacing * min_dist_f))),
        threshold_abs=thr_rel, exclude_border=int(spacing * 0.4))
    pts = pts[~mask[pts[:, 0], pts[:, 1]]].astype(float)
    return pts[:, ::-1], n  # (x, y)


def match(a, b, tol):
    """For each point in a, is there a point of b within tol?  -> bool array."""
    if len(b) == 0:
        return np.zeros(len(a), bool)
    d, _ = cKDTree(b).query(a)
    return d <= tol


def contrast_z(im, pts, sp, r_in=0.25, ring=(0.5, 0.75)):
    """Raw-image evidence for a column at each point (x,y).
    z = (mean inside disc - mean in surrounding ring) / expected noise of that difference.
    Noise sigma = robust std of the high-passed raw image in a local neighbourhood."""
    hp = im - ndi.gaussian_filter(im, 1.2)
    sig = np.sqrt(ndi.gaussian_filter(hp ** 2, sp * 1.5))      # local noise sigma map
    R = int(np.ceil(ring[1] * sp)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    din, dring = rr <= r_in * sp, (rr >= ring[0] * sp) & (rr <= ring[1] * sp)
    nin, nring = din.sum(), dring.sum()
    H, W = im.shape
    z = np.full(len(pts), np.nan)
    for k, (x, y) in enumerate(pts):
        i, j = int(round(y)), int(round(x))
        if i - R < 0 or j - R < 0 or i + R >= H or j + R >= W:
            continue
        p = im[i - R:i + R + 1, j - R:j + R + 1]
        c = p[din].mean() - p[dring].mean()
        z[k] = c / (sig[i, j] * np.sqrt(1 / nin + 1 / nring) + 1e-9)
    return z
