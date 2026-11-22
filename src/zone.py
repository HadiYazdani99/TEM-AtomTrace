"""Viewing-direction (zone-axis) detection for FCC crystals from digitized atom positions.

The atom positions are drawn as small Gaussians, Fourier transformed, and the strongest lattice spots
(d-spacing in nm, direction) are matched against the FCC fingerprints:
  <110>: two {111} spots, d = a/sqrt3, 70.5 deg apart, plus {002} (d/d111 = 0.866) 54.7 deg from each
  <111>: three {220} spots, d = a/(2 sqrt2), 60 deg apart (six-fold)
  <100>: two {200} spots, d = a/2, 90 deg apart, plus {220} (ratio 0.707) at 45 deg
Angles and spacing ratios identify the zone without knowing the material. With the lattice constant a
the absolute spacing is also checked, which catches a wrong scale (and suggests the corrected px/nm).
For <110> the two {111} layer directions are returned in the app's layer-angle convention.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

TOL_ANG = 5.0      # deg
TOL_RATIO = 0.08   # relative


def lattice_spots(xy, pxnm, n=12, dmin=0.06, dmax=0.6):
    """Strongest Fourier spots of the atom-position pattern: list of (strength, d_nm, angle_deg in 0..180),
    angle = direction of the plane normal in image coordinates (x right, y down)."""
    x = xy[:, 0] - xy[:, 0].min(); y = xy[:, 1] - xy[:, 1].min()
    S = int(2 ** np.ceil(np.log2(max(x.max(), y.max()) + 8)))
    img = np.zeros((S, S)); np.add.at(img, (np.clip(y.astype(int), 0, S - 1), np.clip(x.astype(int), 0, S - 1)), 1.0)
    img = ndi.gaussian_filter(img, 2.0); img -= img.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(img * np.outer(np.hanning(S), np.hanning(S)))))
    c = S // 2; yy, xx = np.mgrid[:S, :S]
    kr = np.hypot(yy - c, xx - c) / S * pxnm                # cycles per nm
    d = 1 / np.maximum(kr, 1e-9)
    F[(d > dmax) | (d < dmin)] = 0
    out = []
    for iy, ix in peak_local_max(F, min_distance=4, num_peaks=4 * n, threshold_rel=0.05):
        kx = (ix - c) / S * pxnm; ky = (iy - c) / S * pxnm
        if ky < 0 or (ky == 0 and kx < 0): continue          # one spot of each +/- pair
        out.append((float(F[iy, ix]), float(1 / np.hypot(kx, ky)), float(np.degrees(np.arctan2(ky, kx)) % 180)))
    out.sort(reverse=True)
    if not out: return []
    top = out[0][0]
    return [(s / top, dd, a) for s, dd, a in out[:n]]


def _adiff(a, b):
    """Smallest angle between two directions (mod 180), 0..90."""
    return abs(((a - b) + 90) % 180 - 90)


def _close(d1, d2, tol=TOL_RATIO):
    return abs(d1 - d2) / ((d1 + d2) / 2) < tol


def _layer_angle(normal_deg):
    """Layer (trace) direction from the plane-normal direction, in the app convention (-90..90]."""
    t = normal_deg - 90.0
    return float(((t + 90) % 180) - 90)


def classify_zone(xy, pxnm, a_nm=None):
    sp = lattice_spots(xy, pxnm)
    cands = []
    n = len(sp)
    for i in range(n):
        for j in range(i + 1, n):
            si, di, ai = sp[i]; sj, dj, aj = sp[j]
            if not _close(di, dj): continue
            ang = _adiff(ai, aj); dm = (di + dj) / 2
            # <110>: {111} pair at 70.5 deg (+ optional {002})
            if abs(ang - 70.53) < TOL_ANG:
                k = [s for s in sp if _close(s[1] / dm, 0.866) and abs(_adiff(s[2], ai) - 54.74) < TOL_ANG + 1 and abs(_adiff(s[2], aj) - 54.74) < TOL_ANG + 1]
                score = si + sj + (0.5 * max(s[0] for s in k) if k else 0)
                cands.append(dict(zone="<110>", score=score, d_key=dm, key_planes="{111}", expected=lambda a: a / np.sqrt(3),
                                  spots=[sp[i], sp[j]] + ([max(k)] if k else []), layer_angles=[_layer_angle(ai), _layer_angle(aj)]))
            # <100>: pair at 90 deg (+ optional partner family at 45 deg)
            if abs(ang - 90) < TOL_ANG:
                k = [s for s in sp if (_close(s[1] / dm, 0.7071) or _close(s[1] / dm, 1.4142)) and abs(_adiff(s[2], ai) - 45) < TOL_ANG + 1]
                small = None
                if k:
                    small = "{200}" if _close(k[0][1] / dm, 0.7071) else "{220}"
                fam = small or "{200}"
                exp = (lambda a: a / 2) if fam == "{200}" else (lambda a: a / (2 * np.sqrt(2)))
                score = si + sj + (0.5 * max(s[0] for s in k) if k else 0)
                cands.append(dict(zone="<100>", score=score, d_key=dm, key_planes=fam, expected=exp,
                                  spots=[sp[i], sp[j]] + ([max(k)] if k else []), layer_angles=[]))
            # <111>: three spots of equal d, 60 deg apart
            if abs(ang - 60) < TOL_ANG:
                k = [s for s in sp if _close(s[1], dm) and abs(_adiff(s[2], ai) - 60) < TOL_ANG and abs(_adiff(s[2], aj) - 60) < TOL_ANG]
                if k:
                    score = si + sj + max(s[0] for s in k)
                    cands.append(dict(zone="<111>", score=score, d_key=dm, key_planes="{220}", expected=lambda a: a / (2 * np.sqrt(2)),
                                      spots=[sp[i], sp[j], max(k)], layer_angles=[]))
    res = dict(spots=[dict(strength=round(s, 3), d_nm=round(d, 4), angle_deg=round(a, 1)) for s, d, a in sp])
    if not cands:
        res.update(zone="unknown", confidence=0.0, message="no FCC <110>, <111> or <100> pattern found in the atom positions")
        return res
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    other = next((c for c in cands[1:] if c["zone"] != best["zone"]), None)
    total = sum(s[0] for s in sp[:6])
    conf = best["score"] / max(total, 1e-9)
    if other is not None: conf *= min(1.0, (best["score"] - other["score"]) / max(best["score"], 1e-9) + 0.5)
    res.update(zone=best["zone"], confidence=round(float(min(conf, 1.0)), 2), key_planes=best["key_planes"],
               d_measured_nm=round(best["d_key"], 4), layer_angles=[round(t, 2) for t in best["layer_angles"]],
               matched_spots=[dict(strength=round(s, 3), d_nm=round(d, 4), angle_deg=round(a, 1)) for s, d, a in best["spots"]])
    if a_nm:
        dexp = float(best["expected"](a_nm)); dev = best["d_key"] / dexp - 1
        res.update(d_expected_nm=round(dexp, 4), deviation_pct=round(100 * dev, 1), lattice_constant_measured_nm=round(a_nm * (1 + dev), 4))
        if abs(dev) > TOL_RATIO:
            res["scale_warning"] = True
            res["suggested_px_per_nm"] = round(pxnm * (1 + dev), 2)
            res["message"] = (f"{best['key_planes']} spacing {best['d_key']:.3f} nm differs from the expected {dexp:.3f} nm by {100 * dev:+.0f} %: "
                              f"check the scale (a pixel size of {pxnm * (1 + dev):.1f} px/nm would match) or the material")
    return res
