"""Parameterised detection pipeline for the GUI (every knob is an argument).

Same algorithms as src/atoms.py + src/refine.py (validated), but with all constants exposed.
With the default parameters, the GUI and the batch scripts give identical results.
"""
import io, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import feature
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import atoms as A
from refine import windowed_bragg, contrast_z

DETECT_DEFAULTS = dict(
    spacing_px=0.0,       # 0 = auto (autocorrelation); else lattice period in px
    smooth_f=0.18,        # noise-smoothing sigma  (x spacing)
    bg_f=0.9,             # background-removal sigma (x spacing)
    norm_f=3.0,           # local-contrast normalisation window (x spacing)
    thresh_rel=0.15,      # peak threshold, fraction of max normalized response
    thresh_abs=0.30,      # + absolute offset
    min_dist_f=0.45,      # min distance between peaks (x spacing)
    border_f=0.5,         # ignore this margin at image edge (x spacing)
    refine=1, refine_f=0.4,   # center-of-mass sub-pixel refinement radius (x spacing)
    min_nb=3, nb_radius_f=1.6,  # isolated-peak filter: >= min_nb neighbors within radius
    invert=0,             # 1 = atomic columns are dark (e.g. bright-field / HRTEM): analyze the inverted image
    mask_bar=1,           # blank the scale bar + label
)
RECOVER_DEFAULTS = dict(
    win_sp=4.5, n_spots=20, spot_sigma=1.3, rel_thr=0.08,   # windowed Bragg filter
    pk_thr=0.25, pk_min_dist_f=0.5,                          # peaks on the filtered image
    zmin=3.0,                                                # raw-image evidence threshold
    dup_f=0.6,                                               # reject candidates closer than this x spacing
    drop_unconfirmed=1,                                      # drop baseline atoms the filter/z-test don't confirm ...
    max_drop_frac=0.05,                                      # ... unless more than this fraction would be dropped (noisy image:
                                                             #     the z test then removes real columns too, so all are kept)
)


def wide_gaussian(x, sigma):
    """Gaussian blur. For very wide kernels (sigma >= 128 px, large images with big atom spacing such as R5/R6) the
    smooth result is computed on a block-averaged copy and interpolated back: ~3-5x faster, same atoms. Narrower
    kernels (all normal images) use the exact filter, so their results are unchanged."""
    k = int(sigma // 16)
    if k < 8: return ndi.gaussian_filter(x, sigma)
    h, w = x.shape; H, W = -(-h // k) * k, -(-w // k) * k
    sm = np.pad(x, ((0, H - h), (0, W - w)), mode="reflect").reshape(H // k, k, W // k, k).mean((1, 3))
    return ndi.zoom(ndi.gaussian_filter(sm, sigma / k), k, order=1, grid_mode=True, mode="nearest")[:h, :w]


def _num(d, defaults):
    """Merge user params over defaults, casting to the default's type."""
    out = dict(defaults)
    for k, v in (d or {}).items():
        if k in out and v is not None and v != "":
            out[k] = int(float(v)) if isinstance(defaults[k], int) else float(v)
    return out


class Session:
    def __init__(self, raw_bytes, name="image"):
        im = Image.open(io.BytesIO(raw_bytes))
        native = np.array(im)
        arr = native
        if arr.ndim == 3:
            arr = arr[..., :3].mean(-1)
        arr = arr.astype(np.float64)
        bad = ~np.isfinite(arr)
        if arr.ndim != 2 or min(arr.shape) < 32:
            raise ValueError("the image is smaller than 32 x 32 pixels")
        if bad.any():          # NaN / inf pixels (floating-point TIFF): replaced by the median so display and filters stay finite
            if bad.all(): raise ValueError("the image has no finite pixel values")
            arr = arr.copy(); arr[bad] = np.median(arr[~bad])
        self.raw = arr         # as loaded (display always uses this)
        bits = getattr(im, "tag_v2", {}).get(258, ()) if im.format == "TIFF" else ()       # TIFF BitsPerSample: a 16-bit RGB file is decoded to 8 bit
        deep = native.dtype != np.uint8 or any(int(b) > 8 for b in (bits if isinstance(bits, (tuple, list)) else (bits,)))
        self.bar_img = A.bar_search_image(arr, eight_bit=not deep)   # 8-bit intensity scale for the scale-bar search (deeper files rescaled)
        self.gray = arr        # analyzed image (inverted when params invert = 1)
        self._inv = 0
        self.name = name
        self.shape = arr.shape
        lo, hi = np.percentile(arr, [0.5, 99.5])
        disp = np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1)
        buf = io.BytesIO(); Image.fromarray((disp * 255).astype(np.uint8)).save(buf, "PNG")
        self.display_png = buf.getvalue()
        self._bar = {}
        self.rect = None      # extra ignore-rectangle [x0,y0,x1,y1] in px (e.g. around a hand-drawn scale line)
        self._bragg = {}
        self._bp = {}
        self._norm = {}

    # --- scale bar -------------------------------------------------------------------------
    def bar(self, scale_nm):
        """Locate the white scale bar. Returns dict(len_px, mask, bbox) or None."""
        key = float(scale_nm)
        if key not in self._bar:
            try:
                pxnm, mask, (yb, x0, x1) = A.find_scale_bar(self.bar_img, key)
                ln = x1 - x0
                self._bar[key] = dict(len_px=int(ln), mask=mask, bbox=[int(x0), int(yb), int(x1)]) if ln >= 20 else None
            except Exception:
                self._bar[key] = None
        return self._bar[key]

    def masks(self, scale_nm, use):
        b = self.bar(scale_nm) if use else None
        mask = b["mask"].copy() if b else np.zeros(self.shape, bool)
        if use and self.rect:
            x0, y0, x1, y1 = [int(round(v)) for v in self.rect]
            mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        return mask, b

    def spacing(self, mask):
        return float(A.estimate_spacing(self.gray, mask))

    # --- baseline ----------------------------------------------------------------------------
    def _bandpass(self, mask, sp, p):
        key = (round(sp, 3), p["smooth_f"], p["bg_f"], hash(mask.tobytes()))
        if key not in self._bp:
            x = self.gray.copy(); x[mask] = np.median(x[~mask]) if (~mask).any() else x.mean()
            bp = ndi.gaussian_filter(x, sp * p["smooth_f"]) - ndi.gaussian_filter(x, sp * p["bg_f"])
            self._bp = {key: (x, bp)}
        return self._bp[key]

    def _set_invert(self, inv):
        """Analyze the inverted image when columns are dark. Caches are cleared when the choice changes."""
        inv = int(bool(inv))
        if inv != self._inv:
            self.gray = (self.raw.max() + self.raw.min()) - self.raw if inv else self.raw
            self._inv = inv; self._bp = {}; self._bragg = {}; self._norm = {}

    def detect(self, params, scale_nm=2.0):
        p = _num(params, DETECT_DEFAULTS); self._set_invert(p["invert"])
        mask, bar = self.masks(scale_nm, p["mask_bar"])
        sp = p["spacing_px"] or self.spacing(mask)
        x, bp = self._bandpass(mask, sp, p)
        key = (round(sp, 3), p["smooth_f"], p["bg_f"], p["norm_f"], hash(mask.tobytes()))
        if key not in self._norm:
            self._norm = {key: bp / (np.sqrt(wide_gaussian(bp ** 2, sp * p["norm_f"])) + 1e-6)}
        n = self._norm[key]
        pts = feature.peak_local_max(
            n, min_distance=max(2, int(round(sp * p["min_dist_f"]))),
            threshold_abs=p["thresh_rel"] * n.max() + p["thresh_abs"], exclude_border=int(sp * p["border_f"]))
        if len(pts) == 0:
            return dict(pts=np.zeros((0, 2)), spacing=sp, bar=bar, mask=mask)
        pts = pts[~mask[pts[:, 0], pts[:, 1]]].astype(float)
        if p["refine"] and len(pts):
            pts = A.refine_com(bp, pts, max(1, int(round(sp * p["refine_f"]))))
        if len(pts) > 3 and p["min_nb"] > 0:
            t = cKDTree(pts)
            nb = np.array([len(t.query_ball_point(q, p["nb_radius_f"] * sp)) - 1 for q in pts])
            pts = pts[nb >= p["min_nb"]]
        return dict(pts=pts[:, ::-1], spacing=sp, bar=bar, mask=mask)      # (x, y)

    # --- missed-atom recovery -----------------------------------------------------------------
    def _filtered(self, mask, sp, r):
        key = (round(sp, 2), r["win_sp"], r["n_spots"], r["spot_sigma"], r["rel_thr"], hash(mask.tobytes()))
        if key not in self._bragg:
            x = self.gray.copy(); x[mask] = np.median(x[~mask])
            win = int(round(r["win_sp"] * sp)) // 2 * 2
            self._bragg = {key: windowed_bragg(x - ndi.gaussian_filter(x, sp * 1.5), sp, win=win,
                                               n_spots=int(r["n_spots"]), spot_sigma=r["spot_sigma"], rel_thr=r["rel_thr"])}
        return self._bragg[key]

    def recover(self, base_xy, params, scale_nm=2.0, dparams=None):
        r = _num(params, RECOVER_DEFAULTS)
        d = _num(dparams, DETECT_DEFAULTS); self._set_invert(d["invert"])
        mask, _ = self.masks(scale_nm, d["mask_bar"])
        sp = d["spacing_px"] or self.spacing(mask)
        x, bp = self._bandpass(mask, sp, d)
        filt = self._filtered(mask, sp, r)
        loc = np.sqrt(ndi.gaussian_filter(filt ** 2, sp * 3)) + 1e-9
        n = filt / loc
        new = feature.peak_local_max(n, min_distance=max(2, int(round(sp * r["pk_min_dist_f"]))),
                                     threshold_abs=r["pk_thr"], exclude_border=int(sp * 0.4))
        new = new[~mask[new[:, 0], new[:, 1]]].astype(float)
        new = A.refine_com(bp, new, max(1, int(round(sp * d["refine_f"]))))[:, ::-1] if len(new) else np.zeros((0, 2))
        base = np.asarray(base_xy, float).reshape(-1, 2)
        tol = 0.35 * sp
        zb = np.nan_to_num(contrast_z(self.gray, base, sp), nan=99.0)
        zn = np.nan_to_num(contrast_z(self.gray, new, sp), nan=-99.0)
        near = lambda a, b: (cKDTree(b).query(a)[0] <= tol) if len(b) else np.zeros(len(a), bool)
        confirmed = near(base, new) & (zb >= r["zmin"])
        keep_base = confirmed if r["drop_unconfirmed"] else np.ones(len(base), bool)
        if r["drop_unconfirmed"] and len(base) and (~confirmed).mean() > r["max_drop_frac"]:
            keep_base = np.ones(len(base), bool)          # retention rule: too many would go -> keep the first-pass columns
        cand = ~near(new, base)
        ok = cand & (zn >= r["zmin"])
        acc = list(base[keep_base]); newacc = np.zeros(len(new), bool)
        for i in np.argsort(-zn):
            if not ok[i]: continue
            dd = cKDTree(np.array(acc)).query(new[i])[0] if acc else 1e9
            if dd >= r["dup_f"] * sp:
                newacc[i] = True; acc.append(new[i])
        return dict(base_kept=base[keep_base], base_dropped=base[~keep_base], recovered=new[newacc],
                    rejected=new[cand & ~newacc], spacing=sp)

    # --- previews --------------------------------------------------------------------------
    def preview(self, kind, dparams, rparams, scale_nm):
        d = _num(dparams, DETECT_DEFAULTS); r = _num(rparams, RECOVER_DEFAULTS); self._set_invert(d["invert"])
        mask, _ = self.masks(scale_nm, d["mask_bar"])
        sp = d["spacing_px"] or self.spacing(mask)
        if kind == "bandpass":
            _, im = self._bandpass(mask, sp, d)
        elif kind == "normalized":
            _, bp = self._bandpass(mask, sp, d)
            im = bp / (np.sqrt(wide_gaussian(bp ** 2, sp * d["norm_f"])) + 1e-6)      # same normalisation as detect()
        elif kind == "bragg":
            im = self._filtered(mask, sp, r)
        elif kind in ("original", "raw", "gray"):
            im = self.gray
        else:
            raise ValueError("unknown preview kind '%s' (use bandpass, normalized or bragg)" % kind)
        lo, hi = np.percentile(im, [1, 99.5])
        out = np.clip((im - lo) / max(hi - lo, 1e-9), 0, 1)
        buf = io.BytesIO(); Image.fromarray((out * 255).astype(np.uint8)).save(buf, "PNG")
        return buf.getvalue()
