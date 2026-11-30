"""Two extra benchmark tests for the paper (2026-11-12), on the same synthetic images as benchmark.py (same seeds/angles).

  sens  : sensitivity of the planar-defect result to the main step-5 parameters (detection + recovery run once per
          image; each parameter varied alone around its automatic default).
  recov : recovery variants near the noise limit (Table S6): "always_drop" (every first-pass column that fails the
          raw-image test is removed, as in an earlier version: drop_unconfirmed = 1, max_drop_frac = 1.0), "keep" (no
          first-pass column is removed: drop_unconfirmed = 0) and "default" (the released default, the retention rule:
          the first-pass columns are kept when the test would remove more than 5% of them, max_drop_frac = 0.05).

    python3 validation/sensitivity.py sens|recov       -> validation/benchmark_out/sensitivity_<test>.json
"""
import io, sys, json, time
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent; APP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "src"))
import benchmark as B
import pipeline as P
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, auto_knobs

SEEDS = range(20)


def make(pxnm, snr, weak, seed, n_layers=40, nx=40):
    rng = np.random.default_rng(seed); theta = float(np.random.default_rng(1000 + seed).uniform(-25, 25))
    signs, events = B.stacking(n_layers, rng); P_nm, lay_t = B.columns(signs, nx)
    t = np.radians(theta); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    Q = (P_nm - P_nm.mean(0)) @ R.T; half = 0.5 * min(np.ptp(P_nm[:, 0]), np.ptp(P_nm[:, 1])) * 0.92
    W = int(2 * half * pxnm); xy = (Q + half) * pxnm
    keep = (xy > -10).all(1) & (xy < W + 10).all(1); xy, lay_t = xy[keep], lay_t[keep]
    amp = np.where(rng.random(len(xy)) < weak, 0.4, 1.0)
    img = B.render(xy, (W, W), 0.22 * B.p_nm * pxnm, amp, rng, snr)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue(), xy, lay_t, events, W


def score_planes(xyp, xy_true, lay_t, events, pxnm, W, knobs):
    """Defect planes (type + layer within 1) found / predicted / correct, with step-5 knobs overridden by `knobs`."""
    nn = B.p_nm * pxnm; inside = lambda q: ((q > nn) & (q < W - nn)).all(1)
    _, _, _, m = B.col_scores(xy_true, xyp, inside, 0.35 * nn, pxnm)
    th = pick_layer_angle(xyp, pxnm)["theta"]; tk = auto_knobs(xyp, th, 3)
    kw = dict(min_abs=tk["min_abs"] * knobs.get("min_abs_f", 1), min_len=max(2, int(round(tk["min_len"] * knobs.get("min_len_f", 1)))),
              period_px=tk["period_px"], theta=th, conf=knobs.get("conf", 0.35), sig_p=knobs.get("sig_p", 2.5))
    st = analyze_array(xyp, pxnm, **kw)
    planes = defect_planes(st, min_atoms=max(3, int(round(tk["min_plane_atoms"] * knobs.get("min_plane_f", 1)))))
    lay_p = st["L"]["layer"]; tl = np.full(len(xyp), np.nan); tl[m[:, 1]] = lay_t[m[:, 0]]
    lmap = {int(l): float(np.median(tl[(lay_p == l) & np.isfinite(tl)])) for l in np.unique(lay_p) if np.isfinite(tl[lay_p == l]).any()}
    def true_layer(l0, l1):
        v = [lmap[l] for l in range(int(np.floor(l0)), int(np.ceil(l1)) + 1) if l in lmap]
        return float(np.mean(v)) if v else np.nan
    name = {1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF"}
    pred = [(name[pl["code"]], true_layer(*pl["layers"])) for pl in planes]
    used, found = set(), 0
    for te, tlv in events:
        for j, (tp, plv) in enumerate(pred):
            if j in used or not np.isfinite(plv): continue
            if abs(plv - tlv) <= 1.0:
                if tp == te: used.add(j); found += 1
                break
    return dict(n=len(events), found=found, pred=len(pred), undet=float(np.mean(np.asarray(st["label"]) == -1)))


def sens():
    conds = [(50, 8.0), (50, 2.0), (100, 1.0), (50, 1.5)]            # SNR_col 34, 8.5, 8.5, 6.4
    variants = {"default": {}, "min_abs x0.75": {"min_abs_f": 0.75}, "min_abs x1.25": {"min_abs_f": 1.25},
                "conf 0.25": {"conf": 0.25}, "conf 0.45": {"conf": 0.45}, "sig_p 2.0": {"sig_p": 2.0}, "sig_p 3.0": {"sig_p": 3.0},
                "n_min x0.67": {"min_len_f": 0.67}, "n_min x1.33": {"min_len_f": 1.33},
                "N_plane x0.67": {"min_plane_f": 0.67}, "N_plane x1.33": {"min_plane_f": 1.33}}
    res = {f"{px}/{snr}": {v: dict(n=0, found=0, pred=0) for v in variants} for px, snr in conds}
    for px, snr in conds:
        for sd in SEEDS:
            png, xy, lay_t, ev, W = make(px, snr, 0.0, sd); s = P.Session(png, "s")
            try:
                d = s.detect({"mask_bar": 0}, 1.0); rc = s.recover(d["pts"], {}, 1.0, {"mask_bar": 0})
            except ValueError: continue
            xyp = np.vstack([rc["base_kept"], rc["recovered"]])
            for v, k in variants.items():
                try: r = score_planes(xyp, xy, lay_t, ev, px, W, k)
                except Exception: r = dict(n=len(ev), found=0, pred=0)
                for f in ("n", "found", "pred"): res[f"{px}/{snr}"][v][f] += r[f]
            print(px, snr, sd, {v: res[f"{px}/{snr}"][v]["found"] for v in ("default", "conf 0.45", "sig_p 3.0")}, flush=True)
    return res


RECOV_VARIANTS = {"always_drop": {"drop_unconfirmed": 1, "max_drop_frac": 1.0},   # Table S6, "always drop"
                  "keep": {"drop_unconfirmed": 0},                              # no first-pass column removed
                  "default": {}}                                                # retention rule (released default)


def recov():
    conds = [(50, 8.0), (100, 2.0), (50, 2.0), (50, 1.5), (100, 0.7), (50, 1.0), (30, 2.0)]   # SNR_col 34, 17, 8.5, 6.4, 6.0, 4.3, 5.1
    out = {}
    for px, snr in conds:
        for weak in (0.0, 0.15):
            key = f"{px}/{snr}/{weak}"; acc = {v: dict(n=0, found=0, pred=0, rec=[], prec=[], rms=[]) for v in RECOV_VARIANTS}
            for sd in SEEDS:
                png, xy, lay_t, ev, W = make(px, snr, weak, sd); s = P.Session(png, "s")
                try: d = s.detect({"mask_bar": 0}, 1.0)
                except ValueError: continue
                nn = B.p_nm * px; inside = lambda q: ((q > nn) & (q < W - nn)).all(1)
                for v, rp in RECOV_VARIANTS.items():
                    rc = s.recover(d["pts"], rp, 1.0, {"mask_bar": 0})
                    xyp = np.vstack([rc["base_kept"], rc["recovered"]])
                    r1, p1, e1, _ = B.col_scores(xy, xyp, inside, 0.35 * nn, px)
                    try: r = score_planes(xyp, xy, lay_t, ev, px, W, {})
                    except Exception: r = dict(n=len(ev), found=0, pred=0)
                    a = acc[v]; a["rec"].append(r1); a["prec"].append(p1); a["rms"].append(e1)
                    for f in ("n", "found", "pred"): a[f] += r[f]
            out[key] = {v: dict(n=a["n"], found=a["found"], pred=a["pred"], rec=float(np.mean(a["rec"])) if a["rec"] else None,
                                prec=float(np.mean(a["prec"])) if a["prec"] else None, rms=float(np.nanmean(a["rms"])) if a["rms"] else None)
                        for v, a in acc.items()}
            print(key, {v: (out[key][v]["found"], out[key][v]["pred"], round(out[key][v]["rec"] or 0, 3)) for v in out[key]}, flush=True)
    return out


if __name__ == "__main__":
    test = sys.argv[1]; t0 = time.time(); (HERE / "benchmark_out").mkdir(exist_ok=True)
    res = sens() if test == "sens" else recov()
    (HERE / "benchmark_out" / f"sensitivity_{test}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("done", test, round(time.time() - t0), "s")
