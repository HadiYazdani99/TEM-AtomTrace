"""Local web server for the TEM-AtomTrace GUI (adds incoherent boundaries and dislocations).

    python3 server.py                # then open http://127.0.0.1:8766  (start.command / start.bat do this for you;
                                     # --no-browser: do not open the page, PORT=<n>: another port)
Images stay on this machine. State lives in memory only (refresh = start over).
"""
import os, sys, uuid, threading, webbrowser, traceback, html
from pathlib import Path
import numpy as np
from flask import Flask, request, jsonify, send_file, send_from_directory, abort, Response
from werkzeug.exceptions import HTTPException
import io

HERE = Path(__file__).resolve().parent
ROOT = HERE   # standalone release: there is no project data/raw folder, so the "samples" list is empty
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "src"))
import pipeline as P
from zone import classify_zone
import lattice3 as L3
from stacking import analyze_array, defect_planes, NAMES, auto_knobs, candidate_info, twin_spacings, layer_spacing_check
from stack_angle import pick_layer_angle

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@app.errorhandler(Exception)
def on_error(e):
    """Show the real reason in the page instead of Flask's generic 'internal error'."""
    if isinstance(e, HTTPException):
        return e
    traceback.print_exc()
    return Response("<p>%s: %s</p>" % (type(e).__name__, html.escape(str(e))), status=500, mimetype="text/html")


SESSIONS = {}
LOCK = threading.Lock()        # one heavy computation at a time
SLOCK = threading.Lock()       # the table of open images only, so that an image is served while a computation runs
MAX_SESSIONS = 6


def _store(s):
    """Add an image to the table; a full table drops the image that was used least recently."""
    sid = uuid.uuid4().hex[:10]
    with SLOCK:
        if len(SESSIONS) >= MAX_SESSIONS: SESSIONS.pop(next(iter(SESSIONS)))
        SESSIONS[sid] = s
    return sid


def get(sid):
    with SLOCK:
        s = SESSIONS.pop(sid, None)
        if s is not None: SESSIONS[sid] = s           # most recently used last
    if s is None: abort(404, "unknown image id (server restarted, or more than %d images opened since) - load the image again" % MAX_SESSIONS)
    return s


def _body():
    """JSON body of a POST as a dict; anything else is a client error (400), not a server fault."""
    j = request.get_json(silent=True)
    if j is None and not request.get_data(): return {}
    if not isinstance(j, dict): abort(400, "the request body must be a JSON object")
    return j


def _positive(v, what, default=None):
    """Finite number > 0, or a 400 error that names the field."""
    if v in (None, "") and default is not None: return float(default)
    try: x = float(v)
    except (TypeError, ValueError, OverflowError): x = float("nan")
    if not (np.isfinite(x) and x > 0): abort(400, "%s must be a number greater than zero" % what)
    return x


def _obj(v, what):
    """Optional settings object of a request: a JSON object (or nothing)."""
    if v is None: return {}
    if not isinstance(v, dict): abort(400, "%s must be a JSON object" % what)
    return v


def _rect(v):
    """Optional ignore-rectangle [x0, y0, x1, y1] in pixels."""
    if v is None: return None
    try: r = [float(x) for x in v]
    except (TypeError, ValueError, OverflowError): r = []
    if len(r) != 4 or not np.isfinite(r).all(): abort(400, "mask_rect must be four finite numbers [x0, y0, x1, y1]")
    return r


def _atoms(j, nmin):
    """Column positions of a request as an (n, 2) array of finite numbers with at least nmin different points."""
    try: xy = np.array(j.get("atoms"), float)
    except (TypeError, ValueError, OverflowError): xy = None
    if xy is None or xy.ndim != 2 or xy.shape[1] != 2: abort(400, "atoms must be a list of [x, y] pairs")
    if len(xy) < nmin: abort(400, "need at least %d atoms" % nmin)
    if not np.isfinite(xy).all(): abort(400, "atom coordinates must be finite numbers")
    if len(np.unique(xy.round(3), axis=0)) < nmin: abort(400, "need at least %d different atom positions" % nmin)
    return xy


def _px(j):
    v = j.get("px_per_nm")
    if v in (None, "", 0): abort(400, "set pixels-per-nm first (scale bar)")
    try: px = float(v)
    except (TypeError, ValueError, OverflowError): px = float("nan")
    if not (np.isfinite(px) and px > 0): abort(400, "set pixels-per-nm first (scale bar)")
    return px


def _pts(a):
    return [[round(float(x), 2), round(float(y), 2)] for x, y in np.asarray(a).reshape(-1, 2)]


@app.get("/")
def index():
    return send_from_directory(HERE / "static", "index.html")


@app.get("/api/defaults")
def defaults():
    return jsonify(detect=P.DETECT_DEFAULTS, recover=P.RECOVER_DEFAULTS)


@app.post("/api/upload")
def upload():
    raw = request.get_data()
    name = request.args.get("name", "image")
    if not raw: abort(400, "empty upload")
    try:
        s = P.Session(raw, name)
    except Exception as e:
        abort(400, f"could not read image ({e}). Use PNG, JPG or TIFF.")
    sid = _store(s)
    return jsonify(id=sid, width=s.shape[1], height=s.shape[0])


@app.post("/api/sample/<path:name>")
def sample(name):
    base = (ROOT / "data/raw").resolve()
    f = (base / name).resolve()
    if base not in f.parents or f.suffix.lower() not in IMG_EXT or not f.is_file(): abort(404)
    s = P.Session(f.read_bytes(), f.name)
    sid = _store(s)
    return jsonify(id=sid, width=s.shape[1], height=s.shape[0], name=f.name)


CASES_DIR = HERE / "validation_images"


def _cases():
    import json
    f = CASES_DIR / "cases.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []


@app.get("/api/cases")
def cases():
    return jsonify(_cases())


@app.post("/api/case/<cid>")
def case(cid):
    c = next((c for c in _cases() if c["id"] == cid), None)
    f = (CASES_DIR / c["file"]).resolve() if c else None
    if not c or CASES_DIR.resolve() not in f.parents or not f.is_file(): abort(404)
    s = P.Session(f.read_bytes(), f.name)
    sid = _store(s)
    csv = f.with_name(f.stem + "_atoms.csv")          # designed coordinates (synthetic / MD cases): used instead of detection,
    atoms = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=(0, 1)).round(2).tolist() if csv.is_file() else None   # as in the batch scripts
    return jsonify(id=sid, width=s.shape[1], height=s.shape[0], name=f.name, atoms=atoms)


@app.get("/api/image/<sid>")
def image(sid):
    return send_file(io.BytesIO(get(sid).display_png), mimetype="image/png")


@app.get("/api/samples")
def samples():
    base = ROOT / "data/raw"
    return jsonify(sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith(".")))


@app.post("/api/scale/<sid>")
def scale(sid):
    s = get(sid); nm = _positive(_body().get("scale_nm"), "the scale-bar length (nm)", 2)
    b = s.bar(nm)
    return jsonify(found=bool(b), len_px=b["len_px"] if b else None, bbox=b["bbox"] if b else None,
                   px_per_nm=(b["len_px"] / nm) if b else None)


@app.post("/api/detect/<sid>")
def detect(sid):
    s = get(sid); j = _body()
    nm = _positive(j.get("scale_nm"), "the scale-bar length (nm)", 2)
    dp = _obj(j.get("detect"), "detect"); rp = _obj(j.get("recover"), "recover"); rect = _rect(j.get("mask_rect"))
    with LOCK:
        s.rect = rect
        try: d = s.detect(dp, nm)
        except ValueError as e: abort(422, str(e))            # for example: the lattice spacing could not be measured
        out = dict(atoms=_pts(d["pts"]), spacing=d["spacing"], n=len(d["pts"]),
                   bar=d["bar"]["bbox"] if d["bar"] else None)
        if j.get("recover_on"):
            r = s.recover(d["pts"], rp, nm, dp)
            out.update(base_kept=_pts(r["base_kept"]), base_dropped=_pts(r["base_dropped"]),
                       recovered=_pts(r["recovered"]), rejected=_pts(r["rejected"]))
    return jsonify(out)


@app.get("/api/preview/<sid>/<kind>")
def preview(sid, kind):
    import json
    s = get(sid)
    if kind not in ("bandpass", "normalized", "bragg", "original"): abort(400, "unknown preview kind (use bandpass, normalized or bragg)")
    try:
        d = json.loads(request.args.get("detect", "{}")); r = json.loads(request.args.get("recover", "{}"))
        rect = json.loads(request.args.get("mask_rect", "null"))
    except ValueError: abort(400, "detect, recover and mask_rect must be JSON")
    d = _obj(d, "detect"); r = _obj(r, "recover"); rect = _rect(rect)
    nm = _positive(request.args.get("scale_nm"), "the scale-bar length (nm)", 2)
    with LOCK:
        s.rect = rect
        png = s.preview(kind, d, r, nm)
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.post("/api/stacking")
def stacking():
    j = _body()
    xy = _atoms(j, 30)
    px = _px(j)
    prm = _obj(j.get("params"), "params")
    kw = {k: prm[k] for k in ("conf", "min_len", "sig_p", "min_abs", "deg_poly", "extent_p", "gap_p") if k in prm}
    for k in ("min_len", "deg_poly"):
        if k in kw: kw[k] = int(kw[k])
    for k in ("conf", "sig_p", "min_abs", "extent_p", "gap_p"):
        if k in kw: kw[k] = float(kw[k])
    th = prm.get("theta"); per = prm.get("period_px")
    if th not in (None, "", "auto"): kw["theta"] = float(th)
    if per not in (None, "", 0, "0"): kw["period_px"] = float(per)
    min_plane = int(prm.get("min_plane_atoms", 12)); tuned = None; pick = None
    with LOCK:
        if "theta" not in kw:                  # automatic angle: check both edge-on {111} sets
            pick = pick_layer_angle(xy, px, kw.get("deg_poly", 3)); kw["theta"] = pick["theta"]
        if prm.get("tune"):
            # estimate the data-dependent knobs at this angle (manual or automatically found) and use them
            tuned = auto_knobs(xy, kw.get("theta"), kw.get("deg_poly", 3))
            kw["min_abs"] = tuned["min_abs"]; kw["min_len"] = tuned["min_len"]; min_plane = tuned["min_plane_atoms"]
            if "period_px" not in kw: kw["period_px"] = tuned["period_px"]
            kw.setdefault("theta", tuned["theta"])
        r = analyze_array(xy, px, **kw)
        planes = defect_planes(r, min_atoms=min_plane)
        for i, d in enumerate(planes, 1): d["id"] = i
        tw = twin_spacings(planes, r["L"]["layer"], r["label"], r["L"]["xp"], px)
    a_nm = j.get("a_nm"); lcheck = layer_spacing_check(r, px, float(a_nm)) if a_nm not in (None, "", 0) else None
    prev = None; rows = []
    for i, d in enumerate(planes, 1):
        rows.append(dict(id=i, type=d["type"], code=d["code"], layers=f"{d['layers'][0]}-{d['layers'][1]}",
                         n_atoms=d["n_atoms"], x0_nm=round(d["x0_nm"], 2), x1_nm=round(d["x1_nm"], 2),
                         y_nm=round(d["y_nm"], 3), gap_nm=None if prev is None else round(d["y_nm"] - prev, 3)))
        prev = d["y_nm"]
    return jsonify(label=[int(v) for v in r["label"]], layer=[int(v) for v in r["L"]["layer"]],
                   theta=r["L"]["theta"], period_px=r["p"], row_spacing_px=r["L"]["d"], n_layers=int(r["n_layers"]),
                   defects=rows, names={str(k): v for k, v in NAMES.items()}, tuned=tuned, min_plane_atoms=min_plane, angle_pick=pick,
                   twin=twin_json(tw), layer_check=lcheck)


def twin_json(tw):
    """Twin-spacing result (handedness rules) as plain JSON."""
    g = lambda b: dict(ids=b["ids"], kind=b["kind"], n_h=b["n_h"], y_nm=round(b["y_nm"], 4), layer_c=round(b["layer_c"], 2),
                       layers="%d-%d" % b["layers"], types=b["types"])
    return dict(boundaries=[g(b) for b in tw["boundaries"]],
                spacings=[dict(a=g(s["a"]), b=g(s["b"]), nm=round(s["nm"], 4), layers=round(s["layers"], 2),
                               faults_inside=[g(f) for f in s["faults_inside"]], uncertain=s["uncertain"],
                               worst_undetermined=round(s["worst_undetermined"], 3), no_overlap=s["no_overlap"]) for s in tw["spacings"]],
                ctb_not_boundary=[g(b) for b in tw["ctb_not_boundary"]])


@app.post("/api/tune")
def tune():
    """Estimate the data-dependent knobs for a given layer angle (used right after the angle is set by hand)."""
    j = _body()
    xy = _atoms(j, 30)
    th = j.get("theta")
    with LOCK:
        return jsonify(auto_knobs(xy, None if th in (None, "", "auto") else float(th), int(j.get("deg_poly", 3))))


@app.post("/api/zone")
def zone():
    """Viewing direction (FCC zone axis) from the atom positions; optional lattice constant checks the scale."""
    j = _body()
    xy = _atoms(j, 30)
    px = _px(j)
    a = j.get("a_nm")
    with LOCK:
        return jsonify(classify_zone(xy, px, float(a) if a not in (None, "", 0) else None))


@app.post("/api/angles")
def angles():
    """Candidate layer directions over all angles, with the numbers that tell {111} from other planes."""
    j = _body()
    xy = _atoms(j, 30)
    px = _px(j)
    try: top = max(1, min(20, int(j.get("top", 5))))
    except (TypeError, ValueError, OverflowError): abort(400, "top must be a whole number")
    with LOCK:
        return jsonify(candidates=candidate_info(xy, px, top=top))


def _clean(o):
    """numpy -> plain python for JSON."""
    if isinstance(o, dict): return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, np.ndarray): return _clean(o.tolist())
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if not np.isfinite(o) else float(o)
    return o


@app.post("/api/lattice")
def lattice():
    """Step 6: local lattice analysis -> orientation, misfit, domains, boundaries (coherent / incoherent), dislocations."""
    j = _body()
    xy = _atoms(j, 60)
    px = _px(j)
    a = _positive(j.get("a_nm") or 0.357, "the lattice constant (nm)"); zone = j.get("zone") or "auto"; zinfo = None
    prm = _obj(j.get("params"), "params"); stack_prm = _obj(j.get("stack"), "stack")
    with LOCK:
        if zone == "auto":
            zinfo = classify_zone(xy, px, a); zone = zinfo["zone"]
        if zone not in ("<110>", "<111>", "<100>"):
            abort(400, "viewing direction not recognized as FCC <110>, <111> or <100>; set it by hand if you are sure")
        res = L3.analyze_lattice(xy, px, zone, a, mis_thr=float(prm.get("mis_thr", 0.18)), dom_tol=float(prm.get("dom_tol", 6.0)),
                                 min_domain=int(prm.get("min_domain", 12)), min_len=float(prm.get("min_len", 3.0)))
        dis = list(res["dislocations"]); stack_note = None
        if zone == "<110>":
            sp = stack_prm
            kw = {k: float(sp[k]) for k in ("conf", "sig_p", "min_abs", "extent_p", "gap_p") if sp.get(k) not in (None, "")}
            for k in ("min_len", "deg_poly"):
                if sp.get(k) not in (None, ""): kw[k] = int(float(sp[k]))
            if sp.get("theta") not in (None, "", "auto"): kw["theta"] = float(sp["theta"])
            else: kw["theta"] = pick_layer_angle(xy, px, kw.get("deg_poly", 3))["theta"]
            if sp.get("period_px") not in (None, "", 0, "0"): kw["period_px"] = float(sp["period_px"])
            try:
                rr = analyze_array(xy, px, **kw)
                pts_, skipped = L3.sf_partials(rr["L"]["xp"], rr["L"]["yp"], rr["L"]["layer"], rr["label"], rr["p"], rr["L"]["theta"], px)
                dis += pts_
                if skipped: stack_note = "%d stacking-fault plane end%s without a clear 1/3 registry jump not reported" % (skipped, "" if skipped == 1 else "s")
            except Exception as e:                       # the lattice result is still valid without the stacking-fault ends
                stack_note = "stacking-fault ends not evaluated: %s" % e
        for i, d in enumerate(dis, 1): d["id"] = i
        bnd = res["boundaries"]; cls = {}
        for b in bnd:
            c = cls.setdefault(b["cls"], dict(n=0, length_nm=0.0)); c["n"] += 1; c["length_nm"] += b["length_px"] / px
        out = dict(zone=zone, zone_info=zinfo, info=res["info"], domains=res["domains"], boundaries=bnd, dislocations=dis,
                   summary=cls, stack_note=stack_note,
                   theta=[round(float(v), 2) for v in res["theta"]], mis=[round(float(v), 3) for v in res["mis"]],
                   domain=[int(v) for v in res["domain"]], defect=[bool(v) for v in res["defect"]], contact=[bool(v) for v in res["contact"]],
                   edge=[bool(v) for v in res["edge"]])
    return jsonify(_clean(out))


if __name__ == "__main__":
    import socket
    def _free(p):                                    # True if nothing else listens on 127.0.0.1:p
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as so:
            try: so.bind(("127.0.0.1", p)); return True
            except OSError: return False
    want = int(os.environ.get("PORT", 8766))
    port = next((p for p in range(want, want + 50) if _free(p)), None)
    if port is None:
        sys.exit(f"No free port between {want} and {want + 49}; set PORT to a free port and start again.")
    if port != want:                                 # another program (or another copy) already uses the default port
        print(f"Port {want} is used by another program; TEM-AtomTrace uses port {port} instead.")
    url = f"http://127.0.0.1:{port}"
    print("TEM-AtomTrace running at", url, " (Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
