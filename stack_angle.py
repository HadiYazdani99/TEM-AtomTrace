"""Automatic step-5 layer angle that checks both edge-on {111} sets.

In <110> two {111} plane sets are edge-on, 70.53 deg apart. The old automatic angle (layers.best_angle) takes the
sharpest row direction, preferring near-horizontal rows. Inclined twins break that: the rows of the OTHER {111} set
are sharp too, but they are not close-packed planes inside the twin, so step 5 sees a broken ABC sequence there (Niu
2018 Fig 1c: every layer labeled CTB). Rule: run step 5 at the default angle and at default +-70.53 deg (refined to
the sharpest rows within +-4 deg). Keep the default unless another angle leaves far fewer atoms undetermined.

{111} check (2026-11-04): the sharpest rows are not always {111} rows (Yang 2023 AuCu wire: rows across the wire;
Zhang 2015 Fig 4d: the switch went to a row family that is not {111}). In <110>, {111} rows have layer spacing
a/sqrt(3) and in-row period a*sqrt(6)/4, ratio 0.943, independent of calibration; {002}, {220} and other row
families give about 0.71, 0.35 or less. A direction counts as {111} when its measured ratio is within RATIO_TOL of
0.943. If the default is not {111}, the sharpest {111} direction becomes the default; candidates that are not {111}
are never switched to.
Stacking faults without twins: both {111} sets are clean and only the set parallel to the faults shows them, so when
the default set finds no defect plane and the other clean {111} set has a fault plane spanning at least half a row, that set is used.
"""
import numpy as np
from layers import best_angle, _sharpness, angle_candidates
from stacking import analyze_array, auto_knobs, defect_planes

SET_ANGLE = 70.53                      # angle between the two edge-on {111} traces in <110>
RATIO_111 = (1 / np.sqrt(3)) / (np.sqrt(6) / 4)   # {111} layer spacing / in-row period = 0.943
RATIO_TOL = 0.16                       # noisy HRTEM {111} rows measured 0.80-0.98; other families <= 0.73


def row_ratio(xy, th, deg_poly=3):
    """Layer spacing / in-row period of the rows at angle th (0.943 for {111} rows in <110>)."""
    tk = auto_knobs(xy, th, deg_poly)
    return tk["row_spacing_px"] / tk["period_px"] if tk["period_px"] > 0 else 0.0


def is_111(xy, th, deg_poly=3):
    return abs(row_ratio(xy, th, deg_poly) / RATIO_111 - 1) <= RATIO_TOL


def _score(xy, pxnm, th, deg_poly):
    tk = auto_knobs(xy, th, deg_poly)
    r = analyze_array(xy, pxnm, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=tk["theta"], deg_poly=deg_poly)
    lab = np.asarray(r["label"]); pl = defect_planes(r, min_atoms=tk["min_plane_atoms"])
    return dict(theta=round(float(tk["theta"]), 2), undetermined=round(float((lab < 0).mean()), 3), bulk=round(float((lab == 0).mean()), 3),
                defect_atoms=int(sum(q["n_atoms"] for q in pl)), largest_plane=int(max([q["n_atoms"] for q in pl], default=0)), atoms_per_row=float(tk["atoms_per_row"]))


def pick_layer_angle(xy, pxnm, deg_poly=3, min_und=0.2, min_gain=0.15):
    """Returns dict(theta, default_theta, switched, candidates, note). Switch only when the default leaves >= min_und
    of the atoms undetermined and another set at most half of that (and at least min_gain fewer)."""
    xy = np.asarray(xy, float); th0 = best_angle(xy); not111 = None; none111 = False
    if not is_111(xy, th0, deg_poly):  # sharpest rows are not {111}: use the sharpest direction that is
        ok = [c["angle"] for c in angle_candidates(xy, top=8) if is_111(xy, c["angle"], deg_poly)]
        if ok: not111, th0 = th0, float(ok[0])
        else: none111 = True          # no candidate direction has the {111} ratio: the sharpest rows are used, with a warning
    cands = [_score(xy, pxnm, th0, deg_poly)]
    for sgn in (1, -1):
        c = th0 + sgn * SET_ANGLE; ths = np.arange(c - 4, c + 4.01, 0.25)
        th = ((float(ths[np.argmax([_sharpness(xy, t) for t in ths])]) + 90) % 180) - 90
        if is_111(xy, th, deg_poly): cands.append(_score(xy, pxnm, th, deg_poly))
    d = cands[0]; best = min(cands[1:], key=lambda c: (c["undetermined"], -c["bulk"])) if len(cands) > 1 else d
    switch = d["undetermined"] >= min_und and best["undetermined"] <= 0.5 * d["undetermined"] and d["undetermined"] - best["undetermined"] >= min_gain
    pick = best if switch else d
    # stacking faults without a twin: both {111} sets are clean, but only the set parallel to the faults shows them.
    # If the default set finds no defect plane and the other clean {111} set does, use that one.
    sf_switch = False
    if not switch and d["defect_atoms"] == 0 and d["undetermined"] < min_und:
        alt = [c for c in cands[1:] if c["largest_plane"] >= 0.5 * c["atoms_per_row"] and c["undetermined"] <= max(min_und, d["undetermined"] + 0.05)]
        if alt: pick = max(alt, key=lambda c: c["defect_atoms"]); sf_switch = True
    note = ("layer angle %.1f deg: the other {111} set; at the sharpest-row angle %.1f deg %.0f%% of atoms were undetermined, here %.0f%%"
            % (pick["theta"], d["theta"], 100 * d["undetermined"], 100 * pick["undetermined"])) if switch else None
    if sf_switch:
        note = "layer angle %.1f deg: the other {111} set; the sharpest-row set (%.1f deg) shows no planar defect, this one does" % (pick["theta"], d["theta"])
    if not111 is not None:
        note = ("the sharpest rows (%.1f deg) are not {111} rows (spacing/period ratio off 0.943); used the {111} rows at %.1f deg. " % (not111, d["theta"])) + (note or "")
    if none111 and pick is d:                 # a refined candidate of the other {111} set can still pass and be used
        note = ("WARNING: the rows used (%.1f deg, the sharpest) do not have the {111} spacing/period ratio (0.943), so the stacking result is "
                "not reliable. Check the viewing direction, the scale and the layer angle. " % d["theta"]) + (note or "")
    return dict(theta=pick["theta"], default_theta=d["theta"], switched=bool(switch or sf_switch), candidates=cands, note=note)
