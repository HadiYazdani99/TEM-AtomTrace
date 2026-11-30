# Run tutorial cases (validation_images/cases.json) through the same calls as the GUI: detect -> recover -> step 5
# (automatic {111} angle + auto knobs); cases with designed coordinates (<id>_atoms.csv) use them, as the GUI does.
# Writes validation/cases_out/<id>_step5.png and prints the defect planes. Step 5 only: it applies to <110> views, so
# cases in other views are skipped here; boundaries and dislocations (step 6) are run in the GUI.
# Usage (from the package folder):  python3 validation/run_cases.py K5b W2i ...   (no ids = the 12 published <110> panels)
import sys, json, os
APP = str(__import__("pathlib").Path(__file__).resolve().parents[1]); sys.path.insert(0, APP); sys.path.insert(0, APP + "/src")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pipeline as P
from stack_angle import pick_layer_angle
from stacking import analyze_array, defect_planes, NAMES, auto_knobs, twin_spacings

D = os.path.join(APP, "validation_images"); OUT = os.path.join(APP, "validation", "cases_out"); os.makedirs(OUT, exist_ok=True)
cases = json.load(open(os.path.join(D, "cases.json"), encoding="utf-8"))
ids = sys.argv[1:] or [c["id"] for c in cases if c["group"] == "Paper" and c["zone"] == "<110>"]
unknown = [i for i in ids if i not in {c["id"] for c in cases}]
if unknown: sys.exit("unknown case id(s): " + ", ".join(unknown) + " (the ids are listed in validation_images/CASES.txt)")
res = {}
for c in [c for c in cases if c["id"] in ids]:
    if c.get("released") is False:
        print(f"{c['id']:5s} image not in this release (added after publication of the related study), skipped"); continue
    if not os.path.isfile(os.path.join(D, c["file"])):
        print(f"{c['id']:5s} image file {c['file']} is missing from validation_images/, skipped"); continue
    if c["zone"] != "<110>":
        print(f"{c['id']:5s} view {c['zone']}: step 5 needs <110>, skipped (run step 6 in the GUI)"); continue
    px = float(c["pxnm"]); s = P.Session(open(os.path.join(D, c["file"]), "rb").read(), c["file"])
    opt = {"mask_bar": int(bool(c.get("mask_bar")))}; designed = os.path.splitext(os.path.join(D, c["file"]))[0] + "_atoms.csv"
    if os.path.isfile(designed):
        xy = np.loadtxt(designed, delimiter=",", skiprows=1, usecols=(0, 1)); line = f"{c['id']:5s} {len(xy)} atoms (designed coordinates)"
    else:
        d = s.detect(opt, 1.0); rc = s.recover(d["pts"], {}, 1.0, opt); xy = np.vstack([rc["base_kept"], rc["recovered"]])
        line = f"{c['id']:5s} {len(d['pts'])}->{len(xy)} atoms, spacing {d['spacing'] / px:.3f} nm"
    try:
        th = pick_layer_angle(xy, px)["theta"]; tk = auto_knobs(xy, th, 3)
        st = analyze_array(xy, px, min_abs=tk["min_abs"], min_len=tk["min_len"], period_px=tk["period_px"], theta=th if th is not None else tk["theta"])
        planes = defect_planes(st, min_atoms=tk["min_plane_atoms"]); lab = np.asarray(st["label"])
        und = float(np.mean(lab == [k for k, v in NAMES.items() if v.startswith("undet")][0])) if any(v.startswith("undet") for v in NAMES.values()) else float("nan")
        line += f", layers at {st['L']['theta']:.1f} deg, {st['n_layers']} layers, undetermined {und:.0%}; defects: " + (", ".join(f"{q['type']}@{q['y_nm']:.2f}nm({q['n_atoms']})" for q in planes) or "none")
        res[c["id"]] = dict(atoms=len(xy), theta=st["L"]["theta"], planes=[(q["type"], round(q["y_nm"], 2), q["n_atoms"]) for q in planes], undetermined=und)
    except Exception as e:
        line += f", step 5 failed: {e!r}"[:160]; lab = None
    print(line)
    fig, ax = plt.subplots(figsize=(8, 8 * s.shape[0] / s.shape[1] + .5)); ax.imshow(s.gray, cmap="gray"); ax.axis("off")
    if lab is not None:
        cm = plt.get_cmap("tab10"); ax.scatter(xy[:, 0], xy[:, 1], s=7, c=[cm(int(v) % 10) for v in lab])
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=7, c="c")
    ax.set_title(f"{c['id']}: {c['title']}\n{line[6:][:150]}", fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{c['id']}_step5.png"), dpi=100); plt.close(fig)
if res: json.dump(res, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)
else: print("no case was analyzed; validation/cases_out/summary.json left as it was")
print("labels:", NAMES)
