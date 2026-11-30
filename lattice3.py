"""Local-lattice analysis for FCC projections (label-free): orientation, misfit, domains,
boundary segments (coherent / incoherent / general) and dislocations.

Idea: in a projected FCC view (<110>, <111>, <100>) the atom columns form a 2D Bravais lattice. Every atom's first-shell
neighbor vectors are matched to the reference lattice vectors rotated by a local angle theta_i. That gives
  * theta_i  : local lattice orientation (period 180/60/90 deg for <110>/<111>/<100>)
  * misfit_i : how badly the neighbors fit the reference (units of the shortest lattice vector)
Domains = connected atoms with the same orientation and low misfit. Boundaries = ridges of high misfit between domains
(this also catches pure translations, e.g. Sigma3 boundaries seen along <111> where both grains look identical).
Dislocations = Burgers-circuit closure (integer lattice indexing) on closed loops of columns around every atom
(annulus of 2.0 to 3.4 nearest-neighbor spacings) + stacking-fault ends (<110>).
"""
import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R3 = np.sqrt(3.0)
TWIN_ANGLE = 70.5288          # deg, Sigma3 misorientation seen along <110>


# ---------------------------------------------------------------- reference lattice
def basis(zone, a):
    """Primitive vectors (rows, nm) of the projected column lattice, canonical orientation."""
    if zone == "<110>": return np.array([[0.0, 0.70710678], [0.5, 0.35355339]]) * a
    if zone == "<111>": s = a / np.sqrt(6.0); return np.array([[s, 0.0], [s / 2, s * R3 / 2]])
    if zone == "<100>": s = a / 2.0; return np.array([[s, 0.0], [0.0, s]])
    raise ValueError("zone must be <110>, <111> or <100>")


def ref_vectors(zone, B):
    V = np.array([m * B[0] + n * B[1] for m in range(-3, 4) for n in range(-3, 4) if (m, n) != (0, 0)])
    L = np.linalg.norm(V, axis=1); cut = {"<110>": 1.2, "<111>": 1.05, "<100>": 1.45}[zone] * L.min()
    # <100>: first AND second shell (a/2 along the axes and a/sqrt2 along the diagonals, 1.41 x), so that the next unmatched shell
    # (2 x) lies beyond the neighbor radius 1.3 x Lmax, as in <110> and <111>; with the first shell only, jittered
    # diagonals fell inside the radius and became false misfits once the global scale fit was corrected (2026-11-12)
    return V[L <= cut]


def rot(theta_deg):
    t = np.radians(np.atleast_1d(theta_deg)); c, s = np.cos(t), np.sin(t)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)       # (n,2,2)


def sym_period(V):
    """Smallest rotation (deg) that maps the reference vectors onto themselves: 180 / 60 / 90 for <110> / <111> / <100>.
    The trial angles are whole degrees and the tolerance is loose, so the angle one degree before the exact one already
    passes the test; the scan therefore continues while the residual keeps decreasing and returns its minimum."""
    L = np.linalg.norm(V, axis=1).min()
    def resid(ang):
        W = V @ rot(ang)[0].T
        return np.linalg.norm(W[:, None] - V[None], axis=2).min(1).max()
    for ang in np.arange(2.0, 181.0, 1.0):
        r = resid(ang)
        if r < 0.03 * L:
            while ang < 180.0 and resid(ang + 1.0) < r: ang += 1.0; r = resid(ang)
            return float(ang)
    return 360.0


def adiff(a, b, period=180.0):
    return np.abs((np.asarray(a) - np.asarray(b) + period / 2) % period - period / 2)


def circ_mean(theta, period):
    z = np.exp(2j * np.pi * np.asarray(theta, float) / period).mean()
    return float((np.angle(z) * period / (2 * np.pi)) % period)


# ---------------------------------------------------------------- fitting
def neighbour_vectors(xy, R, K=10):
    tree = cKDTree(xy); d, idx = tree.query(xy, k=K + 1, distance_upper_bound=R)
    d, idx = d[:, 1:], idx[:, 1:]; valid = np.isfinite(d); idx = np.where(valid, idx, 0)
    vec = xy[idx] - xy[:, None, :]; vec[~valid] = 0
    return vec, idx, valid


def global_fit(xy, V, pxnm, period):
    """Dominant-domain orientation and scale factor (1.0 = lattice constant and px/nm agree)."""
    tree = cKDTree(xy); d, i = tree.query(xy, k=9); d1 = np.median(d[:, 1])
    vec = (xy[i[:, 1:]] - xy[:, None]).reshape(-1, 2); vec = vec[np.linalg.norm(vec, axis=1) < 1.45 * d1]
    rng = np.random.default_rng(0)
    if len(vec) > 1500: vec = vec[rng.choice(len(vec), 1500, replace=False)]

    L0 = np.linalg.norm(V * pxnm, axis=1).min()     # outlier cap from the UNSCALED template: a cap that shrank with s
                                                     # favored small s whenever some neighbors match no template vector
                                                     # (e.g. <100> diagonals inside the 1.45 d1 cutoff gave s = 0.91-0.945)

    def cost(s, ths):
        Vp = V * pxnm * s; Lm = L0
        Vr = np.einsum("tij,vj->tvi", rot(ths), Vp)
        d2 = ((vec[None, :, None, :] - Vr[:, None, :, :]) ** 2).sum(-1).min(-1)
        return np.minimum(d2, (0.5 * Lm) ** 2).mean(1)

    best = (np.inf, 1.0, 0.0)
    for s in np.arange(0.6, 1.62, 0.02):
        ths = np.arange(0, period, 3.0); c = cost(s, ths); k = int(np.argmin(c))
        if c[k] < best[0]: best = (c[k], s, ths[k])
    for s in np.arange(best[1] - 0.025, best[1] + 0.0251, 0.0025):
        ths = np.arange(best[2] - 3, best[2] + 3.01, 0.25); c = cost(s, ths); k = int(np.argmin(c))
        if c[k] < best[0]: best = (c[k], s, ths[k])
    return dict(scale=float(best[1]), theta=float(best[2] % period), cost=float(best[0]), d1=float(d1))


def orientation_scan(vec, valid, Vpx, period, step=1.0):
    ths = np.arange(0, period, step); Vr = np.einsum("tij,vj->tvi", rot(ths), Vpx)
    N = len(vec); cost = np.empty((N, len(ths))); Lm = np.linalg.norm(Vpx, axis=1).min()
    for a in range(0, N, 300):
        v = vec[a:a + 300]; m = valid[a:a + 300]
        d2 = ((v[:, None, :, None, :] - Vr[None, :, None, :, :]) ** 2).sum(-1).min(-1)       # (n,nth,K)
        d2 = np.minimum(d2, (0.7 * Lm) ** 2)
        cost[a:a + 300] = (d2 * m[:, None, :]).sum(-1) / np.maximum(m.sum(1), 1)[:, None]
    i = cost.argmin(1); n = len(ths); r = np.arange(N)
    cm, c0, cp = cost[r, (i - 1) % n], cost[r, i], cost[r, (i + 1) % n]
    den = cm - 2 * c0 + cp; dl = np.where(den > 1e-12, 0.5 * (cm - cp) / np.where(den > 1e-12, den, 1), 0.0)
    th = (ths[i] + np.clip(dl, -1, 1) * step) % period
    return th, np.sqrt(np.maximum(c0, 0)) / Lm


# ---------------------------------------------------------------- main analysis
def analyze_lattice(xy, pxnm, zone, a_nm, mis_thr=0.18, dom_tol=6.0, min_domain=12, min_len=3.0, edge_nb=0.6):
    xy = np.asarray(xy, float)
    B = basis(zone, a_nm); V = ref_vectors(zone, B); period = sym_period(V)
    g = global_fit(xy, V, pxnm, period); s = g["scale"]
    Vpx = V * pxnm * s; Bpx = B * pxnm * s
    L1 = np.linalg.norm(Vpx, axis=1).min(); Lmax = np.linalg.norm(Vpx, axis=1).max(); R = 1.3 * Lmax
    vec, idx, valid = neighbour_vectors(xy, R)
    theta, mis = orientation_scan(vec, valid, Vpx, period)
    nnb = valid.sum(1); edge = nnb < edge_nb * len(V)
    N = len(xy)
    # domains
    ii, kk = np.nonzero(valid); jj = idx[ii, kk]
    okatom = ~edge & (mis <= mis_thr)
    keep = okatom[ii] & okatom[jj] & (adiff(theta[ii], theta[jj], period) < dom_tol)
    G = coo_matrix((np.ones(keep.sum()), (ii[keep], jj[keep])), shape=(N, N))
    nc, lab = connected_components(G, directed=False)
    size = np.bincount(lab[okatom], minlength=nc) if okatom.any() else np.zeros(nc, int)
    order = [c for c in np.argsort(-size) if size[c] >= min_domain]
    remap = {c: k for k, c in enumerate(order)}
    domain = np.array([remap.get(c, -1) if okatom[i] else -1 for i, c in enumerate(lab)])
    defect = ~edge & (mis > mis_thr)
    cross = ~edge[ii] & ~edge[jj] & (adiff(theta[ii], theta[jj], period) >= dom_tol)
    contact = np.zeros(N, bool); contact[ii[cross]] = True; contact[jj[cross]] = True       # neighbors with different lattice orientation
    domains = []
    for k in range(len(order)):
        m = domain == k
        domains.append(dict(id=k, n_atoms=int(m.sum()), theta=round(circ_mean(theta[m], period), 2), cx=float(xy[m, 0].mean()), cy=float(xy[m, 1].mean())))
    info = dict(zone=zone, a_nm=a_nm, period=period, scale=round(s, 4), global_theta=round(g["theta"], 2), L1_px=float(L1), n_atoms=N,
                n_defect=int(defect.sum()), n_edge=int(edge.sum()), mis_thr=mis_thr, scale_warning=bool(abs(s - 1) > 0.1))
    res = dict(theta=theta, mis=mis, domain=domain, defect=defect, contact=contact, edge=edge, domains=domains, info=info,
               _ctx=dict(xy=xy, idx=idx, valid=valid, L1=L1, Lmax=Lmax, Bpx=Bpx, V=V, B=B, zone=zone, period=period, pxnm=pxnm))
    res["boundaries"] = find_boundaries(res, min_len)
    info["n_dropped_bands"] = len(res["_dropped_bands"])           # short / edge / scattered blue bands removed (spurious_band)
    res["dislocations"] = find_dislocations(res)
    return res


# ---------------------------------------------------------------- boundaries
def trace_angles(zone, theta, B):
    """{111} trace directions (deg, axial) for a domain of orientation theta (only meaningful for <110>)."""
    if zone != "<110>": return []
    out = []
    for v in (B[1], B[1] - B[0]):
        w = rot(theta)[0] @ v; out.append(float(np.degrees(np.arctan2(w[1], w[0])) % 180))
    return out


def classify(zone, phi, thA, thB, period, B):
    """Return (class, details dict). phi = boundary direction (deg, axial, image coordinates)."""
    if thA is None or thB is None: return "boundary (one side not resolved)", {}
    dth = float(adiff(thA, thB, period))
    det = dict(misorientation=round(dth, 1))
    if zone == "<110>":
        dth_f = min(dth, 180 - dth)
        det["misorientation"] = round(dth_f, 1)
        if dth_f < 4.0: return "translation boundary / planar-fault band (orientation unchanged; see stacking analysis, step 5)", det
        if abs(dth_f - TWIN_ANGLE) < 6.0 or abs(dth_f - (180 - TWIN_ANGLE)) < 6.0:
            tr = trace_angles(zone, thA, B) + trace_angles(zone, thB, B)
            alpha = min(float(adiff(phi, t)) for t in tr); perp = min(float(adiff(phi, t + 90)) for t in tr)
            det.update(alpha_to_111=round(alpha, 1), angle_to_perp=round(perp, 1))
            if alpha < 8.0: return "coherent twin boundary (CTB)", det
            if perp < 10.0: return "incoherent twin boundary (ITB, {112}-type)", det
            return "twin boundary, inclined / stepped (incoherent)", det
        if dth_f < 12.0: return "low-angle boundary (dislocation array)", det
        return "general grain boundary", det
    if zone == "<111>":
        if dth < 6.0: return "incoherent boundary, translation-related (Sigma3 candidate: twin looks identical along <111>)", det
        if dth < 12.0: return "low-angle boundary (dislocation array)", det
        return "general grain boundary", det
    if dth < 12.0: return "low-angle boundary (dislocation array)", det
    return "general grain boundary", det


def side_domains(res, pts, u, c, L1):
    """Dominant domain id and mean orientation on each side of a boundary piece (direction u through c)."""
    ctx = res["_ctx"]; xy = ctx["xy"]; period = ctx["period"]
    tree = cKDTree(xy); near = set()
    for lst in tree.query_ball_point(pts, 2.6 * L1): near.update(lst)
    near = np.array([i for i in near if res["domain"][i] >= 0]) if near else np.array([], int)
    out = {}
    for name, sgn in (("left", 1), ("right", -1)):
        if len(near) == 0: out[name] = (None, None); continue
        d = xy[near] - c; side = u[0] * d[:, 1] - u[1] * d[:, 0]
        m = (side * sgn) > 0.3 * L1
        if m.sum() < 3: out[name] = (None, None); continue
        ids = res["domain"][near[m]]; dom = int(np.bincount(ids).argmax()); mm = near[m][ids == dom]
        out[name] = (dom, circ_mean(res["theta"][mm], period))
    return out


# 3D lattice frame of each projection: image x axis, image y axis, viewing direction (for naming boundary planes)
FRAME3D = {"<110>": ([0, 0, 1], [-1, 1, 0], [1, 1, 0]), "<111>": ([1, 1, -2], [-1, 1, 0], [1, 1, 1]), "<100>": ([1, 0, 0], [0, 1, 0], [0, 0, 1])}


def plane_name(zone, phi_crystal):
    """Miller family {hkl} of the plane that contains the viewing direction and the in-image direction phi_crystal
    (deg, measured in the canonical lattice frame), plus the deviation from that exact low-index plane."""
    X, Y, Z = (np.array(v, float) / np.linalg.norm(v) for v in FRAME3D[zone])
    cand = []
    for h in range(-3, 4):
        for k in range(-3, 4):
            for l in range(-3, 4):
                n = np.array([h, k, l], float)
                if not n.any() or abs(n @ Z) > 1e-9 or np.gcd.reduce([h, k, l]) != 1 or abs(h) + abs(k) + abs(l) > 5: continue
                r = np.cross(n, Z); ang = float(np.degrees(np.arctan2(r @ Y, r @ X)) % 180)
                cand.append((float(adiff(phi_crystal, ang)), abs(h) + abs(k) + abs(l), n))
    if not cand: return None, None
    near = [c for c in cand if c[0] <= 5.0]                       # simplest plane within 5 deg, else the nearest one
    dev, _, n = min(near, key=lambda c: (c[1], c[0])) if near else min(cand, key=lambda c: c[0])
    n = np.sort(np.abs(n).astype(int))[::-1]
    return "{%d%d%d}" % tuple(n), round(dev, 1)


def tls_line(P, L1, w=None):
    """Robust total-least-squares line (iterative trimming at 2.5 robust sigma). Returns center, unit direction, rms, mask."""
    keep = np.ones(len(P), bool); w = np.ones(len(P)) if w is None else w
    for _ in range(4):
        q = P[keep]; ww = w[keep] / w[keep].sum(); c = (q * ww[:, None]).sum(0)
        C = ((q - c) * ww[:, None]).T @ (q - c); ev, evec = np.linalg.eigh(C); u = evec[:, 1]
        r = (P - c) @ np.array([-u[1], u[0]]); sig = max(1.4826 * np.median(np.abs(r[keep])), 0.25 * L1)
        new = np.abs(r) <= 2.5 * sig
        if new.sum() < 4 or (new == keep).all(): break
        keep = new
    r = (P[keep] - c) @ np.array([-u[1], u[0]])
    return c, u, float(np.sqrt((r ** 2).mean())), keep


def interface_fit(res, band, da, db, L1):
    """Boundary line from the atoms themselves: every atom near the band is assigned to the domain whose lattice it sits on
    (registry against the nearest atoms of each domain), and the line is fitted through the midpoints of the bonds that
    cross from one domain to the other. Independent of how wide or lopsided the high-misfit band is.
    Returns (center, direction, rms_px, n_midpoints) or None when the two sides cannot be told apart."""
    ctx = res["_ctx"]; xy = ctx["xy"]; Bpx = ctx["Bpx"]; th = res["theta"]; tree = cKDTree(xy)
    reg = set()
    for lst in tree.query_ball_point(band, 3.0 * L1): reg.update(lst)
    reg = np.array(sorted(reg))
    if len(reg) < 12: return None
    # the atom and its first shell are scored together: a twin shares 1/3 of its sites with the matrix (Sigma3 coincidence),
    # so a single atom can sit on both lattices, but its neighborhood cannot
    shell = tree.query_ball_point(xy[reg], 1.25 * L1)
    resid = np.full((len(reg), 2), np.inf)
    for s, dk in enumerate((da, db)):
        dm = np.nonzero(res["domain"] == dk)[0]
        if len(dm) < 6: return None
        K = min(6, len(dm)); dd, jj = cKDTree(xy[dm]).query(xy[reg], k=K + 1, distance_upper_bound=8.0 * L1)
        for r_, i in enumerate(reg):
            js = [dm[j] for d_, j in zip(dd[r_], jj[r_]) if np.isfinite(d_) and dm[j] != i][:K]
            if len(js) < 3: continue
            M = np.einsum("nij,jk->nik", rot(th[js]), Bpx.T); Mi = np.linalg.inv(M); err = []
            for m_ in shell[r_]:
                v = xy[m_] - xy[js]; c = np.einsum("nij,nj->ni", Mi, v); f = c - np.rint(c)
                err.append(np.median(np.linalg.norm(np.einsum("nij,nj->ni", M, f), axis=1)))
            resid[r_, s] = np.mean(err)
    ok = np.isfinite(resid).all(1)
    if ok.sum() < 12 or (np.abs(resid[ok, 0] - resid[ok, 1]) > 0.15 * L1).mean() < 0.3: return None   # same lattice on both sides
    gap = np.zeros(len(reg)); gap[ok] = resid[ok, 0] - resid[ok, 1]
    side = np.where(gap < 0, 0, 1); side[np.abs(gap) < 0.04 * L1] = 2; side[~ok] = -1      # 2 = fits both (shared plane)
    P = xy[reg]; tri = Delaunay(P).simplices
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]], axis=1), axis=0)
    e = e[np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) < 2.2 * L1]
    sa, sb = side[e[:, 0]], side[e[:, 1]]
    cross = e[((sa == 0) & (sb == 1)) | ((sa == 1) & (sb == 0))]
    pts = [0.5 * (P[cross[:, 0]] + P[cross[:, 1]])]
    for k in np.nonzero(side == 2)[0]:                 # shared atoms touching both domains lie on the boundary plane
        nb = np.r_[e[e[:, 0] == k, 1], e[e[:, 1] == k, 0]]
        if (side[nb] == 0).any() and (side[nb] == 1).any(): pts.append(P[k][None])
    mid = np.vstack(pts)
    if len(mid) < 6: return None
    c, u, rms, keep = tls_line(mid, L1)
    if rms > 2.0 * L1:                                  # midpoints on several parallel lines (stacked thin lamellae): one TLS line
        alt = dominant_line(mid, L1)                    # through all of them is tilted, so keep the best-supported single line
        if alt is not None: c, u, rms, keep = alt
    return c, u, rms, int(keep.sum())


def dominant_line(P, L1, tol=0.75, n_pairs=600, min_in=8):
    """Line through the largest set of collinear points (within tol spacings), refined by TLS on those points.
    Used when the boundary midpoints form several parallel lines, e.g. a twin boundary next to the boundaries of
    thin lamellae of the same two orientations. Deterministic (fixed seed). Returns (center, direction, rms, mask) or None."""
    n = len(P)
    if n < min_in: return None
    rng = np.random.default_rng(0); best = None
    for i, j in rng.integers(0, n, size=(n_pairs, 2)):
        d = P[j] - P[i]; ln = np.hypot(*d)
        if ln < 2.0 * L1: continue
        nrm = np.array([-d[1], d[0]]) / ln; inl = np.abs((P - P[i]) @ nrm) <= tol * L1
        if best is None or inl.sum() > best.sum(): best = inl
    if best is None or best.sum() < min_in: return None
    c, u, rms, k = tls_line(P[best], L1); keep = np.zeros(n, bool); keep[np.nonzero(best)[0][k]] = True
    return c, u, rms, keep


def split_by_direction(xy, mem, L1, Lmax, r=4.0, tol=20.0):
    """A compact (not line-like) group of defect atoms, e.g. two boundaries meeting at a junction (CTB + ITB, a twin step):
    give every atom the direction of the defect atoms around it, group the directions, and return the connected pieces
    of each direction group so each straight arm is fitted on its own."""
    P = xy[mem]; tree = cKDTree(P); ang = np.full(len(P), np.nan)
    for i, nb in enumerate(tree.query_ball_point(P, r * L1)):
        if len(nb) < 5: continue
        q = P[nb] - P[nb].mean(0); _, S, Vt = np.linalg.svd(q, full_matrices=False)
        if S[0] / max(S[1], 1e-9) > 1.5: ang[i] = np.degrees(np.arctan2(Vt[0][1], Vt[0][0])) % 180
    ok = ~np.isnan(ang)
    if ok.mean() < 0.5: return [mem]                       # mostly no local direction: a diffuse defect region, not two boundaries
    h, _ = np.histogram(ang[ok], 36, (0, 180)); h = h + np.roll(h, 1) + np.roll(h, -1)        # smoothed, 5 deg bins, circular
    pk = [int(np.argmax(h))]; d2 = lambda a, b: np.abs((a - b + 90) % 180 - 90)
    rest = np.where(d2(np.arange(36) * 5 + 2.5, pk[0] * 5 + 2.5) > 2 * tol, h, 0)
    if rest.max() >= 0.2 * h.max(): pk.append(int(np.argmax(rest)))
    if len(pk) == 1: return [mem]
    cen = np.array(pk) * 5 + 2.5; grp = np.argmin(d2(np.where(ok, ang, 0)[:, None], cen[None]), 1)
    if (~ok).any(): grp[~ok] = grp[ok][cKDTree(P[ok]).query(P[~ok])[1]]                  # atoms without a direction join their nearest neighbor's arm
    out = []
    for g in range(len(pk)):
        idx = np.nonzero(grp == g)[0]
        if len(idx) < 4: continue
        pr = np.array(sorted(cKDTree(P[idx]).query_pairs(2.4 * Lmax)))
        if len(pr) == 0: continue
        nc, lb = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(idx), len(idx))), directed=False)
        for c in range(nc):
            a = P[idx[lb == c]]
            if len(a) < 8: continue
            _, S, Vt = np.linalg.svd(a - a.mean(0), full_matrices=False)
            if S[0] / max(S[1], 1e-9) >= 2.5 and np.ptp((a - a.mean(0)) @ Vt[0]) >= 8 * L1: out.append(mem[idx[lb == c]])
    return out if len(out) >= 2 else [mem]                # a junction needs at least two long straight arms


def spurious_band(cls, p0, p1, n, width_L1, L1, edge_tree, edge_min=4.0, aspect_min=1.5, dens_min=2.5):
    """A 'translation boundary / planar-fault band' (same orientation on both sides) is only a strip of badly fitted
    atoms, so noise makes them too. Returns the reason it is not a real band, or None. Only this class is filtered.
    - along the crystal edge: mean distance from the line to the edge atoms < edge_min spacings (missing neighbors,
      dark / blurred rows at the image border raise the misfit there);
    - a blob, not a line: length / width < aspect_min;
    - scattered atoms: fewer than dens_min flagged atoms per spacing along the line (a real fault is a continuous row).
    Real bands in the validation set (S11, N1a B1/B2) are >= 8 spacings from the edge, aspect >= 2, density >= 3.5."""
    if not cls.startswith("translation boundary"): return None
    p0, p1 = np.asarray(p0), np.asarray(p1); length = np.hypot(*(p1 - p0)) / L1
    if edge_tree is not None:
        ed = np.mean(edge_tree.query(p0 + np.linspace(0, 1, 21)[:, None] * (p1 - p0))[0]) / L1
        if ed < edge_min: return f"along the crystal edge ({ed:.1f} spacings)"
    if length < aspect_min * width_L1: return f"blob, not a line (length {length:.1f}, width {width_L1:.1f} spacings)"
    if n < dens_min * length: return f"scattered atoms ({n} over {length:.1f} spacings)"
    return None


def find_boundaries(res, min_len=3.0):
    ctx = res["_ctx"]; xy = ctx["xy"]; L1 = ctx["L1"]; Lmax = ctx["Lmax"]; zone = ctx["zone"]; period = ctx["period"]
    D = np.nonzero(res["defect"] | res["contact"])[0]; res["_bnd_atoms"] = np.array([], int); res["_dropped_bands"] = []
    if len(D) < 4: return []
    pairs = np.array(sorted(cKDTree(xy[D]).query_pairs(2.4 * Lmax)))
    if len(pairs) == 0: return []
    G = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(D), len(D)))
    nc, lab = connected_components(G, directed=False)
    comps = []
    for c in range(nc):
        mem = D[lab == c]
        if len(mem) < 4: continue
        _, S, _ = np.linalg.svd(xy[mem] - xy[mem].mean(0), full_matrices=False)
        comps.extend([mem] if S[0] / max(S[1], 1e-9) >= 2.2 or len(mem) < 30 else split_by_direction(xy, mem, L1, Lmax))
    segs = []; bnd_atoms = []
    edge_tree = cKDTree(xy[res["edge"]]) if res["edge"].any() else None
    for mem in comps:
        pts = xy[mem]; cen = pts.mean(0); U, S, Vt = np.linalg.svd(pts - cen, full_matrices=False)
        ax = Vt[0]; t = (pts - cen) @ ax; length = t.max() - t.min()
        aspect = S[0] / max(S[1], 1e-9)
        if length < min_len * L1 or aspect < 2.2: continue
        bnd_atoms.extend(mem.tolist())
        Wd = 8.0 * L1; stp = 4.0 * L1; pieces = []
        for tc in np.arange(t.min() + Wd / 2, t.max() - Wd / 2 + stp * 0.99, stp) if length > Wd else [t.mean()]:
            sel = np.abs(t - tc) <= Wd / 2
            if sel.sum() < 8: continue
            q = pts[sel]; cq = q.mean(0); _, Sq, Vq = np.linalg.svd(q - cq, full_matrices=False)
            u = Vq[0] if Sq[0] / max(Sq[1], 1e-9) > 2.0 else ax
            phi = float(np.degrees(np.arctan2(u[1], u[0])) % 180)
            sd = side_domains(res, q, u, cq, L1)
            (da, ta), (db, tb) = sd["left"], sd["right"]
            nd = {d["id"]: d["n_atoms"] for d in res["domains"]}
            if da is not None and db is not None and (nd.get(da, 0) < 40 or nd.get(db, 0) < 40):
                cls, det = "boundary (adjacent domain too small to classify)", {}
            else: cls, det = classify(zone, phi, ta, tb, period, ctx["B"])
            pieces.append(dict(t=tc, phi=phi, cls=cls, det=det, da=da, db=db, ta=ta, tb=tb, sel=sel))
        # merge consecutive pieces of the same class and similar direction
        merged = []
        for p_ in pieces:
            if merged and merged[-1]["cls"] == p_["cls"] and adiff(merged[-1]["phi"], p_["phi"]) < 12:
                m = merged[-1]; m["sel"] = m["sel"] | p_["sel"]; m["n"] += 1; m["phis"].append(p_["phi"])
            else:
                merged.append(dict(p_, n=1, phis=[p_["phi"]]))
        nd = {d["id"]: d["n_atoms"] for d in res["domains"]}
        for m in merged:
            q = pts[m["sel"]]
            fit = interface_fit(res, q, m["da"], m["db"], L1) if (m["da"] is not None and m["db"] is not None and m["da"] != m["db"]) else None
            if fit is not None:                       # line between the two lattices (registry switch)
                cq, u, rms, nfit = fit; method = "domain interface"
            else:                                     # same lattice on both sides (fault band) or one side unresolved: center line of the band
                cq, u, rms, keep = tls_line(q, L1); nfit = int(keep.sum()); method = "misfit band"
            if u[0] < 0 or (u[0] == 0 and u[1] < 0): u = -u
            phi = float(np.degrees(np.arctan2(u[1], u[0])) % 180)
            cls, det = m["cls"], dict(m["det"])
            if m["da"] is not None and m["db"] is not None and nd.get(m["da"], 0) >= 40 and nd.get(m["db"], 0) >= 40:
                cls, det = classify(zone, phi, m["ta"], m["tb"], period, ctx["B"])           # class with the fitted direction
            for side, t_ in (("left", m["ta"]), ("right", m["tb"])):
                if t_ is not None:
                    det["plane_" + side], det["plane_dev_" + side] = plane_name(zone, (phi - t_) % 180)
            tt = (q - cq) @ u
            p0, p1 = cq + u * tt.min(), cq + u * tt.max()
            cross = (q - cq) @ np.array([-u[1], u[0]]); width = float(np.ptp(np.percentile(cross, [5, 95])) / L1)
            why = spurious_band(cls, p0, p1, len(q), width, L1, edge_tree)
            if why:
                res["_dropped_bands"].append(dict(phi=round(phi, 1), p0=p0.tolist(), p1=p1.tolist(), n_atoms=int(len(q)), reason=why)); continue
            segs.append(dict(width_L1=round(width, 2), cls=cls, phi=round(phi, 1), p0=p0.tolist(), p1=p1.tolist(), length_px=float(tt.max() - tt.min()),
                             n_atoms=int(len(q)), domain_left=m["da"], domain_right=m["db"], fit=method, fit_rms_L1=round(rms / L1, 3), n_fit=nfit,
                             theta_left=None if m["ta"] is None else round(m["ta"], 1), theta_right=None if m["tb"] is None else round(m["tb"], 1),
                             **det))
    res["_bnd_atoms"] = np.array(sorted(set(bnd_atoms)), int)
    segs.sort(key=lambda s: (round(s["p0"][1] / (3 * L1)), s["p0"][0]))
    for i, s in enumerate(segs, 1): s["id"] = i
    return segs


# ---------------------------------------------------------------- dislocations (Burgers circuits)
def find_dislocations(res, r_in=2.0, r_out=3.4, edge_dev=0.40, min_core_mis=0.08, max_cluster=40, min_cluster=3):
    """Burgers circuit around every atom: the atoms in the annulus r_in..r_out (units of the shortest lattice vector) are
    ordered by angle and consecutive atoms are linked; every link is indexed to an integer lattice vector. The sum of the
    indices around the loop is zero in a perfect crystal; a non-zero sum = a dislocation inside (closure = -b)."""
    ctx = res["_ctx"]; xy = ctx["xy"]; L1 = ctx["L1"]; Bpx = ctx["Bpx"]; period = ctx["period"]; N = len(xy)
    if N < 30: return []
    th0 = res["domains"][0]["theta"] if res["domains"] else res["info"]["global_theta"]
    th = th0 + ((res["theta"] - th0 + period / 2) % period - period / 2)          # one consistent integer basis (period-unwrapped)
    tree = cKDTree(xy); clo = np.zeros((N, 2)); ok = np.zeros(N, bool)
    for i in range(N):
        if res["edge"][i]: continue
        nb = np.array(tree.query_ball_point(xy[i], r_out * L1)); d = xy[nb] - xy[i]; r = np.hypot(d[:, 0], d[:, 1])
        m = r >= r_in * L1
        if m.sum() < 8: continue
        nb, d = nb[m], d[m]
        if np.abs(th[nb] - np.median(th[nb])).max() > 20.0: continue                 # loop crosses a boundary between differently oriented domains
        ang = np.arctan2(d[:, 1], d[:, 0]); o = np.argsort(ang); nb, d, ang = nb[o], d[o], ang[o]
        gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
        if gaps.max() > np.radians(100): continue
        a_, b_ = nb, np.roll(nb, -1); v = xy[b_] - xy[a_]
        if np.hypot(v[:, 0], v[:, 1]).max() > 2.6 * L1: continue
        the = 0.5 * (th[a_] + th[b_])
        M = np.einsum("nij,jk->nik", rot(the), Bpx.T); c = np.linalg.solve(M, v[:, :, None])[:, :, 0]; l = np.rint(c)
        if np.abs(c - l).max() > edge_dev: continue
        clo[i] = l.sum(0); ok[i] = True
    cand = np.nonzero(ok & (np.abs(clo).sum(1) > 0))[0]
    if len(cand) == 0: return []
    pairs = [(i, j) for i, j in cKDTree(xy[cand]).query_pairs(1.9 * L1) if np.all(clo[cand[i]] == clo[cand[j]])]
    G = coo_matrix((np.ones(max(len(pairs), 1)), ([p_[0] for p_ in pairs] or [0], [p_[1] for p_ in pairs] or [0])), shape=(len(cand), len(cand)))
    nc, lab = connected_components(G, directed=False); out = []
    ba = res.get("_bnd_atoms", np.array([], int)); btree = cKDTree(xy[ba]) if len(ba) else None
    for c in range(nc):
        mem = cand[lab == c]
        if len(mem) > max_cluster or len(mem) < min_cluster: continue
        pos = xy[mem].mean(0); bl = -clo[mem[0]]
        if btree is not None and btree.query(pos)[0] < 2.6 * L1: continue                 # inside a boundary strip, not an isolated dislocation
        near = np.array(tree.query_ball_point(pos, 1.6 * L1)); coremis = float(np.max(res["mis"][near])) if len(near) else 0.0
        if coremis < min_core_mis: continue
        ring = np.array(tree.query_ball_point(pos, r_out * L1)); thm = float(np.median(th[ring]))
        bpx = rot(thm)[0] @ Bpx.T @ bl; bn = bpx / ctx["pxnm"]
        if np.linalg.norm(bpx) > 1.6 * ctx["Lmax"]: continue                         # not a plausible Burgers vector
        out.append(dict(kind="dislocation, full lattice translation (projected Burgers vector)", x=float(pos[0]), y=float(pos[1]),
                        b_lattice=[int(bl[0]), int(bl[1])], b_nm=[float(bn[0]), float(bn[1])], b_mag_nm=float(np.linalg.norm(bn)),
                        n_triangles=int(len(mem)), core_misfit=round(coremis, 3), source="Burgers circuit"))
    out.sort(key=lambda q: -q["n_triangles"]); kept = []
    for q in out:
        if all(np.hypot(q["x"] - k["x"], q["y"] - k["y"]) > 3.0 * L1 for k in kept): kept.append(q)
    for i, q in enumerate(kept, 1):
        q["id"] = i; q["circuit"] = burgers_circuit(res, th, np.array([q["x"], q["y"]]), np.array(q["b_lattice"]))
    return kept


# two lattice vectors (integer indices in the basis B) along which the circuit legs run: orthogonal where the projection allows
LEGS = {"<110>": ((1, 0), (-1, 2)), "<100>": ((1, 0), (0, 1)), "<111>": ((1, 0), (-1, 2))}


def burgers_circuit(res, th, pos, b_lat, sizes=(3.0, 3.5, 2.5, 4.0, 4.5)):
    """Explicit FS/RH Burgers circuit for display (Hull & Bacon style): a closed rectangle of atom-to-atom steps
    M->N->O->P->M around the core in the real crystal; the same steps in the perfect reference crystal end at Q,
    and b = Q->M. Returns None when no clean circuit can be walked (crystal edge, boundary, missing atoms)."""
    ctx = res["_ctx"]; xy = ctx["xy"]; Bpx = ctx["Bpx"]; L1 = ctx["L1"]; tree = cKDTree(xy)
    e1, e2 = (np.array(v) for v in LEGS[ctx["zone"]])
    near = tree.query_ball_point(pos, 3.0 * L1); thm = float(np.median(th[near])) if near else float(np.median(th))
    step_px = lambda e, t: rot(t)[0] @ Bpx.T @ e
    a_, b_ = step_px(e1, thm), step_px(e2, thm)
    if a_[0] * b_[1] - a_[1] * b_[0] < 0: e1, e2 = e2, e1                # walk in the same sense as the annulus circuits of find_dislocations
    for h in sizes:                                                    # half-size of the rectangle, in nearest-neighbor spacings
        n1 = max(2, int(round(2 * h * L1 / np.linalg.norm(Bpx.T @ e1)))); n2 = max(2, int(round(2 * h * L1 / np.linalg.norm(Bpx.T @ e2))))
        corner = pos - 0.5 * n1 * step_px(e1, thm) - 0.5 * n2 * step_px(e2, thm)
        d0, M = tree.query(corner)
        if d0 > 0.6 * L1 or res["edge"][M]: continue
        path = [M]; steps = []; cpos = [0]; fail = False
        for e, n in ((e1, n1), (e2, n2), (-e1, n1), (-e2, n2)):
            for _ in range(n):
                cur = path[-1]; pred = xy[cur] + step_px(e, th[cur]); d, nxt = tree.query(pred)
                if d > 0.35 * L1 or res["edge"][nxt]: fail = True; break
                path.append(nxt); steps.append(e)
            if fail: break
            cpos.append(len(path) - 1)
        if fail: continue
        cur = path[-1]                                                  # close the loop in the real crystal: last link back to M
        if cur != M:
            c = np.linalg.solve(rot(0.5 * (th[cur] + th[M]))[0] @ Bpx.T, xy[M] - xy[cur]); l = np.rint(c)
            if np.abs(c - l).max() > 0.35 or np.abs(l).sum() > 3: continue
            path.append(M); steps.append(l.astype(int))
        S = np.array(steps); bc = -S.sum(0)
        if not bc.any(): continue                                       # this circuit does not enclose the core
        Bm = rot(thm)[0] @ Bpx.T                                        # perfect reference lattice, same orientation as the image
        ref = np.vstack([[0.0, 0.0], np.cumsum(S @ Bm.T, axis=0)])
        return dict(path=xy[path].tolist(), corners=[xy[path[k]].tolist() for k in cpos[:4]], corner_idx=cpos[:4], steps=S.tolist(), n_legs=[n1, n2],
                    ref_path=ref.tolist(), ref_basis=Bm.T.tolist(), b_lattice=bc.tolist(), b_px=(Bm @ bc).tolist(),
                    matches_detection=bool(np.array_equal(bc, b_lat)))
    return None


def sf_partials(xp, yp, lay, lab, p, theta_deg, pxnm, min_atoms=8, margin=2.5):
    """Shockley-type partial dislocations at the ends of stacking-fault planes in <110> (layer analysis of step 5).
    Burgers vector estimated from the registry jump (in units of the in-row period p) across the core. The jump is measured
    along the row and modulo p, so b_nm is the minimum-image in-row component, given in image coordinates like x and y."""
    names = {1: "CTB", 2: "ISF", 3: "ESF", 4: "MSF"}; th = np.radians(theta_deg); out = []; skipped = 0
    for k in (1, 2, 3, 4):
        layers = sorted(int(l) for l in np.unique(lay[lab == k]) if ((lab == k) & (lay == l)).sum() >= min_atoms)
        groups = []
        for l in layers:
            if groups and l - groups[-1][-1] <= (2 if k == 3 else 1): groups[-1].append(l)
            else: groups.append([l])
        for g in groups:
            m = (lab == k) & np.isin(lay, g); x0, x1 = xp[m].min(), xp[m].max(); ym = yp[m].mean()
            ext = np.isin(lay, range(g[0] - 1, g[-1] + 2)); xmin, xmax = xp[ext].min(), xp[ext].max()
            for side, xe in (("left", x0), ("right", x1)):
                if (xe - xmin <= margin * p) if side == "left" else (xmax - xe <= margin * p): continue
                best = None
                for Lyr, where in ((g[-1] + 1, "above"), (g[0] - 1, "below")):
                    sel = lay == Lyr
                    if sel.sum() < 6: continue
                    for xc in np.arange(xe - 5 * p, xe + 5 * p + 1e-9, p / 4):
                        xl = sel & (xp >= xc - 4 * p) & (xp <= xc - 0.5 * p); xr = sel & (xp >= xc + 0.5 * p) & (xp <= xc + 4 * p)
                        if xl.sum() < 3 or xr.sum() < 3: continue
                        fl = np.angle(np.exp(2j * np.pi * xp[xl] / p).mean()) / (2 * np.pi)
                        fr = np.angle(np.exp(2j * np.pi * xp[xr] / p).mean()) / (2 * np.pi)
                        d = ((fr - fl) + 0.5) % 1 - 0.5
                        if best is None or abs(d) > abs(best[0]): best = (float(d), where, float(xc))
                if best is None: continue
                d, where, xe = best
                if abs(abs(d) - 1 / 3) >= 0.13: skipped += 1; continue         # no clear p/3 registry jump: not a confirmed partial
                out.append(dict(kind="Shockley partial (end of %s plane)" % names[k],
                                x=float(xe * np.cos(th) - ym * np.sin(th)), y=float(xe * np.sin(th) + ym * np.cos(th)),
                                b_lattice=None, b_nm=[float(d * p / pxnm * np.cos(th)), float(d * p / pxnm * np.sin(th))], b_mag_nm=float(abs(d) * p / pxnm),
                                registry_jump=round(d, 3), displaced_side=where, plane=names[k], layers="%d-%d" % (g[0], g[-1]),
                                end=side, n_triangles=0, core_misfit=None, source="stacking-fault end"))
    return out, skipped
