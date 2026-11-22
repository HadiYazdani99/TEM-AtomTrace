"""Synthetic projected-FCC test structures with known defects (positions in nm)."""
import numpy as np
A = 0.357
def lattice(zone_basis, theta_deg, half=6.0, rng=None):
    B = zone_basis; n = int(half / np.linalg.norm(B, axis=1).min()) + 3
    P = np.array([m * B[0] + k * B[1] for m in range(-n, n + 1) for k in range(-n, n + 1)])
    t = np.radians(theta_deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    P = P @ R.T; return P[(np.abs(P) < half).all(1)]
def reflect(P, line_deg):
    t = np.radians(line_deg); u = np.array([np.cos(t), np.sin(t)]); return 2 * np.outer(P @ u, u) - P
def twin_boundary(kind, theta0=10.0, half=5.0, jit=0.006, seed=0):
    """<110> lattice: matrix + mirror twin. kind 'ctb' (boundary on the {111} trace) or 'itb' (perpendicular, {112})."""
    from lattice3 import basis, trace_angles
    B = basis("<110>", A); rng = np.random.default_rng(seed)
    P = lattice(B, theta0, half); T = trace_angles("<110>", theta0, B)[0]           # a {111} trace direction
    phi = T if kind == "ctb" else T + 90.0
    n = np.array([-np.sin(np.radians(phi)), np.cos(np.radians(phi))])
    side = P @ n; Pm = P[side > 0.0]
    Q = reflect(P, T); Qt = Q[(Q @ n) <= 0.0]
    X = np.vstack([Pm, Qt]); 
    from scipy.spatial import cKDTree
    keep = np.ones(len(X), bool); tr = cKDTree(X); 
    for i, j in tr.query_pairs(0.45 * 0.6124 * A):
        if keep[i] and keep[j]: keep[j] = False
    X = X[keep] + rng.normal(0, jit, (keep.sum(), 2)); return X, phi, T
def edge_dislocation(zone="<111>", b=(1, 0), theta0=0.0, half=5.0, jit=0.004, seed=0, nu=0.33):
    from lattice3 import basis
    B = basis(zone, A); P = lattice(B, theta0, half); bvec = (b[0] * B[0] + b[1] * B[1]); bm = np.linalg.norm(bvec)
    t = np.radians(theta0); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); bvec = R @ bvec
    ex = bvec / bm; ey = np.array([-ex[1], ex[0]]); c = np.array([0.13, 0.07])
    d = P - c; x = d @ ex; y = d @ ey; r2 = x * x + y * y + 1e-9
    ux = bm / (2 * np.pi) * (np.arctan2(y, x) + x * y / (2 * (1 - nu) * r2))
    uy = -bm / (2 * np.pi) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2) + (x * x - y * y) / (4 * (1 - nu) * r2))
    Q = P + np.outer(ux, ex) + np.outer(uy, ey); rng = np.random.default_rng(seed)
    return Q + rng.normal(0, jit, Q.shape), c, bvec
def layer_model(signs, nx=30, jit=0.004, seed=0, partial=None):
    """<110> edge-on layers. signs = +1/-1 per interface. partial=(layer0, x0, +1/-1): layers > layer0 shifted by
    +-p/3 for x > x0 (a stacking fault ending at x0 = Shockley partial)."""
    p = 0.6124 * A; d = 0.5774 * A; rng = np.random.default_rng(seed); pts = []; cum = 0.0
    for l in range(len(signs) + 1):
        if l > 0: cum += signs[l - 1] * p / 3
        x = cum + p * np.arange(-nx // 2, nx // 2 + 1)
        if partial and l > partial[0]: x = np.where(x > partial[1], x + partial[2] * p / 3, x)
        pts += [(xx, l * d) for xx in x]
    P = np.array(pts); return P + rng.normal(0, jit, P.shape)
