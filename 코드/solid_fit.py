# Route C in place (2026-11-28): a textbook drawing of a solid is a parallel projection, usually oblique (y across, z up at full
# length, x slanted and shortened), which no camera rotation reproduces. So the projection itself is fitted: pixel = A (x, y, z) + t
# with A a 2x3 matrix and t the drawn origin, 8 unknowns, chosen so that the solid's edges and the coordinate axes, projected,
# lie on the printed ink (the same render-and-score as replot.py for plane figures). The solid is then drawn over the slide in
# that one view; nothing rotates.
import math
import numpy as np
import cv2
import sympy as sp
import replot as RP

VARS = ['x', 'y', 'z', 'r', 'theta', 'phi', 'rho']


def f_of(e):
    s = str(e).replace('^', '**')
    if not RP.SAFE.match(s):
        raise ValueError(s)
    return sp.lambdify([sp.Symbol(v) for v in VARS], sp.sympify(s, locals=dict(RP.LOCALS, **{v: sp.Symbol(v) for v in VARS})), modules=['numpy'])


def num(e):
    return float(f_of(e)(*[0] * 7))


def edges(S, k=80):
    """3D polylines that a drawing of the solid shows: the rim of its top and bottom faces, the vertical edges at the corners of the
    domain, and for spherical solids the rim and the cone's outline"""
    out = []; u = np.linspace(0, 1, k); Z0 = np.zeros_like(u)
    with np.errstate(all='ignore'):
        if S['type'] == 'z_between':
            O = S['over']; zf, zt = f_of(S['z_from']), f_of(S['z_to'])
            if O['type'] == 'rect':
                a, b, c, d = [num(v) for v in O['x'] + O['y']]
                sides = [(a + (b - a) * u, c + 0 * u), (b + 0 * u, c + (d - c) * u), (b - (b - a) * u, d + 0 * u), (a + 0 * u, d - (d - c) * u)]
            elif O['type'] == 'x_simple':
                a, b = num(O['x'][0]), num(O['x'][1]); g1, g2 = f_of(O['y'][0]), f_of(O['y'][1]); X = a + (b - a) * u
                lo = g1(X, 0, 0, 0, 0, 0, 0) + Z0; hi = g2(X, 0, 0, 0, 0, 0, 0) + Z0
                sides = [(X, lo), (b + 0 * u, lo[-1] + (hi[-1] - lo[-1]) * u), (X[::-1], hi[::-1]), (a + 0 * u, hi[0] + (lo[0] - hi[0]) * u)]
            elif O['type'] == 'y_simple':
                c, d = num(O['y'][0]), num(O['y'][1]); h1, h2 = f_of(O['x'][0]), f_of(O['x'][1]); Y = c + (d - c) * u
                lo = h1(0, Y, 0, 0, 0, 0, 0) + Z0; hi = h2(0, Y, 0, 0, 0, 0, 0) + Z0
                sides = [(lo, Y), (lo[-1] + (hi[-1] - lo[-1]) * u, d + 0 * u), (hi[::-1], Y[::-1]), (hi[0] + (lo[0] - hi[0]) * u, c + 0 * u)]
            else:
                a, b = num(O['theta'][0]), num(O['theta'][1]); r1, r2 = f_of(O['r'][0]), f_of(O['r'][1]); T = a + (b - a) * u
                R1 = r1(0, 0, 0, 0, T, 0, 0) + Z0; R2 = r2(0, 0, 0, 0, T, 0, 0) + Z0
                sides = [(R2 * np.cos(T), R2 * np.sin(T)), (R1 * np.cos(T), R1 * np.sin(T))]
            for X, Y in sides:
                top = np.stack([X, Y, zt(X, Y, 0, 0, 0, 0, 0) + Z0], 1); bot = np.stack([X, Y, zf(X, Y, 0, 0, 0, 0, 0) + Z0], 1)
                out += [top, bot]
                for P in (0, -1):                                              # vertical edge at each corner
                    out.append(np.stack([np.full(k, X[P]), np.full(k, Y[P]), bot[P, 2] + (top[P, 2] - bot[P, 2]) * u], 1))
        else:
            r2 = f_of(S['rho'][1]); p1, p2 = num(S['phi'][0]), num(S['phi'][1]); t1, t2 = num(S['theta'][0]), num(S['theta'][1])
            T = t1 + (t2 - t1) * u
            for ph in {p1, p2}:
                R = r2(0, 0, 0, 0, T, ph, 0) + Z0
                out.append(np.stack([R * np.sin(ph) * np.cos(T), R * np.sin(ph) * np.sin(T), R * np.cos(ph)], 1))
            PH = p1 + (p2 - p1) * u
            for th in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):              # meridians: the outline of a rounded top
                R = r2(0, 0, 0, 0, th + 0 * u, PH, 0) + Z0
                out.append(np.stack([R * np.sin(PH) * math.cos(th), R * np.sin(PH) * math.sin(th), R * np.cos(PH)], 1))
    return [e[np.isfinite(e).all(1)] for e in out if np.isfinite(e).all(1).sum() >= 2]


def faces(S, k=36):
    """the solid's surfaces as 3D grids (each an array (k+1, k+1, 3)): projected and filled, their outline is the silhouette a
    drawing shows for a curved solid (the round top of a sphere), which no rim curve gives"""
    out = []; u = np.linspace(0, 1, k + 1); U, V = np.meshgrid(u, u, indexing='ij'); Z0 = np.zeros_like(U)
    with np.errstate(all='ignore'):
        if S['type'] == 'z_between':
            O = S['over']; zf, zt = f_of(S['z_from']), f_of(S['z_to'])
            if O['type'] == 'rect':
                a, b, c, d = [num(v) for v in O['x'] + O['y']]; X = a + (b - a) * U; Y = c + (d - c) * V
            elif O['type'] == 'x_simple':
                a, b = num(O['x'][0]), num(O['x'][1]); X = a + (b - a) * U; lo = f_of(O['y'][0])(X, 0, 0, 0, 0, 0, 0) + Z0; hi = f_of(O['y'][1])(X, 0, 0, 0, 0, 0, 0) + Z0; Y = lo + (hi - lo) * V
            elif O['type'] == 'y_simple':
                c, d = num(O['y'][0]), num(O['y'][1]); Y = c + (d - c) * V; lo = f_of(O['x'][0])(0, Y, 0, 0, 0, 0, 0) + Z0; hi = f_of(O['x'][1])(0, Y, 0, 0, 0, 0, 0) + Z0; X = lo + (hi - lo) * U
            else:
                a, b = num(O['theta'][0]), num(O['theta'][1]); T = a + (b - a) * U
                lo = f_of(O['r'][0])(0, 0, 0, 0, T, 0, 0) + Z0; hi = f_of(O['r'][1])(0, 0, 0, 0, T, 0, 0) + Z0; R = lo + (hi - lo) * V; X, Y = R * np.cos(T), R * np.sin(T)
            for f in (zt, zf):
                out.append(np.stack([X, Y, f(X, Y, 0, 0, 0, 0, 0) + Z0], -1))
        else:
            r1, r2 = f_of(S['rho'][0]), f_of(S['rho'][1]); p1, p2 = num(S['phi'][0]), num(S['phi'][1]); t1, t2 = num(S['theta'][0]), num(S['theta'][1])
            PH = p1 + (p2 - p1) * U; TH = t1 + (t2 - t1) * V; R = r2(0, 0, 0, 0, TH, PH, 0) + Z0
            out.append(np.stack([R * np.sin(PH) * np.cos(TH), R * np.sin(PH) * np.sin(TH), R * np.cos(PH)], -1))
            Rc = (r2(0, 0, 0, 0, TH, p2 + 0 * U, 0) + Z0) * U                     # the cone phi = p2, from the origin out to the surface
            out.append(np.stack([Rc * math.sin(p2) * np.cos(TH), Rc * math.sin(p2) * np.sin(TH), Rc * math.cos(p2)], -1))
    return [np.nan_to_num(g, nan=0.0) for g in out]


def outline(p, F, W, H):
    """the outline of the solid filled in projection p: boundary pixels of the union of its projected faces"""
    m = np.zeros((H, W), np.uint8)
    for g in F:
        P = project(g.reshape(-1, 3), p).reshape(g.shape[0], g.shape[1], 2)
        q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 2)
        q = q[np.isfinite(q).all((1, 2)) & (np.abs(q) < 1e5).all((1, 2))]
        for poly in np.round(q).astype(np.int32):                             # one by one: fillPoly on a list cancels overlaps (even-odd)
            cv2.fillConvexPoly(m, poly, 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))          # rounding leaves cracks between faces: not outline
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(edge)
    return np.stack([xs, ys], 1).astype(float), int(m.sum())


def extent(S):
    P = np.concatenate(edges(S)); return np.abs(P).max(0) + 1e-9


def project(P, p):
    """pixel = (A X + t) / (1 + w . X): a parallel projection, with a small perspective term w when p has 11 numbers"""
    A = np.array(p[:6]).reshape(2, 3); t = np.array(p[6:8]); Q = P @ A.T + t
    if len(p) >= 11:
        Q = Q / (1.0 + P @ np.array(p[8:11]))[:, None]
    return Q


def axes_rays(L):
    """the drawn coordinate axes from the origin (positive directions), each L long in data units"""
    u = np.linspace(0, 1, 120)[:, None]
    return [u * np.array([[L[0] * 1.5, 0, 0]]), u * np.array([[0, L[1] * 1.5, 0]]), u * np.array([[0, 0, L[2] * 1.5]])]


def score(p, lines, D, off=0.25, outside_off=True):
    """outside_off False: a part drawn off the picture is unknown, not wrong (a picture may cut the solid off)"""
    H, W = D.shape; P = []; outside = 0
    for l in lines:
        Q = RP.resample(project(l, p)); inside = (Q[:, 0] >= 0) & (Q[:, 0] < W - 1) & (Q[:, 1] >= 0) & (Q[:, 1] < H - 1)
        outside += int((~inside).sum()) if outside_off else 0; Q = Q[inside]                         # drawn off the picture counts as off the ink
        if len(Q):
            P.append(Q)
    if not P:
        return -off * outside
    P = np.concatenate(P); d = D[P[:, 1].astype(int), P[:, 0].astype(int)]; w = np.exp(-(d / 1.5) ** 2)
    key = (P[:, 1].astype(int) // 2) * (W // 2 + 1) + (P[:, 0].astype(int) // 2)
    o = np.lexsort((-w, key)); key, w = key[o], w[o]; first = np.concatenate([[True], key[1:] != key[:-1]])
    return float(w[first].sum()) - off * float((d > 3).sum() + outside)


def find_axes(im):
    """the three drawn axes of a textbook 3D figure (2026-11-28): long straight dark strokes, z the longest near-vertical one, y the
    one leaving it to the right, x the one leaving it downwards; the origin where they meet. Returns (origin, unit x, unit y, unit z)
    in pixels (image y downwards), or None"""
    H, W = im.shape[:2]; lum = im.mean(axis=2); dark = (lum < 0.45).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(dark, 1, np.pi / 360, threshold=60, minLineLength=int(0.22 * min(W, H)), maxLineGap=6)
    if segs is None:
        return None
    S = [s.astype(float) for s in np.asarray(segs).reshape(-1, 4)]; L = lambda s: math.hypot(s[2] - s[0], s[3] - s[1])
    vert = [s for s in S if abs(s[2] - s[0]) <= 0.06 * L(s)]
    if not vert:                                                               # the z axis may show only a short stub above the solid
        short = cv2.HoughLinesP(dark, 1, np.pi / 360, threshold=30, minLineLength=int(0.07 * min(W, H)), maxLineGap=4)
        if short is not None:
            vert = [s.astype(float) for s in np.asarray(short).reshape(-1, 4) if abs(s[2] - s[0]) <= 0.06 * math.hypot(s[2] - s[0], s[3] - s[1])]
    if not vert:
        return None
    z = max(vert, key=L); zx = (z[0] + z[2]) / 2; ztop, zbot = min(z[1], z[3]), max(z[1], z[3])
    # the z axis is often hidden below some height (behind the solid): the origin is where the x and y axis lines, extended, meet,
    # and it must lie on the z axis line below the top of the visible z axis
    others = [s for s in S if not np.array_equal(s, z) and abs(s[2] - s[0]) > 0.2 * L(s)]
    # a shaded mesh surface gives dozens of near-parallel strokes side by side; an axis is one line (a few duplicates at most)
    def ang_off(s):
        a = math.atan2(s[3] - s[1], s[2] - s[0]) % math.pi; n = np.array([-math.sin(a), math.cos(a)]); return a, float(n @ s[:2])
    AO = [ang_off(s) for s in others]
    crowd = [sum(1 for (b, ob) in AO if min(abs(a - b), math.pi - abs(a - b)) < math.radians(4) and 1 < abs(o - ob) < 40) for (a, o) in AO]
    others = [s for s, c in zip(others, crowd) if c <= 4]
    def inter(s, t):
        p, r = np.array(s[:2]), np.array(s[2:]) - np.array(s[:2]); q, u = np.array(t[:2]), np.array(t[2:]) - np.array(t[:2])
        den = r[0] * u[1] - r[1] * u[0]
        if abs(den) < 1e-9:
            return None
        k = ((q - p)[0] * u[1] - (q - p)[1] * u[0]) / den; return p + k * r
    def away(s, O):
        far = np.array(s[:2]) if np.hypot(*(np.array(s[:2]) - O)) > np.hypot(*(np.array(s[2:]) - O)) else np.array(s[2:])
        d = far - O; return d / max(np.linalg.norm(d), 1e-9), np.linalg.norm(d)
    best = None
    for sy in others:
        for sx in others:
            if np.array_equal(sx, sy):
                continue
            O = inter(sx, sy)
            if O is None or abs(O[0] - zx) > 0.06 * W or O[1] < ztop + 0.2 * L(z):
                continue
            dy, ny = away(sy, O); dx, nx = away(sx, O)
            # y goes right; x goes down (left or right: some books slant it down-right), clearly apart from y
            if not (dy[0] > 0.6 and dy[1] < 0.6) or not (dx[1] > 0.25) or float(dx @ dy) > 0.9 or min(nx, ny) < 0.2 * min(W, H):
                continue
            low = O[1] >= zbot - 0.05 * L(z)                                   # at or below where the drawn z axis ends
            key = (low, nx + ny)
            if best is None or key > best[0]:
                best = (key, np.array([zx, O[1]]), dx, dy)
    if best is None:
        return None
    return best[1], best[2], best[3], np.array([0.0, -1.0])


def fit_axes(im, S):
    """the projection from the drawn axes: origin and directions measured, only the three scales fitted to the solid's edges"""
    from scipy.optimize import minimize
    ax = find_axes(im)
    if ax is None:
        return None
    O, ux, uy, uz = ax; H, W = im.shape[:2]
    # outlines, not ink: a solid's faces are filled, and a filled face would count as ink wherever an edge falls on it
    g = cv2.GaussianBlur((im.mean(axis=2) * 255).astype(np.uint8), (3, 3), 0); ink = cv2.Canny(g, 40, 110) > 0
    D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3); E = edges(S); L = extent(S); F = faces(S)
    def total(p):                                                              # rims and the filled outline, each pixel counted once
        o, area = outline(p, F, W, H)
        if area < 50:
            return -1e9
        Q = o[::2]; d = D[Q[:, 1].astype(int), Q[:, 0].astype(int)]
        return score(p, E, D) + float(np.exp(-(d / 1.5) ** 2).sum()) - 0.25 * float((d > 3).sum())
    # textbook drawings keep y and z at one scale and draw x slanted and shortened (a cabinet-like projection): two unknowns, the
    # scale s and the shortening k of x. Fitting three free scales instead found degenerate answers (2026-11-28).
    P = lambda q: list(np.concatenate([np.stack([ux * math.exp(q[0]) * q[1], uy * math.exp(q[0]), uz * math.exp(q[0])], 1).reshape(-1), O]))
    best = None
    for ls in np.linspace(math.log(0.08 * min(W, H) / max(L.max(), 1e-9)), math.log(1.2 * min(W, H) / max(L.max(), 1e-9)), 60):
        for k in np.linspace(0.3, 1.1, 17):
            sc = total(P([ls, k]))
            if best is None or sc > best[0]:
                best = (sc, [ls, k])
    res = minimize(lambda q: -total(P(q)), np.array(best[1]), method='Nelder-Mead', options={'maxiter': 300, 'xatol': 1e-4})
    # then the three scales apart, starting from that answer (a book may draw z a little taller than y): kept only if better.
    # From scratch this found degenerate answers; from a near-right start it only corrects (2026-11-28, the half-cylinder)
    P3 = lambda q: list(np.concatenate([np.stack([ux * math.exp(q[0]), uy * math.exp(q[1]), uz * math.exp(q[2])], 1).reshape(-1), O]))
    ls, k = res.x; q0 = np.array([ls + math.log(max(k, 1e-3)), ls, ls])
    r3 = minimize(lambda q: -total(P3(q)), q0, method='Nelder-Mead', options={'maxiter': 400, 'xatol': 1e-4, 'initial_simplex': np.array([q0, q0 + [.08, 0, 0], q0 + [0, .08, 0], q0 + [0, 0, .08]])})
    p = P3(r3.x) if -r3.fun > -res.fun else P(res.x); best_s = max(-r3.fun, -res.fun)
    # a slight perspective (the far end drawn smaller): three more numbers, from zero, kept only if better
    if True:
        A0 = np.array(p[:6]).reshape(2, 3); t0 = np.array(p[6:8])
        def P4(w):                                                             # keep the origin where it is: t stays, A scaled by (1 + 0) at X = 0
            return list(A0.reshape(-1)) + list(t0) + list(w)
        sc = 1.0 / max(L.max(), 1e-9); w0 = np.zeros(3)
        r4 = minimize(lambda w: -total(P4(w)), w0, method='Nelder-Mead', options={'maxiter': 300, 'xatol': 1e-5, 'initial_simplex': np.array([w0, [.05 * sc, 0, 0], [0, .05 * sc, 0], [0, 0, .05 * sc]])})
        def on_of(pp):
            v = []
            for l in E:
                Q = RP.resample(project(l, pp)); Q = Q[(Q[:, 0] >= 0) & (Q[:, 0] < W - 1) & (Q[:, 1] >= 0) & (Q[:, 1] < H - 1)]
                if len(Q):
                    v.append((D[Q[:, 1].astype(int), Q[:, 0].astype(int)] <= 2.5).mean())
            return float(np.mean(v)) if v else 0.0
        if -r4.fun > best_s + 1 and on_of(P4(r4.x)) > on_of(p) + 0.02:      # only when the edges really sit better on the outline
            p = P4(r4.x)
    on = []
    for l in E:
        Q = RP.resample(project(l, p)); Q = Q[(Q[:, 0] >= 0) & (Q[:, 0] < W - 1) & (Q[:, 1] >= 0) & (Q[:, 1] < H - 1)]
        if len(Q):
            on.append((D[Q[:, 1].astype(int), Q[:, 0].astype(int)] <= 2.5).mean())
    return [float(v) for v in p], float(np.mean(on)) if on else 0.0


def fit(im, S):
    """the projection that puts the solid's edges and the axes on the ink: starts from textbook-like projections (x slanted
    down-left, y right, z up) at several sizes and origins, then Nelder-Mead over all 8 numbers"""
    from scipy.optimize import minimize
    H, W = im.shape[:2]; ink = __import__('candidates').ink_soft(im)
    D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    E = edges(S); L = extent(S); lines = E + axes_rays(L)
    starts = []
    for sx in (0.45, 0.6):                                                     # x drawn shortened, slanted down-left
        for ang in (200, 215, 230):
            for ylean in (0.0, 0.15, 0.3):                                     # y drawn right, a little down in some books
                for size in (0.3, 0.45, 0.6):
                    s = size * min(W, H) / max(L[1], L[2], 1e-9)
                    a = math.radians(ang)
                    A = [s * sx * math.cos(a), s, 0.0, -s * sx * math.sin(a), s * ylean, -s]
                    for ox in (0.25, 0.4, 0.55):
                        for oy in (0.65, 0.8):
                            starts.append(A + [ox * W, oy * H])
    sc = sorted(((score(p, lines, D, off=0.0), p) for p in starts), key=lambda c: -c[0])
    best = None
    for s0, p in sc[:5]:
        res = minimize(lambda q: -score(q, lines, D), np.array(p), method='Nelder-Mead', options={'maxiter': 2500, 'xatol': 1e-3, 'fatol': 0.5})
        if best is None or -res.fun > best[0]:
            best = (-res.fun, res.x)
    p = best[1]
    on = []
    for l in E:
        Q = RP.resample(project(l, p)); Q = Q[(Q[:, 0] >= 0) & (Q[:, 0] < W - 1) & (Q[:, 1] >= 0) & (Q[:, 1] < H - 1)]
        if len(Q):
            on.append((D[Q[:, 1].astype(int), Q[:, 0].astype(int)] <= 2.5).mean())
    return [float(v) for v in p], float(np.mean(on)) if on else 0.0


def bend_eval(X, bend):
    """3D points X (n, 3) moved by a bend from bend_fit (None: unchanged): along each axis j, t -> t + L_j (c_j1 u + c_j2 u^2),
    u = t / L_j: a stretch that may differ between the two ends of the axis"""
    if not bend:
        return X
    L = np.array(bend['L']); c = np.array(bend['c']); U = X / L
    return X + L * (c[:, 0] * U + c[:, 1] * U * U)


def bend_fit(im, S, p):
    """Display only: the solid stays exact, but a textbook drawing is not always to scale (m032: the left end of the half-cylinder
    is drawn about 45 px too far right, while the labelled points and the right end fit one parallel projection to within 7 px).
    After the projection fit, each axis of the solid gets a small stretch that may differ at its two ends (6 numbers), chosen by
    the same score as the projection (rims and filled outline on the drawn edges, the part drawn off the picture not counted: the picture may cut the solid off, and counting it as off pushed the
    whole end inside the border, 20 px too far). Moving
    the solid, not the picture plane, moves a whole end together, also the part the picture cuts off (tried first: a picture-plane
    warp moved the cut-off corner 9 px of 40; a nearest-edge (ICP) bend slid along the arch instead of moving the end).
    Kept only when the outline really sits closer and the rims do not get worse.
    Returns (bend or None, on-outline before, on-outline after)."""
    from scipy.optimize import minimize
    H, W = im.shape[:2]; diag = math.hypot(W, H)
    g = cv2.GaussianBlur((im.mean(axis=2) * 255).astype(np.uint8), (3, 3), 0); ink = cv2.Canny(g, 40, 110) > 0
    D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    L = extent(S); Fg = faces(S); E = edges(S)
    B = lambda q: {'L': [float(v) for v in L], 'c': np.asarray(q, float).reshape(3, 2).tolist()}

    def total(q):                                                              # as in fit_axes: rims and the filled outline
        b = B(q); Fb = [bend_eval(f.reshape(-1, 3), b).reshape(f.shape) for f in Fg]
        o, area = outline(p, Fb, W, H)
        if area < 50:
            return -1e9
        Q = o[::2]; d = D[Q[:, 1].astype(int), Q[:, 0].astype(int)]
        return score(p, [bend_eval(l, b) for l in E], D, outside_off=False) + float(np.exp(-(d / 1.5) ** 2).sum()) - 0.25 * float((d > 3).sum())

    q0 = np.zeros(6); best = (total(q0), q0)
    for j in range(3):                                                         # one axis at a time first: a coarse look at each end
        for c1 in np.linspace(-0.15, 0.15, 7):
            for c2 in np.linspace(-0.15, 0.15, 7):
                q = best[1].copy(); q[2 * j:2 * j + 2] = [c1, c2]; v = total(q)
                if v > best[0]:
                    best = (v, q)
    res = minimize(lambda q: -total(q), best[1], method='Nelder-Mead', options={'maxiter': 600, 'xatol': 1e-4, 'initial_simplex': np.vstack([best[1]] + [best[1] + 0.02 * np.eye(6)[k] for k in range(6)])})
    q = res.x if -res.fun > best[0] else best[1]; bend = B(q)

    def sil(bb):                                                               # outline: mean distance to the drawn edges (capped)
        Fb = [bend_eval(f.reshape(-1, 3), bb).reshape(f.shape) for f in Fg]; o, _ = outline(p, Fb, W, H); Q = o[::2]
        return float(np.minimum(D[Q[:, 1].astype(int), Q[:, 0].astype(int)], 12).mean())

    def on(bb):                                                                # rims on the drawn edges, as fit_axes reports
        v = []
        for l in E:
            Q = RP.resample(project(bend_eval(l, bb), p))
            if np.hypot(*(Q.max(0) - Q.min(0))) < 3:                           # a vertical edge of zero height is one point: not an edge
                continue
            Q = Q[(Q[:, 0] >= 0) & (Q[:, 0] < W - 1) & (Q[:, 1] >= 0) & (Q[:, 1] < H - 1)]
            if len(Q):
                v.append((D[Q[:, 1].astype(int), Q[:, 0].astype(int)] <= 2.5).mean())
        return float(np.mean(v)) if v else 0.0
    s0, s1, o0, o1 = sil(None), sil(bend), on(None), on(bend)
    R = np.concatenate(E); shift = float(np.hypot(*(project(bend_eval(R, bend), p) - project(R, p)).T).max())
    print('  bend %s: outline distance %.2f -> %.2f px, rims on outline %.2f -> %.2f, largest shift %.0f px' % (np.round(q, 3).tolist(), s0, s1, o0, o1, shift))
    if s1 < 0.85 * s0 and o1 >= o0 - 0.02 and shift <= 0.12 * diag:
        return bend, o0, o1
    return None, o0, o0
