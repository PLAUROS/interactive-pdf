# Route A (2026-11-28): a figure whose curves are known as equations is drawn again from the equations, placed on the picture by
# fitting the axis scales (and any unknown constants) to the ink, and scored by how much of the drawn curve lies on ink.
# The equations come from a figure spec (by hand for now; later from the model reading the figure and the page text).
# CV does no judging here: it measures where the given curves fall and how well they agree with the printed ink.
#
# spec = {"curves": [{"id": "C1", "form": "y" | "x" | "implicit", "expr": "x**2", "label": "..."}],
#         "params": ["a", "b"],                      # unknown printed constants, fitted with the scales
#         "regions": [{"id": "R1", "between": ["C1", "C2" or "axis"], "x_from": "0", "x_to": "1"}]}
#   form "y": y = expr(x); form "x": x = expr(y); form "implicit": expr(x, y) = 0
# The axes are the picked candidates; the data origin is where they cross.
import json, math, re
import numpy as np
import cv2
import sympy as sp
import contourpy
import cvkit as K, candidates as C

FUNCS = {'sin', 'cos', 'tan', 'exp', 'log', 'ln', 'sqrt', 'cosh', 'sinh', 'tanh', 'asin', 'acos', 'atan', 'asinh', 'acosh', 'atanh',
         'arcsin', 'arccos', 'arctan', 'abs', 'Abs', 'pi', 'E', 'e', 'sec', 'csc', 'cot'}
SAFE = re.compile(r'^[0-9A-Za-z_+\-*/^().,\s]*$')
LOCALS = {'ln': sp.log, 'arcsin': sp.asin, 'arccos': sp.acos, 'arctan': sp.atan, 'abs': sp.Abs, 'e': sp.E}


def compile_expr(s, names):
    """an expression string from a spec as a numpy function of the given names; only arithmetic, numbers, the listed functions and
    the given names are accepted (the string is never run as code otherwise)"""
    s = str(s).replace('^', '**')
    if not SAFE.match(s):
        raise ValueError('characters not allowed in %r' % s)
    for w in re.findall(r'[A-Za-z_][A-Za-z_0-9]*', s):                        # a name may carry digits: V_0, R_1 (2026-11-29)
        if w not in FUNCS and w not in names:
            raise ValueError('unknown name %r in %r' % (w, s))
    syms = {n: sp.Symbol(n) for n in names}
    e = sp.sympify(s, locals=dict(LOCALS, **syms))
    return sp.lambdify([syms[n] for n in names], e, modules=['numpy'])


class Placed:
    """the spec placed on one picture: data (x, y) -> pixel (ox + sx x, oy - sy y)"""
    def __init__(self, spec, W, H, ox, oy):
        self.spec, self.W, self.H, self.ox, self.oy = spec, W, H, ox, oy
        self.params = list(spec.get('params') or []); self.typical = dict(spec.get('typical') or {})
        names = ['x', 'y'] + self.params
        self.fn = {}; self.rng = {}
        for c in spec['curves']:
            self.fn[c['id']] = (c['form'], compile_expr(c['expr'], names))
            r = c.get('x_range')                                                 # the stretch of x the figure draws (a principal branch)
            if r and len(r) == 2:
                self.rng[c['id']] = tuple(compile_expr(v, self.params) if v not in (None, '') else None for v in r)

    def scale_guess(self):
        """(px per x unit, px per y unit) if the curves' own drawn stretches say how big the numbers on each axis are: the largest x
        drawn reaches the right end of the picture, the largest y the top (2026-11-29). Axes in very different units (months across,
        tons up) put the y scale thousands of times below the x scale, far outside a search made around equal scales."""
        xm = ym = 0.0; pv = [1.0] * len(self.params)
        with np.errstate(all='ignore'):
            for cid, (form, f) in self.fn.items():
                if form != 'y' or cid not in self.rng:
                    continue
                a_, b_ = self.rng[cid]
                try:
                    lo = float(a_(*pv)) if a_ else None; hi = float(b_(*pv)) if b_ else None
                except Exception:
                    continue
                if lo is None or hi is None or not np.isfinite([lo, hi]).all() or hi <= lo:
                    continue
                x = np.linspace(lo, hi, 200); y = np.asarray(f(x, 0 * x, *pv), float) * np.ones_like(x)
                if np.isfinite(y).any():
                    xm = max(xm, abs(lo), abs(hi)); ym = max(ym, float(np.nanmax(np.abs(y))))
        if xm <= 0 or ym <= 0:
            return None
        return max(self.W - self.ox, self.ox, 1.0) / xm, max(self.oy, self.H - self.oy, 1.0) / ym

    def render(self, theta, step=0.5, coarse=1):
        """pixel polylines of every curve for theta = [log sx, log sy, *params]: {id: [array (n, 2)]}"""
        sx, sy = math.exp(theta[0]), math.exp(theta[1]); pv = list(theta[2:])
        W, H, ox, oy = self.W, self.H, self.ox, self.oy; out = {}
        with np.errstate(all='ignore'):
            for cid, (form, f) in self.fn.items():
                lines = []; lo, hi = -np.inf, np.inf
                if cid in self.rng:
                    a_, b_ = self.rng[cid]
                    lo = float(a_(*pv)) if a_ else -np.inf; hi = float(b_(*pv)) if b_ else np.inf
                if form == 'y':
                    X = np.arange(0, W, step); x = (X - ox) / sx
                    y = np.asarray(f(x, 0 * x, *pv), float) * np.ones_like(x); y[(x < lo) | (x > hi)] = np.nan; Y = oy - sy * y
                    lines = _split(np.stack([X, Y], 1), H)
                elif form == 'x':
                    Y = np.arange(0, H, step); y = (oy - Y) / sy
                    x = np.asarray(f(0 * y, y, *pv), float) * np.ones_like(y); x[(x < lo) | (x > hi)] = np.nan; X = ox + sx * x
                    lines = _split(np.stack([X, Y], 1), H, W, vertical=True)
                else:
                    g = max(1, coarse); Xs = np.arange(0, W, g, dtype=float); Ys = np.arange(0, H, g, dtype=float)
                    XX, YY = np.meshgrid(Xs, Ys); F = np.asarray(f((XX - ox) / sx, (oy - YY) / sy, *pv), float) * np.ones_like(XX)
                    xd = (XX - ox) / sx; F[(xd < lo) | (xd > hi)] = np.nan
                    if np.isfinite(F).sum() > 10:
                        F = np.where(np.isfinite(F), F, np.nan)
                        gen = contourpy.contour_generator(Xs, Ys, F)
                        lines = [l for l in gen.lines(0.0) if len(l) >= 2]
                out[cid] = lines
        return out


def _split(P, H, W=None, vertical=False):
    """a sampled polyline cut where it is not finite, leaves the picture by far, or jumps (a pole)"""
    ok = np.isfinite(P).all(1)
    if vertical:
        ok &= (P[:, 0] > -W) & (P[:, 0] < 2 * W)
    else:
        ok &= (P[:, 1] > -H) & (P[:, 1] < 2 * H)
    out = []; cur = []
    for k in range(len(P)):
        if not ok[k] or (cur and np.abs(P[k] - cur[-1]).max() > 60):
            if len(cur) >= 2:
                out.append(np.array(cur))
            cur = [P[k]] if ok[k] else []
        else:
            cur.append(P[k])
    if len(cur) >= 2:
        out.append(np.array(cur))
    return out


def resample(line, d=1.0):
    seg = np.hypot(*np.diff(line, axis=0).T); L = np.concatenate([[0], np.cumsum(seg)])
    if L[-1] < d:
        return line
    t = np.arange(0, L[-1], d)
    return np.stack([np.interp(t, L, line[:, 0]), np.interp(t, L, line[:, 1])], 1)


TEXT_OUT = True        # switch for before/after measurements


def ink_field(im, x_line, y_line, pad=2):
    """distance to the nearest ink that is not an axis and not printed text, and that ink. (2026-11-29) the text is what the OCR
    reads as words (ocr_text.text_ink): a fitted line is no longer paid for running on into a label below the axis"""
    import ocr_text as OT
    ink = C.ink_soft(im).copy(); H, W = ink.shape
    if TEXT_OUT:
        ink &= ~OT.text_ink_of(im, ink)
    for l in (x_line, y_line):
        if l is None:
            continue
        p = int(round(l['pos'])); t = max(int(l['thick']), 1) // 2 + pad
        if l['dir'] == 'h':
            ink[max(p - t, 0):p + t + 1, max(l['a'], 0):l['b'] + 1] = False
        else:
            ink[max(l['a'], 0):l['b'] + 1, max(p - t, 0):p + t + 1] = False
    D = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    return ink, D


def _pts(lines, W, H):
    P = [resample(l) for l in lines if len(l) >= 2]
    if not P:
        return np.zeros((0, 2))
    P = np.concatenate(P); keep = (P[:, 0] >= 0) & (P[:, 0] < W - 1) & (P[:, 1] >= 0) & (P[:, 1] < H - 1)
    return P[keep]


class Fields(np.ndarray):
    """(2026-11-29) the distance-to-ink field of the whole picture, carrying one field per curve id (.per) where the ink of that curve
    is known (the model chose its numbered pieces, ink_pieces): each curve is then measured against its own ink only, so two
    formulas cannot both settle on one printed line. Behaves as the whole-picture field everywhere else."""
    def __new__(cls, D, per):
        o = np.asarray(D).view(cls); o.per = dict(per); return o

    def __array_finalize__(self, obj):
        self.per = getattr(obj, 'per', {})


def field(D, cid):
    """the field a curve is measured against: its own (Fields.per) or the whole picture's"""
    per = getattr(D, 'per', None)
    return np.asarray(per[cid]) if per and cid in per else np.asarray(D)


def score(placed, D, theta, coarse=1, off=None, sigma=1.5):
    """how much drawn length lies on ink: points 1 px apart weigh exp(-(d/1.5)^2), and each 2 px cell of the picture counts once over
    all curves together. Without the once-only rule a scale that squeezes one curve onto another one's ink (tanh flattened onto
    its dashed asymptotes y = 1 and y = -1) is paid twice for the same ink and wins."""
    H, W = D.shape; P = []; dd = []
    for cid, lines in placed.render(theta, step=1.0 if coarse > 1 else 0.5, coarse=coarse).items():
        Q = _pts(lines, W, H)
        if len(Q):
            P.append(Q); dd.append(field(D, cid)[Q[:, 1].astype(int), Q[:, 0].astype(int)])
    if not P:
        return 0.0
    P = np.concatenate(P); d = np.concatenate(dd); w = np.exp(-(d / sigma) ** 2)
    key = (P[:, 1].astype(int) // 2) * (W // 2 + 1) + (P[:, 0].astype(int) // 2)
    order = np.lexsort((-w, key)); key, w = key[order], w[order]
    first = np.concatenate([[True], key[1:] != key[:-1]])
    # drawn length off the ink costs a little: otherwise a scale that packs a periodic curve (tan x squeezed to a few pixels per
    # period) into dense strokes covers every ink pixel of the picture and wins
    return float(w[first].sum()) - (OFF_INK if off is None else off) * float((d > max(3, 2 * sigma)).sum())


OFF_INK = 0.25


def _scan(placed, D, th, g, rounds=2):
    """one axis scale at a time over a fine log grid with the sharp score (the other held): a thin straight piece meets its ink in a
    spike a few pixels wide that a coarse grid steps over (2026-11-29)"""
    th = np.array(th, float)
    for _ in range(rounds):
        for i, (lo, hi, n) in ((1, (0.1, 10, 161)), (0, (0.5, 2, 81))):
            c = (g[1] if i == 1 else math.exp(th[0])) * np.exp(np.linspace(math.log(lo), math.log(hi), n))
            best = max(c, key=lambda v: score(placed, D, np.concatenate([th[:i], [math.log(v)], th[i + 1:]])))
            th[i] = math.log(best)
    return th


def param_grid(vals, cap=125):
    """(2026-11-29) the starting points for the constants: every combination of each constant's values while that is at most cap
    (3 constants of 5 values), else cap combinations spread evenly over the full grid (a Latin-hypercube draw on the value indices,
    always with the middle point). Each constant still takes each of its values; only the joint combinations are thinned. Before
    this, 5 constants (4 lines of one form, each with its own K) made 3125 combinations times 242 scale pairs: 20 minutes per fit."""
    import itertools
    n = 1
    for v in vals:
        n *= len(v)
    if n <= cap:
        return [np.array(c, float) for c in itertools.product(*vals)]
    rng = np.random.default_rng(0); out = [np.array([v[len(v) // 2] for v in vals], float)]
    idx = [np.concatenate([rng.permutation(len(v)) for _ in range(-(-cap // len(v)))])[:cap] for v in vals]
    seen = {tuple(len(v) // 2 for v in vals)}
    for k in range(cap):
        key = tuple(int(ix[k]) for ix in idx)
        if key not in seen:
            seen.add(key); out.append(np.array([v[i] for v, i in zip(vals, key)], float))
    return out


def refine_params(placed, D, th, rounds=2, span=1.6, n=49):
    """(2026-11-29) each constant scanned alone over a wide log range (x e^-span ... x e^span) with a soft score, the best kept, a few
    rounds, then the usual search: when each curve is measured on its own ink (Fields), one constant decides one curve, and a start
    that missed that curve's ink sits where the sharp score is flat. Returns (theta, score)."""
    from scipy.optimize import minimize
    th = np.array(th, float)
    for _ in range(rounds):
        for i in range(2, len(th)):
            base = th[i] if th[i] != 0 else 1.0; best = (score(placed, D, th, sigma=4.0), th[i])
            for f in np.exp(np.linspace(-span, span, n)):
                t = th.copy(); t[i] = base * f; v = score(placed, D, t, sigma=4.0)
                if v > best[0]:
                    best = (v, t[i])
            th[i] = best[1]
    r = minimize(lambda t: -score(placed, D, t), th, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 0.5, 'maxiter': 600})
    return (r.x, -r.fun) if -r.fun >= score(placed, D, th) else (th, score(placed, D, th))


def fit_scaled(placed, D, sx, sy):
    """(2026-11-29) the constants only, with the axis scales the printed tick labels give (ocr_text.axis_scale); then one search over
    everything from there, so that a label read a pixel off does not hold the scale wrong. Same return as fit()"""
    from scipy.optimize import minimize
    npar = len(placed.params); base = np.array([math.log(sx), math.log(sy)])
    if not npar:
        th = base
    else:
        vals = [[placed.typical[p] * f for f in (0.5, 0.7, 1.0, 1.4, 2.0)] if p in getattr(placed, 'typical', {}) else [0.25, 0.5, 1, 2, 4, 8]
                for p in placed.params]
        grid = param_grid(vals, cap=256)
        ranked = sorted(grid, key=lambda pv: -score(placed, D, np.concatenate([base, pv]), sigma=6.0))[:4]
        best = None
        for pv in ranked:
            r = minimize(lambda u: -score(placed, D, np.concatenate([base, u])), pv, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 0.5, 'maxiter': 400})
            if best is None or r.fun < best.fun:
                best = r
        th = np.concatenate([base, best.x])
    r = minimize(lambda t: -score(placed, D, t), th, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 0.5, 'maxiter': 300})
    return (r.x, -r.fun) if -r.fun >= score(placed, D, th) else (th, score(placed, D, th))


def fit(placed, D, starts=6):
    """axis scales and unknown constants that put the most drawn length on ink: a coarse grid, then Nelder-Mead from the best"""
    from scipy.optimize import minimize
    H, W = D.shape; npar = len(placed.params)
    sxs = np.exp(np.linspace(math.log(W / 200), math.log(W * 1.5), 22)); ratios = np.exp(np.linspace(math.log(0.2), math.log(5), 11))
    g = placed.scale_guess() if hasattr(placed, 'scale_guess') else None
    # each constant starts from 0.5 ... 8, and (2026-11-29) from around the value the spec call gave as typical (gamma = 1.4: the
    # grid's 1 and 2 both drew nothing near the curve, and the search never came close)
    vals = [[placed.typical[p] * f for f in (0.5, 0.7, 1.0, 1.4, 2.0)] if p in getattr(placed, 'typical', {}) else [0.5, 1, 2, 4, 8]
            for p in placed.params]                                             # as many starts as before: the grid's cost grows as the power
    pgrid = param_grid(vals) if npar else [np.zeros(0)]
    cands = []
    for sx in sxs:
        for r in ratios:
            for pv in pgrid:
                th = np.concatenate([[math.log(sx), math.log(sx * r)], pv])
                cands.append((score(placed, D, th, coarse=3, off=0.0), th))   # the grid looks for where the ink is, without the off-ink cost:
                                                                                 # a near miss on a coarse grid is mostly off ink and would lose to drawing nothing
    cands.sort(key=lambda c: -c[0]); starts_at = [th for _, th in cands[:starts]]
    if g:
        # also from around the scales the curves themselves imply (2026-11-29): with very different units on the two axes (months
        # across, tons up) the equal-scale grid above never comes near, and a squashed copy lying on other ink can win there
        gc = []
        for sx in g[0] * np.exp(np.linspace(math.log(0.5), math.log(2), 9)):
            for sy in g[1] * np.exp(np.linspace(math.log(0.3), math.log(2), 11)):
                for pv in pgrid:
                    th = np.concatenate([[math.log(sx), math.log(sy)], pv]); gc.append((score(placed, D, th, sigma=6.0), th))
        # thin straight pieces score only when they lie exactly on their ink: a wide tolerance first gives the search a slope to
        # climb, then the usual sharp score finishes from there
        gc.sort(key=lambda c: -c[0])
        soft = [minimize(lambda t: -score(placed, D, t, sigma=6.0), th, method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 0.5, 'maxiter': 300})
                for _, th in gc[:3]]
        soft.sort(key=lambda r: r.fun)
        starts_at.append(_scan(placed, D, soft[0].x, g)); starts_at += [r.x for r in soft[1:]]
    if npar and getattr(placed, 'typical', None):
        # (2026-11-29) a start that always reaches the final search: the constants at their typical values, only the scales sought
        # (the coarse grid ranks without the off-ink cost, and a gamma of 1.4 lost its place there to flat curves on other ink)
        pv0 = np.array([placed.typical.get(p, 1.0) for p in placed.params], float)
        tc = sorted(((score(placed, D, np.concatenate([[math.log(sx), math.log(sx * r)], pv0]), sigma=6.0), sx, r) for sx in sxs for r in ratios), key=lambda c: -c[0])[:2]
        for _, sx, r in tc:
            sc = minimize(lambda u: -score(placed, D, np.concatenate([u, pv0]), sigma=6.0), np.array([math.log(sx), math.log(sx * r)]), method='Nelder-Mead',
                          options={'xatol': 1e-3, 'fatol': 0.5, 'maxiter': 200})
            starts_at.append(np.concatenate([sc.x, pv0]))
    best = None
    for th in starts_at:
        res = minimize(lambda t: -score(placed, D, t), th, method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 0.5, 'maxiter': 400})
        if best is None or -res.fun > best[0]:
            best = (-res.fun, res.x)
    return best[1], best[0]


def assess(placed, D, ink, theta, gap=6, min_run=15, near=2.0):
    """per curve: the drawn stretches that lie on ink (runs of points within `near` px, gaps up to `gap` px bridged: a dot, a label,
    an erased axis), the share of its rendered length inside the picture that lies on ink, and the long ink left unexplained"""
    H, W = D.shape; out = {}; drawn = np.zeros((H, W), np.uint8)
    for cid, lines in placed.render(theta).items():
        runs = []; on = tot = 0
        for l in lines:
            P = resample(l); inside = (P[:, 0] >= 0) & (P[:, 0] < W - 1) & (P[:, 1] >= 0) & (P[:, 1] < H - 1)
            P = P[inside]
            if len(P) < 2:
                continue
            d = field(D, cid)[P[:, 1].astype(int), P[:, 0].astype(int)]; good = d <= near; on += int(good.sum()); tot += len(P)
            k = 0
            while k < len(P):
                if not good[k]:
                    k += 1; continue
                j = k; last = k
                while j + 1 < len(P) and (good[j + 1] or (j + 1 - last) <= gap):
                    j += 1
                    if good[j]:
                        last = j
                if last - k + 1 >= min_run:
                    runs.append(P[k:last + 1])
                k = last + 1
        for r in runs:
            cv2.polylines(drawn, [r.round().astype(np.int32).reshape(-1, 1, 2)], False, 1, 5)
        out[cid] = {'runs': [r.tolist() for r in runs], 'on_ink': round(on / max(tot, 1), 3), 'drawn_px': int(sum(len(r) for r in runs))}
    # ink not near any drawn stretch, in long thin pieces: a curve the spec does not have
    rest = ink & ~(cv2.dilate(drawn, np.ones((7, 7), np.uint8)) > 0)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), 8)
    left = [int(i) for i in range(1, n) if max(stats[i, 2], stats[i, 3]) >= 0.15 * max(W, H) and stats[i, 4] < 0.25 * stats[i, 2] * stats[i, 3]]
    return out, len(left)


def whole_paths(placed, D, theta, ids=None, near=2.0):
    """each rendered line of a curve as ONE path from its first to its last point on ink, gaps included (an erased axis, a dot, a
    label lie across a curve; the curve goes on through them). This is what is shown and judged; the on-ink runs of assess()
    are only for measuring."""
    H, W = D.shape; out = {}
    for cid, lines in placed.render(theta).items():
        if ids is not None and cid not in ids:
            continue
        paths = []
        for l in lines:
            P = resample(l); inside = (P[:, 0] >= 0) & (P[:, 0] < W - 1) & (P[:, 1] >= 0) & (P[:, 1] < H - 1); P = P[inside]
            if len(P) < 2:
                continue
            good = np.flatnonzero(field(D, cid)[P[:, 1].astype(int), P[:, 0].astype(int)] <= near)
            if len(good) >= 15:
                paths.append(P[good[0]:good[-1] + 1].tolist())
        out[cid] = _chain(paths)
    # a main curve that lies on another one for nearly all its length is the same ink twice (a highlighted stretch the spec also
    # listed on its own, y = x^(3/2) on [1, 4] inside y^2 = x^3): shown once
    ids = sorted(out, key=lambda c: -sum(len(p) for p in out[c]))
    for i, a in enumerate(ids):
        A = np.array([q for p in out[a] for q in p]) if out[a] else None
        if A is None:
            continue
        for b in ids[:i]:
            B = np.array([q for p in out[b] for q in p]) if out[b] else None
            if B is None:
                continue
            d = np.min(np.hypot(A[:, None, 0] - B[None, ::3, 0], A[:, None, 1] - B[None, ::3, 1]), axis=1) if len(A) * len(B) < 4e7 else np.full(len(A), 99.0)
            if (d <= 2.5).mean() >= 0.9:
                out[a] = []; break
    return out


def _chain(paths, reach=4.0):
    """pieces of one curve whose ends meet (a contour cut at a cusp or at a crossing point) joined into one path"""
    P = [list(p) for p in paths if len(p) >= 2]; changed = True
    while changed and len(P) > 1:
        changed = False
        for i in range(len(P)):
            for j in range(len(P)):
                if i == j:
                    continue
                for a_end, b_end in ((-1, 0), (-1, -1), (0, 0), (0, -1)):
                    if math.hypot(P[i][a_end][0] - P[j][b_end][0], P[i][a_end][1] - P[j][b_end][1]) <= reach:
                        A = P[i] if a_end == -1 else P[i][::-1]; B = P[j] if b_end == 0 else P[j][::-1]
                        P[i] = A + B; del P[j]; changed = True; break
                if changed:
                    break
            if changed:
                break
    return P


def identifiable(placed, D, theta, rel=0.02):
    """whether the scales are pinned by the ink: a 10% change of sx, of sy, or of both together must lose more than `rel` of the score.
    y = 1/x^2 alone, for example, only fixes sy * sx^2; then the overlay is right but values read from it are not"""
    s0 = score(placed, D, theta); res = {}
    for name, dv in (('sx', [0.1, 0]), ('sy', [0, 0.1]), ('both', [0.1, 0.1]), ('sy~sx^2', [0.1, -0.2])):
        t = np.array(theta, float).copy(); t[0] += dv[0]; t[1] += dv[1]
        res[name] = round(1 - score(placed, D, t) / max(s0, 1e-9), 3)
    return min(res.values()) > rel, res
