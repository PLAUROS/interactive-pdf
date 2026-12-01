# Route A, region interactions (2026-11-28): from a figure spec read by the model (figspec.py) and its placement on the picture
# (replot.py), the data a page needs to make the figure interactive in place: the curves (drawn again from their equations), each
# shaded region as lower/upper boundaries sampled along x, the bounds, the printed labels, and the picture-to-page mapping.
# The shaded side of a region is measured from the picture (which pair of boundary values encloses the tint), not guessed.
# No model call. Usage: python -I region_view.py <out html> <spec dir> <id> [<id> ...]   (spec dir as made by A_명세시험.py)
import base64, io, json, math, os, sys
import numpy as np
import cv2
import sympy as sp
import pymupdf
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cvkit as K, gencv as GV, candidates as C, replot as RP

ROOT = os.path.dirname(HERE); JOBS = os.path.join(ROOT, '시연서비스', 'data', 'jobs'); DOCS = os.path.join(ROOT, '시연서비스', 'data', 'docs')
N = 600                                                                         # samples along x for regions and curves


def js_of(expr, params, pvals):
    """an explicit curve as a JavaScript expression in x (the fitted constants put in), for the page to evaluate anywhere"""
    names = ['x', 'y'] + params
    e = sp.sympify(str(expr).replace('^', '**'), locals=dict(RP.LOCALS, **{n: sp.Symbol(n) for n in names}))
    e = e.subs({sp.Symbol(n): float(v) for n, v in zip(params, pvals)})
    return sp.jscode(e)


def roots_y(F, x, ys):
    """the y where F(x, y) changes sign along a column (an implicit curve's values at x)"""
    v = F(np.full_like(ys, x), ys)
    out = []
    for k in range(len(ys) - 1):
        a, b = v[k], v[k + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            out.append(float(ys[k] - a * (ys[k + 1] - ys[k]) / (b - a)))
    return out


def drawn_ids(A):
    """the curves drawn again: the main curves, and the curves that bound a region (2026-11-28: in a textbook region figure the
    model calls y = x and x = 1 "boundary", not "main", and they were left out; the verification call then missed x = 1);
    asymptotes and guides are not drawn"""
    cs = [c for c in A.get('curves') or [] if isinstance(c, dict) and c.get('expr')]
    bound = {str(b) for r in A.get('regions') or [] if isinstance(r, dict) for b in r.get('between') or []}
    return {c.get('id') for c in cs if c.get('role') in ('main', 'boundary') or c.get('id') in bound}   # a boundary is drawn even when it only ends a region (x = 1)


def on_shading(im, A, paths):
    """a boundary line (not a main curve) is drawn only where it borders the shaded region, as the figure draws it (2026-11-28: the
    textbook draws x = 1 from y = 0 to 1 beside D; drawn across the whole picture, the verification call called it a stray). Where
    the figure has no shading the line is kept whole."""
    lum = im.mean(axis=2); tint = ((lum < 0.95) & (lum > 0.5)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(tint, connectivity=4)   # shading is one large light area; the grey rim of a
    big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.005 * tint.size]   # printed digit is a few pixels (it drew x = 1 below the axis)
    if not big:
        return paths
    tint = np.isin(lab, big).astype(np.uint8)
    near = cv2.dilate(tint, np.ones((11, 11), np.uint8)) > 0; H, W = near.shape
    role = {c.get('id'): c.get('role') for c in A.get('curves') or [] if isinstance(c, dict)}
    out = {}
    for cid, ps in paths.items():
        if role.get(cid) != 'boundary':
            out[cid] = ps; continue
        keep = []
        for p in ps:
            q = np.asarray(p, float); ok = np.zeros(len(q), bool)
            inb = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            ok[inb] = near[q[inb, 1].astype(int), q[inb, 0].astype(int)]
            run = []
            for k in range(len(q)):
                if ok[k]:
                    run.append(p[k])
                elif run:
                    keep.append(run); run = []
            if run:
                keep.append(run)
        keep = [r for r in keep if len(r) >= 2 and np.hypot(*(np.asarray(r[-1], float) - np.asarray(r[0], float))) >= 10]
        if keep:
            out[cid] = keep
    return out


def build(spec_dir, j):
    R = json.load(io.open(os.path.join(spec_dir, j + '_spec.json'), encoding='utf-8')); A = R['answer']
    J = json.load(io.open(os.path.join(JOBS, j, 'job.json'), encoding='utf-8'))
    im, _ = GV.normalise(K.load(os.path.join(JOBS, j, 'fig.png'))); cand = C.find(im)
    page = pymupdf.open(os.path.join(DOCS, J['doc'], 'doc.pdf'))[J['page'] - 1]
    meta = json.load(io.open(os.path.join(DOCS, J['doc'], 'meta.json'), encoding='utf-8'))
    return make(A, im, cand, J['rect'], page, meta['name'], J['page'], j)


def make(A, im, cand, rect, page, src, page_no, fid, fitted=None):
    """the page data for one figure: A the model's figure spec, im the normalised picture and cand its candidate lines (as the spec
    call saw them), rect the picture's place on the PDF page (points), page the pymupdf page (the demo service calls this)"""
    H, W = im.shape[:2]
    L = {l['id']: l for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}; hx, vy = L[str(A['x_axis'])], L[str(A['y_axis'])]
    spec = {'curves': [{'id': c['id'], 'form': c['form'], 'expr': c['expr'], 'x_range': c.get('x_range')} for c in A['curves'] if c.get('expr')],
            'params': [p['name'] for p in A.get('params') or []]}
    ox, oy = float(vy['pos']), float(hx['pos'])
    if fitted:
        # (2026-11-29) the very fit the verification passed (formula_route.fit_and_check: tick labels, typical values, main curves
        # first, each curve on its own pieces' ink after a piece choice); fitting again here with the plain search could show a
        # different placement from the one that was checked
        ox, oy = float(fitted['ox']), float(fitted['oy']); P = RP.Placed(spec, W, H, ox, oy); D = fitted['D']; th = np.array(fitted['theta'], float)
    else:
        P = RP.Placed(spec, W, H, ox, oy); ink, D = RP.ink_field(im, hx, vy); th, s = RP.fit(P, D)
    sx, sy = math.exp(th[0]), math.exp(th[1]); pv = list(th[2:]); pinned, _ = RP.identifiable(P, D, th)
    # a printed constant that grows and shrinks with an axis scale (the a of x^2/a^2 + y^2/b^2 = 1 with sx) cannot be measured: it is
    # set to 1 and the scale takes its place, so lengths along that axis are in units of it and the page says so (area = 0.785 a b)
    s0 = RP.score(P, D, th); unit_x, unit_y = [], []
    used = {n for c in spec['curves'] for n in __import__('re').findall(r'[A-Za-z_]+', str(c['expr']))}
    for i, n in enumerate(spec['params']):
        if n not in used:
            continue
        for ax in (0, 1):
            t = np.array(th, float).copy(); t[ax] += math.log(1.1); t[2 + i] = th[2 + i] / 1.1
            if abs(RP.score(P, D, t) - s0) < 0.01 * max(s0, 1e-9):
                if ax == 0:
                    sx *= abs(pv[i]); unit_x.append(n)
                else:
                    sy *= abs(pv[i]); unit_y.append(n)
                pv[i] = 1.0 if pv[i] > 0 else -1.0
                break
    unknown = [n for n in spec['params'] if n not in used]                    # in no curve (t of area = 1 - 1/t): read from the shading
    th = [math.log(sx), math.log(sy)] + pv
    mains = drawn_ids(A)
    paths = on_shading(im, A, RP.whole_paths(P, D, th, ids=mains))           # a boundary line only beside the shading, as drawn
    names = ['x', 'y'] + spec['params']; fns = {c['id']: (c['form'], RP.compile_expr(c['expr'], names)) for c in spec['curves']}
    x0d, x1d = (0 - ox) / sx, (W - 1 - ox) / sx; xs = np.linspace(x0d, x1d, N)
    ys_grid = np.linspace((oy - (H - 1)) / sy, oy / sy, max(400, H))
    curves = []
    for c in A['curves']:
        if c['id'] not in mains:
            continue
        info = {'id': c['id'], 'label': c.get('printed_label') or ('%s = 0' % c['expr'] if c['form'] == 'implicit' else '%s = %s' % (c['form'], c['expr'])), 'form': c['form'],
                'paths': [[[round((q[0] - ox) / sx, 5), round((oy - q[1]) / sy, 5)] for q in p[::2]] for p in paths.get(c['id'], [])]}
        if c['form'] == 'y':
            info['js'] = js_of(c['expr'], spec['params'], pv)
        curves.append(info)
    # boundary values of each curve along x (several for an implicit curve), y = 0 for the x axis
    def values(cid):
        if cid == 'x_axis':
            return [[0.0] for _ in xs]
        form, f = fns[cid]
        with np.errstate(all='ignore'):
            if form == 'y':
                v = np.asarray(f(xs, 0 * xs, *pv), float) * np.ones_like(xs)
                return [[float(t)] if np.isfinite(t) else [] for t in v]
            if form == 'implicit':
                return [roots_y(lambda X, Y: np.asarray(f(X, Y, *pv), float) * np.ones_like(Y), x, ys_grid) for x in xs]
        return [[] for _ in xs]
    lum = im.mean(axis=2); tint = (lum < 0.95) & (lum > 0.5)
    def tinted(x, ya, yb):
        X = int(round(ox + sx * x)); Ya, Yb = sorted((oy - sy * ya, oy - sy * yb))
        Ya, Yb = int(max(Ya + 3, 0)), int(min(Yb - 3, H - 1))
        if not (0 <= X < W) or Yb - Ya < 3:
            return 0.0
        return float(tint[Ya:Yb + 1, max(X - 1, 0):X + 2].mean())
    regions = []
    def ev(e):
        if e in (None, ''):
            return None
        if any(n in __import__('re').findall(r'[A-Za-z_]+', str(e)) for n in unknown):
            return None
        return float(RP.compile_expr(e, spec['params'])(*pv))
    for r in A.get('regions') or []:
        a_, b_ = (list(r.get('between') or []) + [None, None])[:2]
        if a_ not in fns and a_ != 'x_axis' or b_ not in fns and b_ != 'x_axis':
            continue
        try:
            lo, hi = ev(r.get('x_from')), ev(r.get('x_to'))
        except Exception:
            lo = hi = None
        va, vb = values(a_), values(b_)
        # which of each boundary's values bound the shaded part: rank of the value (from the top) chosen where the tint is
        votes = {}
        for k, x in enumerate(xs):
            if (lo is not None and x < lo) or (hi is not None and x > hi) or not va[k] or not vb[k]:
                continue
            best = None
            for ia, ya in enumerate(sorted(va[k], reverse=True)):
                for ib, yb in enumerate(sorted(vb[k], reverse=True)):
                    t = tinted(x, ya, yb)
                    if best is None or t > best[0]:
                        best = (t, ia, ib)
            if best and best[0] > 0.3:
                votes[(best[1], best[2])] = votes.get((best[1], best[2]), 0) + 1
        ia, ib = max(votes, key=votes.get) if votes else (0, 0)
        low, up = [], []
        for k in range(len(xs)):
            A_ = sorted(va[k], reverse=True); B_ = sorted(vb[k], reverse=True)
            if len(A_) > ia and len(B_) > ib:
                y1, y2 = A_[ia], B_[ib]; low.append(round(min(y1, y2), 6)); up.append(round(max(y1, y2), 6))
            else:
                low.append(None); up.append(None)
        if lo is None or hi is None:                                            # a bound not printed as a number: where the shading ends
            sh = [x for k, x in enumerate(xs) if low[k] is not None and tinted(x, low[k], up[k]) > 0.3]
            if sh:
                lo = min(sh) if lo is None else lo; hi = max(sh) if hi is None else hi
            else:
                lo = x0d if lo is None else lo; hi = x1d if hi is None else hi
        regions.append({'id': r.get('id'), 'between': [a_, b_], 'label': r.get('printed_label') or '', 'a': lo, 'b': hi,
                        'fn': [a_ if a_ == 'x_axis' or fns[a_][0] == 'y' else None, b_ if b_ == 'x_axis' or fns[b_][0] == 'y' else None],
                        'a_text': str(r.get('x_from') or ''), 'b_text': str(r.get('x_to') or ''), 'low': low, 'up': up})
    points = []
    for p in A.get('points') or []:
        try:
            points.append({'label': p.get('printed_label') or '', 'x': ev(p.get('x')), 'y': ev(p.get('y'))})
        except Exception:
            pass
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=72, method=6)
    return {'id': fid, 'src': src, 'page_no': page_no, 'page_w': page.rect.width, 'page_h': page.rect.height, 'img': base64.b64encode(buf.getvalue()).decode(),
            'rect': rect, 'W': W, 'H': H, 'ox': ox, 'oy': oy, 'sx': sx, 'sy': sy, 'pinned': bool(pinned),
            'params': {n: round(float(v), 4) for n, v in zip(spec['params'], pv) if n not in unit_x + unit_y + unknown}, 'unit_x': unit_x, 'unit_y': unit_y,
            'unknown': unknown, 'kind': A.get('kind'), 'xs': [round(float(x), 6) for x in xs],
            'curves': curves, 'regions': regions, 'points': points}


def page_html(figs):
    tpl = io.open(os.path.join(HERE, 'region_template.html'), encoding='utf-8').read()
    import ui
    return ui.inline(tpl).replace('__DATA__', ui.data({'figs': figs}))


def main():
    out, d = sys.argv[1], sys.argv[2]; figs = [build(d, j) for j in sys.argv[3:]]
    io.open(out, 'w', encoding='utf-8').write(page_html(figs))
    print('written %s (%d KB): %s' % (out, os.path.getsize(out) // 1024, ', '.join('%s %d regions' % (f['id'][:6], len(f['regions'])) for f in figs)))


if __name__ == '__main__':
    main()
