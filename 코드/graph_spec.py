# Graph content spec, version 1 (설계/그래프_규격.md, 설계/graph_spec.schema.json).
# Turns what we already have for a figure (the CV result *_cv.json and a model reading *_meaning.json or a model_compare run)
# into one spec document, runs the field checks and works out which interaction menus (A to H) the figure can offer.
# Checks follow 설계/검토/비판적_검토.md (2026-11-28): a menu is on only when every check it depends on PASSES ("unchecked"
# blocks too), fields that FAIL are emptied, and what the model's own answer check threw away is kept in "dropped".
# Usage (from 19_상호작용PDF):  python -I 코드/graph_spec.py          -> 설계/예시/*.json, 설계/메뉴_판정.txt
#                               python -I 코드/graph_spec.py runs     -> menu stability over 모델비교/runs
import glob, hashlib, io, json, math, os, re, sys, time, unicodedata
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, '설계')
spec = importlib.util.spec_from_file_location('read_figure', os.path.join(HERE, 'read_figure.py'))
rf = importlib.util.module_from_spec(spec); spec.loader.exec_module(rf)

SPEC_VERSION = 1
MENUS = {'A': '값 읽기', 'B': '동작점 + 구간', 'C': '곡선군 비교', 'D': '매개변수 막대', 'E': '입력 → 출력', 'F': '시간 재생', 'G': '기울기', 'H': '다른 그림과 연결'}
# every check a menu depends on must be 'pass'
NEEDS = {'A': ['curves', 'axes.x.ticks'], 'B': ['curves', 'regions'], 'C': ['family'], 'D': ['curves', 'relations'],
         'E': ['curves', 'axes.symbols', 'signal'], 'F': ['curves', 'time_axis'], 'G': ['curves', 'slopes'], 'H': ['curves', 'links']}
NEEDS = {m: ['scope', 'frame'] + v for m, v in NEEDS.items()}
ACCEPT = {'axes.x.ticks': {'pass', 'approx'}}   # 'approx': two printed numbers read once; the screen must mark the values as approximate
MIN_PAGE_TEXT = 50          # characters of text layer; less means a scanned or image-only page (out of scope)
TICK_TOL = 0.015            # leave-one-out tick error, share of the value range; clean real axes measured 0.2-0.4 %
SLOPE_NEAR = 0.04          # a named slope's point must lie this close (share of plot width) to a main curve
MIN_POINTS = 20             # a traced curve shorter than this is a fragment
MAIN_EXTENT = 0.15          # a main curve spans at least this share of the plot width or height; shorter ones are taken as annotations
CUTOFF = re.compile(r'cut\s*-?\s*off|차단|\boff\b', re.I)
QUOTES = str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '−': '-'})
TIME_UNITS = {'s', 'ms', 'us', 'µs', 'μs', 'ns', 'sec', '초'}
def _local_dirs():
    """folders where a lecture PDF is looked up by its file name: one per line in pdf_dirs.local.txt beside this file. The file is
    the owner's own and not part of the repository; without it the list is empty (the service always passes full paths)."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pdf_dirs.local.txt')
    if not os.path.exists(f):
        return []
    with open(f, encoding='utf-8') as fh:
        return [l.strip() for l in fh if l.strip() and not l.startswith('#')]


PDF_DIRS = _local_dirs()


def sha(path, n=12):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:n] if os.path.isfile(path) else 'missing'


VERSIONS = {'spec': SPEC_VERSION, 'prompt': hashlib.sha256((rf.SCHEMA + rf.RULES).encode()).hexdigest()[:12],
            'checks': sha(os.path.abspath(__file__)), 'cv_code': {'cvkit': sha(os.path.join(HERE, 'cvkit.py')), 'gencv': sha(os.path.join(HERE, 'gencv.py'))}}


def doc_key(pdf):
    for p in [pdf] + [os.path.join(d, pdf) for d in PDF_DIRS]:
        if os.path.isfile(p):
            return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    return None


def norm(s):
    return re.sub(r'[\s{}\\_$]', '', str(s or '')).lower()


# ---------------------------------------------------------------- ticks
def _fit(p):
    n = len(p); mx = sum(x for x, _ in p) / n; mv = sum(v for _, v in p) / n
    sxx = sum((x - mx) ** 2 for x, _ in p); a = sum((x - mx) * (v - mv) for x, v in p) / sxx
    return a, mv - a * mx


def _loo(p):
    """largest error, as a share of the value range, in predicting each tick from a straight line through the others"""
    rng = max(v for _, v in p) - min(v for _, v in p)
    return max(abs((lambda ab: ab[0] * p[i][0] + ab[1])(_fit(p[:i] + p[i + 1:])) - p[i][1]) / rng for i in range(len(p)))


def axis_cal(ticks, second=None):
    """pixel -> value from the numbered ticks. Returns (cal or None, (status, why)).
    3 or more numbers: every tick must be predicted by a straight line through the others within TICK_TOL (leave-one-out);
    the first (origin) tick may be left out as an axis break only if 3 or more remain and they pass; numbers growing by a
    constant ratio (1, 10, 100) are a log axis, refused in version 1.
    2 numbers (also 3 where the origin has to go as an axis break): any 2 numbers fit a line, so the shape cannot show a
    misread. They are confirmed by a second, independent reading of the same ticks (`second`: tick id -> value):
    the same numbers -> 'pass'; different -> 'fail'; no second reading -> 'approx' (menu A on, values marked as approximate)."""
    pts = sorted((t['px'], t['value'], t.get('id')) for t in ticks if isinstance(t.get('value'), (int, float)) and not isinstance(t.get('value'), bool))
    xv = lambda q: [(x, v) for x, v, _ in q]
    if len(pts) < 2:
        return None, ('missing', 'printed numbers at %d tick(s), 2 needed' % len(pts))
    if any(b[1] <= a[1] for a, b in zip(pts[:-1], pts[1:])):
        return None, ('fail', 'numbers do not increase left to right')

    def two(q, from_px, note):
        a, b = _fit(xv(q))
        cal = {'a': round(a, 8), 'b': round(b, 6), 'from_px': from_px, 'to_px': q[-1][0], 'misfit': 0.0}
        if second is None:
            return dict(cal, approx=True), ('approx', note + 'only 2 printed numbers, read once: values are shown as approximate')
        other = [second.get(i) for _, _, i in q]
        same = all(isinstance(o, (int, float)) and not isinstance(o, bool) and abs(o - v) <= 1e-9 + 1e-6 * abs(v) for o, (_, v, _) in zip(other, q))
        if same:
            return dict(cal, approx=False), ('pass', note + 'only 2 printed numbers, a second independent reading gives the same numbers')
        return None, ('fail', note + 'only 2 printed numbers and the two readings differ (%s vs %s)' % ([v for _, v, _ in q], other))

    if len(pts) == 2:
        return two(pts, None, '')
    err = _loo(xv(pts))
    if err <= TICK_TOL:
        a, b = _fit(xv(pts))
        return {'a': round(a, 8), 'b': round(b, 6), 'from_px': None, 'to_px': pts[-1][0], 'misfit': round(err, 4), 'approx': False}, ('pass', '%d ticks, leave-one-out error %.2f%%' % (len(pts), 100 * err))
    if all(v > 0 for _, v, _ in pts) and _loo([(x, math.log10(v)) for x, v, _ in pts]) <= TICK_TOL:
        return None, ('fail', 'numbers grow by a constant ratio: log axis, not supported in version 1')
    if len(pts) >= 4 and _loo(xv(pts[1:])) <= TICK_TOL:
        a, b = _fit(xv(pts[1:])); e2 = _loo(xv(pts[1:]))
        return {'a': round(a, 8), 'b': round(b, 6), 'from_px': pts[1][0], 'to_px': pts[-1][0], 'misfit': round(e2, 4), 'approx': False}, \
            ('pass', 'origin left out as an axis break, %d ticks left, leave-one-out error %.2f%%' % (len(pts) - 1, 100 * e2))
    if len(pts) == 3 and pts[0][1] == 0:
        return two(pts[1:], pts[1][0], '3 numbers are not on one line (%.0f%% off), origin left out as an axis break; ' % (100 * err))
    return None, ('fail', 'ticks are not on one straight line (%.1f%% off)' % (100 * err))


# ---------------------------------------------------------------- curves
def single_valued(path):
    xs = [p[0] for p in path]; w = max(xs) - min(xs) or 1; back = 0; hi = xs[0]
    for x in xs:
        hi = max(hi, x); back = max(back, hi - x)
    return back <= 0.02 * w or (xs[0] > xs[-1] and single_valued(path[::-1]))


def chains(curves, w):
    """group curve fragments whose ends meet (within 3% of the plot width) and whose x ranges do not overlap: one drawn line"""
    groups = [[c] for c in curves]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                ax = (min(p[0] for c in a for p in c['path']), max(p[0] for c in a for p in c['path']))
                bx = (min(p[0] for c in b for p in c['path']), max(p[0] for c in b for p in c['path']))
                ends = lambda g: [p for c in g for p in (c['path'][0], c['path'][-1])]
                near = min(math.dist(p, q) for p in ends(a) for q in ends(b)) <= 0.03 * w
                if near and (ax[1] <= bx[0] + 0.01 * w or bx[1] <= ax[0] + 0.01 * w):
                    groups[i] = a + b; groups.pop(j); merged = True; break
            if merged:
                break
    return groups


def thin(path, n=150):
    k = max(1, len(path) // n)
    return [[round(p[0], 1), round(p[1], 1)] for p in path[::k]]


def unit_curve(path):
    """read_figure.py's x, y: x 0..1 from the left to the right end of the curve, y 0..1 from its lowest to its highest point"""
    xs = [p[0] for p in path]; ys = [p[1] for p in path]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [((p[0] - x0) / ((x1 - x0) or 1), (y1 - p[1]) / ((y1 - y0) or 1), p[0]) for p in path]


def ev(expr, x, y):
    try:
        return float(eval(expr, {'__builtins__': {}}, {'x': x, 'y': y, 'abs': abs, 'min': min, 'max': max}))
    except Exception:
        return float('nan')


# ---------------------------------------------------------------- the spec
def convert(fig, cv, M, made_by, dropped=(), pdf=None, page=None, box=None, page_text=None, second_ticks=None):
    g = cv['graph']; G = (M or {}).get('graph') or {}; C = (M or {}).get('circuit') or {}
    ax = g['axes']; chk = {}
    if page_text is None:
        chk['scope'] = ('unchecked', 'page text not given')
    elif len(re.sub(r'\s', '', page_text)) < MIN_PAGE_TEXT:
        chk['scope'] = ('fail', 'page has almost no text layer: scanned or image-only page, out of scope')
    else:
        chk['scope'] = ('pass', 'text layer present (handwritten notes with a recognised-text layer are not detected yet)')
    pw = max(ax['x_end'] - ax['yaxis_x'], 1); ph = max(ax['xaxis_y'] - ax['y_top'], 1)
    chk['frame'] = ('pass', '') if 0 <= ax['yaxis_x'] < ax['x_end'] <= cv['w'] and 0 <= ax['y_top'] < ax['xaxis_y'] <= cv['h'] else ('fail', 'axes not inside the figure')
    # curves: fragments, then main / annotation (a geometric stand-in until the model gives a role).
    # Short pieces and lines that span little of the plot are annotations; so is a line that mostly runs outside the
    # quadrant between the axes while another long line stays inside it (an arrow from a label, as in p006_fig2).
    inside = lambda c: sum(ax['yaxis_x'] - 0.02 * pw <= p[0] <= ax['x_end'] + 0.02 * pw and ax['y_top'] - 0.02 * ph <= p[1] <= ax['xaxis_y'] + 0.02 * ph
                           for p in c['path']) / len(c['path'])
    long_ = [c for c in g['curves'] if len(c['path']) >= MIN_POINTS]
    any_inside = any(inside(c) >= 0.8 for c in long_)
    role = {}
    for c in g['curves']:
        xs = [p[0] for p in c['path']]; ys = [p[1] for p in c['path']]
        if len(c['path']) < MIN_POINTS:
            role[c['id']] = 'annotation'
        elif any_inside and inside(c) < 0.5:
            role[c['id']] = 'annotation'
        else:
            role[c['id']] = 'main' if (max(xs) - min(xs)) >= MAIN_EXTENT * pw or (max(ys) - min(ys)) >= MAIN_EXTENT * ph else 'annotation'
    mc0 = G.get('curves') or {}
    for c in g['curves']:                                                    # version 2 readings: the model's role can only take a curve OUT of the main set
        mr = (mc0.get(c['id']) or {}).get('role')
        if role[c['id']] == 'main' and mr in ('annotation', 'tangent', 'asymptote'):
            role[c['id']] = mr
    mains = [c for c in g['curves'] if role[c['id']] == 'main']
    left = any(p[0] < ax['yaxis_x'] - 0.02 * pw for c in mains for p in c['path']); below = any(p[1] > ax['xaxis_y'] + 0.02 * ph for c in mains for p in c['path'])
    style = 'cross' if left or below else 'L'
    lines = chains(mains, pw)                                                  # one entry per drawn line
    chk['curves'] = ('pass', '%d main curve(s)%s' % (len(lines), ', %d short piece(s) set aside' % (len(g['curves']) - len(mains)) if len(mains) < len(g['curves']) else '')) \
        if mains else ('fail', 'no traced curve spanning %d%% of the plot' % (100 * MAIN_EXTENT))
    mc = G.get('curves') or {}
    curves = [{'id': c['id'], 'path': thin(c['path']), 'style': 'solid' if c.get('shape') == 'smooth' else 'unknown', 'colour': c.get('colour', ''),
               'role': role[c['id']], 'name': (mc.get(c['id']) or {}).get('name') or '', 'ko': (mc.get(c['id']) or {}).get('ko') or '',
               'param': (mc.get(c['id']) or {}).get('param') if isinstance((mc.get(c['id']) or {}).get('param'), (str, int, float)) else None} for c in g['curves']]

    # axes
    xt = [{'id': t['id'], 'px': t['x'], 'value': (G.get('ticks') or {}).get(t['id']), 'kind': t.get('kind', '')} for t in g['ticks']]
    xcal, chk['axes.x.ticks'] = axis_cal(xt, second_ticks)
    if chk['axes.x.ticks'][0] == 'fail':
        for t in xt:
            t['value'] = None
    chk['axes.y.ticks'] = ('missing', 'CV does not look for ticks on the vertical axis yet')
    sx, sy = (G.get('x') or {}), (G.get('y') or {})
    chk['axes.symbols'] = ('pass', '') if sx.get('symbol') and sy.get('symbol') else ('fail', 'an axis symbol is empty')
    axis = lambda s, ticks, cal: {'symbol': s.get('symbol') or '', 'ko': s.get('ko') or '', 'unit': s.get('unit') or '', 'factor': s.get('factor') or '',
                                  'scale': 'linear' if cal else 'unknown', 'ticks': ticks, 'cal': cal}
    if sx.get('scale') == 'log' and chk['axes.x.ticks'][0] in ('pass', 'approx'):
        chk['axes.x.ticks'] = ('fail', 'the reading says the axis is logarithmic, the numbers fit a straight line: one of them is wrong')
        xcal = None

    # regions: known bounds, left to right, and the main curve actually runs through each
    named = lambda key, field: [dict({k: v for k, v in o.items() if k in ('id', 'x', 'y', 'x0', 'x1', 'y0', 'y1')},
                                     name=((G.get(field) or {}).get(o['id']) or {}).get('name') or '', ko=((G.get(field) or {}).get(o['id']) or {}).get('ko') or '') for o in g[key]]
    vx = {v['id']: v['x'] for v in g['v_dashed']}
    regions = [{k: r.get(k) or '' for k in ('left', 'right', 'name', 'name_ko', 'ko')} for r in G.get('regions') or []]
    bound = lambda b, side: ax['yaxis_x'] if b == 'axis' else ax['x_end'] if b == 'end' else vx.get(b)
    span = [(bound(r['left'], 0), bound(r['right'], 1)) for r in regions]
    cx = [p[0] for c in mains for p in c['path']]
    if not regions:
        chk['regions'] = ('missing', 'no named regions')
    elif any(a is None or b is None or a >= b for a, b in span) or any(s1[1] > s2[0] + 1 for s1, s2 in zip(span, span[1:])):
        chk['regions'] = ('fail', 'a region bound is unknown or the regions are out of order')
    elif not cx or any(not any(a <= x <= b for x in cx) for a, b in span):
        chk['regions'] = ('fail', 'the main curve does not run through every region')
    else:
        chk['regions'] = ('pass', '%d region(s)' % len(regions))

    # family: two or more drawn lines (fragments joined), every line named
    fam = G.get('family_ko') or None
    if len(lines) >= 2:
        unnamed = [l for l in lines if not any(((mc.get(c['id']) or {}).get('name') or '').strip() or isinstance((mc.get(c['id']) or {}).get('param'), (str, int, float)) for c in l)]
        chk['family'] = ('pass', '%d named curves' % len(lines)) if fam and not unnamed else ('fail', '%d of %d curves have no printed name or parameter%s' % (len(unnamed), len(lines), '' if fam else ', no family description'))
    else:
        chk['family'] = ('missing', 'one drawn curve%s' % (' (%d traced pieces joined)' % len(lines[0]) if lines and len(lines[0]) > 1 else ''))

    # signal: a signal figure with exactly one main line that is single valued
    sig = G.get('signal') or None
    if sig and sig.get('applies'):
        chk['signal'] = ('pass', '') if len(lines) == 1 and single_valued([p for c in lines[0] for p in c['path']]) else ('fail', 'needs exactly one single-valued main curve')
    else:
        chk['signal'] = ('missing', 'not a signal figure')

    # time axis: symbol t / time, or a time unit (also "t (ms)")
    unit = re.sub(r'[()\[\]\s]', '', sx.get('unit') or '').lower()
    inline = re.search(r'\(([^)]*)\)', sx.get('symbol') or '')
    # the symbol is compared as printed: a lower-case t is time, a capital T is a temperature or a period (2026-11-28: T in kelvin passed as time)
    sym = re.sub(r'\(.*\)', '', sx.get('symbol') or '').strip()
    is_time = sym == 't' or sym.lower() == 'time' or unit in TIME_UNITS or (inline and inline.group(1).strip().lower() in TIME_UNITS) or '시간' in (sx.get('ko') or '')
    chk['time_axis'] = ('pass', '') if is_time else ('missing', 'horizontal axis is not time')
    # slide text from PDFs uses math letters (U+1D463 for v) and curly quotes; compare after NFKC, without spaces and underscores
    flat = lambda t: re.sub(r'[\s_]', '', unicodedata.normalize('NFKC', str(t or '')).translate(QUOTES)).lower()
    in_page = lambda q: bool(flat(q)) and page_text is not None and flat(q) in flat(page_text)
    relations = []
    for r in G.get('relations') or []:
        if isinstance(r, dict) and r.get('text'):
            relations.append({'text': r['text'], 'curve': r.get('curve') or '', 'evidence': r.get('evidence') or '', 'expr': '', 'vars': {}, 'fit_error': None})
    chk['relations'] = ('unchecked', '%d printed formula(s) kept as text for the side panel; the curve fit check is not built, so D stays off in version 1' % len(relations)) \
        if relations else ('missing', 'no printed formula given' if 'relations' in G else 'the reading has no formula field (prompt version 1)')
    if 'slopes' not in G:
        chk['slopes'] = ('missing', 'the reading has no named-slope field (prompt version 1)'); slopes = []
    else:
        pts_by = {q['id']: q for q in g['points']}
        # the marked point is often the tip of a leader arrow that stops short of the curve (f127, f165: 15-18 px):
        # 4% of the plot width (changed from 3% on 2026-11-28 after looking at the evaluation run)
        on = lambda q: any(math.dist((q['x'], q['y']), pp) <= SLOPE_NEAR * pw for c in mains for pp in c['path'])
        slopes = [{'at': x['at'], 'symbol': x['symbol'], 'ko': x.get('ko') or ''} for x in G.get('slopes') or [] if x.get('at') in pts_by and on(pts_by[x['at']])]
        off = len(G.get('slopes') or []) - len(slopes)
        chk['slopes'] = ('pass', '%d named slope(s) at points on a main curve' % len(slopes)) if slopes and not off else \
            ('fail', '%d named slope(s) not at a point on a main curve' % off) if off else ('missing', 'no named slope printed')
    ev_in = dict((G.get('evidence') or {}))
    for r in relations:
        if r['evidence']:
            ev_in['relation: ' + r['text']] = r['evidence']
    evidence = {k: {'text': v, 'found': in_page(v)} for k, v in ev_in.items() if isinstance(v, str) and v.strip()}
    bad_ev = [k for k, v in evidence.items() if not v['found']]
    chk['evidence'] = ('fail', 'quoted sentence(s) not found in the page text: %s' % ', '.join(bad_ev)) if bad_ev else \
        ('pass', '%d quoted sentence(s) found in the page text' % len(evidence)) if evidence else ('missing', 'no source sentences given')
    evidence = {k: v for k, v in evidence.items() if v['found']}                # a quote that is not in the page is dropped
    for r in relations:
        if r['evidence'] and not in_page(r['evidence']):
            r['evidence'] = ''

    # links to the circuit: names allowed AND the levels agree with the regions (no current in a cut-off region,
    # levels within 0..1 along the curve, some current somewhere else)
    links = []
    if cv.get('circuit') and C.get('flows'):
        fl = [{'name': f.get('name'), 'from': f.get('from'), 'to': f.get('to'), 'level': f.get('level')} for f in C['flows']]
        links = [{'to': fig + ':circuit', 'what': 'operating point (x, y) on the curve sets the current levels', 'formulas': fl}]
        if not all(rf.formula_ok(f['level'], {'x', 'y'}) for f in fl):
            chk['links'] = ('fail', 'a level formula uses names other than x, y')
        elif len(lines) != 1:
            chk['links'] = ('unchecked', 'needs exactly one main curve to place the operating point')
        else:
            pts = unit_curve([p for c in lines[0] for p in c['path']])
            cut = [(a, b) for r, (a, b) in zip(regions, span) if CUTOFF.search(r['name'] + ' ' + r['name_ko']) and a is not None and b is not None] if chk['regions'][0] == 'pass' else []
            vals = [[ev(f['level'], x, y) for x, y, _ in pts] for f in fl]
            if any(math.isnan(v) for vs in vals for v in vs):
                chk['links'] = ('fail', 'a level formula cannot be evaluated')
            elif any(v < -0.05 or v > 1.05 for vs in vals for v in vs):
                chk['links'] = ('fail', 'a level leaves 0..1 along the curve')
            elif not cut:
                chk['links'] = ('unchecked', 'names are fine, but there is no cut-off region to test the levels against')
            else:
                inside = [i for i, (_, _, px) in enumerate(pts) if any(a + 0.01 * pw <= px <= b - 0.01 * pw for a, b in cut)]
                outside = [i for i, (_, _, px) in enumerate(pts) if not any(a <= px <= b for a, b in cut)]
                bad = [f['name'] for f, vs in zip(fl, vals) if any(vs[i] > 0.05 for i in inside)]
                if bad:
                    chk['links'] = ('fail', 'current flows in the cut-off region: %s' % ', '.join(map(str, bad)))
                elif not any(vs[i] > 0.2 for vs in vals for i in outside):
                    chk['links'] = ('fail', 'no current flows anywhere outside the cut-off region')
                else:
                    chk['links'] = ('pass', '%d current(s), zero in the cut-off region' % len(fl))
    else:
        chk['links'] = ('missing', 'no other element on the figure')

    # empty what failed
    if chk['regions'][0] == 'fail':
        regions = []
    if chk['family'][0] == 'fail':
        fam = None
    if chk['signal'][0] == 'fail':
        sig = None
    if chk['links'][0] == 'fail':
        links = []
    checks = {k: {'status': s, 'why': w} for k, (s, w) in chk.items()}
    menus = [m for m, need in NEEDS.items() if all(checks[k]['status'] in ACCEPT.get(k, {'pass'}) for k in need)]
    return {'spec_version': SPEC_VERSION, 'key': {'doc': doc_key(pdf) if pdf else None, 'page': int(page or 0), 'box': box},
            'kind': 'graph', 'panel_of': None, 'made_by': dict(made_by, versions=VERSIONS, at=time.strftime('%Y-%m-%d %H:%M')),
            'title_ko': (M or {}).get('title_ko') or '', 'summary_ko': (M or {}).get('summary_ko') or '',
            'frame': {'w': cv['w'], 'h': cv['h'], 'origin': [ax['yaxis_x'], ax['xaxis_y']], 'x_end': ax['x_end'], 'y_top': ax['y_top'], 'style': style},
            'axes': {'x': axis(sx, xt, xcal), 'y': axis(sy, [], None)}, 'curves': curves, 'family_ko': fam,
            'points': named('points', 'points'), 'v_lines': named('v_dashed', 'v_lines'), 'h_lines': named('h_dashed', 'h_lines'),
            'regions': regions, 'relations': relations, 'slopes': slopes if chk['slopes'][0] == 'pass' else [],
            'signal': dict({'applies': True, 'ko': sig.get('ko') or ''}, **{k: sig[k] for k in ('input', 'output') if isinstance(sig.get(k), str)}) if sig and sig.get('applies') else None,
            'links': links, 'evidence': evidence, 'dropped': list(dropped), 'checks': checks, 'menus': menus}


# ---------------------------------------------------------------- inputs
def page_text(d, fig):
    f = os.path.join(ROOT, d, '자료', fig.split('_')[0] + '_text.txt')
    return io.open(f, encoding='utf-8').read() if os.path.exists(f) else None


def figure_info(d, fig):
    tag = fig.split('_')[0]
    F = json.load(io.open(os.path.join(ROOT, d, '자료', tag + '_figures.json'), encoding='utf-8'))
    sl = next((s for s in json.load(io.open(os.path.join(ROOT, d, 'slides.json'), encoding='utf-8')) if s['tag'] == tag), {})
    rect = next((f['rect'] for f in F['figures'] if f['file'] == fig + '.png'), None)
    box = [round(rect[0] / F['page_w'], 4), round(rect[1] / F['page_h'], 4), round(rect[2] / F['page_w'], 4), round(rect[3] / F['page_h'], 4)] if rect else None
    return sl.get('pdf') or F['pdf'], F['page'], box


def graph_figures():
    for d in ('공유시연', '공유시연2'):
        for cvf in sorted(glob.glob(os.path.join(ROOT, d, '자료', '*_cv.json'))):
            cv = json.load(io.open(cvf, encoding='utf-8'))
            if cv.get('graph'):
                yield d, os.path.basename(cvf)[:-8], cv


def run_answer(fig, model, k):
    f = os.path.join(ROOT, '모델비교', 'runs', model, '%s_r%d.json' % (fig, k))
    return json.load(io.open(f, encoding='utf-8')) if os.path.exists(f) else {}


def ticks_of(M):
    return ((M or {}).get('graph') or {}).get('ticks') or None


def tick_reading(d, fig):
    """the tick-only second reading made by read_ticks.py, if there is one"""
    f = os.path.join(ROOT, d, '자료', fig + '_ticks2.json')
    if os.path.exists(f):
        r = json.load(io.open(f, encoding='utf-8'))
        return r['ticks'], 'read_ticks.py, ' + r['model']
    return None, None


def sources():
    """the demo reading and Opus run 1 of every graph figure. Second reading of the ticks: read_ticks.py if it was run for
    the figure, otherwise another saved run (Opus run 1 for the demo reading, Opus run 2 for Opus run 1)"""
    for d, fig, cv in graph_figures():
        pdf, page, box = figure_info(d, fig)
        mf = os.path.join(ROOT, d, '자료', fig + '_meaning.json')
        o1, o2 = run_answer(fig, 'opus', 1), run_answer(fig, 'opus', 2)
        t2, t2src = tick_reading(d, fig)
        if os.path.exists(mf):
            M = json.load(io.open(mf, encoding='utf-8'))
            sec, src = (t2, t2src) if t2 else (ticks_of(o1.get('answer')), 'Opus run 1') if ticks_of(o1.get('answer')) else (None, 'none')
            yield fig, cv, M, {'model': 'claude-haiku-5-5', 'source': 'demo reading: chosen by a person among several Haiku runs (prompt version not recorded)',
                               'second_reading': src}, M.get('_notes') or [], pdf, page, box, page_text(d, fig), sec
        if o1.get('answer'):
            yield fig, cv, o1['answer'], {'model': o1['model'], 'source': 'model comparison, Opus run 1 (current prompt)',
                                          'second_reading': 'Opus run 2' if ticks_of(o2.get('answer')) else 'none'}, o1.get('notes') or [], pdf, page, box, page_text(d, fig), ticks_of(o2.get('answer'))


def main():
    import jsonschema
    schema = json.load(io.open(os.path.join(OUT, 'graph_spec.schema.json'), encoding='utf-8'))
    os.makedirs(os.path.join(OUT, '예시'), exist_ok=True)
    for f in glob.glob(os.path.join(OUT, '예시', '*.json')):
        os.remove(f)
    L = ['그래프 규격 1판으로 바꿔 본 결과와 켜지는 메뉴 (%s, 코드/graph_spec.py, 검사 고친 판)' % time.strftime('%Y-%m-%d %H:%M'), '',
         '메뉴: ' + ', '.join('%s %s' % kv for kv in MENUS.items()), '메뉴는 필요한 검사가 모두 pass일 때만 켜진다 (unchecked, missing, fail은 모두 막음). 예외: 눈금 숫자가 2개뿐이고 한 번만 읽었으면 approx로 A를 켜되 값을 대략으로 표시한다.', '']
    for fig, cv, M, made_by, dropped, pdf, page, box, text, second in sources():
        S = convert(fig, cv, M, made_by, dropped, pdf, page, box, text, second)
        jsonschema.validate(S, schema)
        tag = 'demo' if made_by['source'].startswith('demo') else 'opus'
        io.open(os.path.join(OUT, '예시', '%s__%s.json' % (fig, tag)), 'w', encoding='utf-8').write(json.dumps(S, ensure_ascii=False, indent=1))
        L.append('%s (%s): 메뉴 %s' % (fig, tag, ' '.join('%s(%s)' % (m, MENUS[m]) for m in S['menus']) or '없음'))
        for k, c in S['checks'].items():
            if k in ('relations', 'slopes', 'evidence', 'axes.y.ticks'):
                continue                                                   # the same for every figure, listed once below
            L.append('    %-13s %-9s %s' % (k, c['status'], c['why']))
        for n in S['dropped']:
            L.append('    dropped by the reading check: %s' % n)
        L.append('')
    L += ['모든 그림 공통: relations, slopes, evidence는 모델 답 형식에 칸이 없어 missing(D, G 꺼짐), axes.y.ticks는 CV가 세로축 눈금을 찾지 않아 missing.']
    io.open(os.path.join(OUT, '메뉴_판정.txt'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def runs():
    """menus for every saved model-comparison run of a graph figure: how often the same figure gets the same menus"""
    cvs = {fig: (cv, page_text(d, fig)) for d, fig, cv in graph_figures()}
    res = {}
    for f in sorted(glob.glob(os.path.join(ROOT, '모델비교', 'runs', '*', '*.json'))):
        r = json.load(io.open(f, encoding='utf-8'))
        if r['figure'] in cvs:
            cv, text = cvs[r['figure']]
            other = run_answer(r['figure'], os.path.basename(os.path.dirname(f)), r['run'] % 3 + 1)            # the next run of the same model
            S = convert(r['figure'], cv, r.get('answer'), {'model': r['model'], 'source': 'run'}, r.get('notes') or [], page_text=text,
                        second_ticks=ticks_of(other.get('answer')))
            res.setdefault((r['figure'], r['model'].split('-')[1]), []).append(''.join(S['menus']) or '-')
    same = sum(len(set(v)) == 1 for v in res.values())
    for k, v in sorted(res.items()):
        print('%-8s %-7s %s' % (k[0], k[1], ' '.join(v)))
    print('figure x model groups with the same menus in every run: %d of %d; runs: %d' % (same, len(res), sum(len(v) for v in res.values())))


if __name__ == '__main__':
    runs() if len(sys.argv) > 1 and sys.argv[1] == 'runs' else main()
