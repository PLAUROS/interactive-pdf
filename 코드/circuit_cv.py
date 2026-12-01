# Circuit route, the measuring part (2026-11-28). The code finds WHERE things are; the model says WHAT they are (circuit_route.py).
# Published schematic readers share one design (research_notes/회로 인식과 상호작용): wires are the long straight strokes, a part is
# the ink between wire ends, a net is a group of wires joined at T or L joints or at a dotted crossing (a plain crossing is not a
# joint, as textbooks draw it). Multimodal models fail at rebuilding a whole netlist from a picture but answer local questions
# well once the parts are marked for them, so every part candidate gets a number and every net a name and a colour on a copy of
# the picture (Set-of-Mark), and the model only names the numbered parts and their terminal order.
import re
import numpy as np
import cv2
from scipy import ndimage

PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 190, 190), (240, 50, 230), (128, 128, 0),
           (0, 0, 128), (170, 110, 40), (128, 0, 0), (0, 128, 128), (255, 200, 0), (100, 100, 255)]


def ink_of(im):
    """dark strokes and coloured strokes (circuits on slides are often drawn in red or blue); light tints (highlight boxes) are not ink"""
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    lum = a.mean(axis=2); sat = a.max(axis=2) - a.min(axis=2)
    return (lum < 0.8) | ((sat > 0.22) & (lum < 0.9))                          # slides draw parts in light colours (a pink source, a light blue resistor)


def stroke(ink):
    """typical stroke width: the commonest run length of ink along rows"""
    runs = []
    for row in ink[::max(1, ink.shape[0] // 60)]:
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        runs += list(e - s)
    runs = [r for r in runs if 1 <= r <= 12]
    return int(np.bincount(runs).argmax()) if runs else 2


def segments(ink, horizontal, min_len):
    """long straight strokes along one direction: [(c, a, b, t)] with c the row (or column), a..b the extent, t the thickness"""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1) if horizontal else (1, min_len))
    m = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, k)
    lab, n = ndimage.label(m); out = []
    for sl in ndimage.find_objects(lab):
        ys, xs = sl
        if horizontal:
            out.append(((ys.start + ys.stop - 1) / 2.0, xs.start, xs.stop - 1, ys.stop - ys.start))
        else:
            out.append(((xs.start + xs.stop - 1) / 2.0, ys.start, ys.stop - 1, xs.stop - xs.start))
    return out, m > 0


def circles(ink, t):
    """round symbols (sources, meters): circles whose rim is mostly inked. Their inside is a part, never a wire: the sides of a circle,
    a '+' sign or the arrow of a current source in line with its wires would otherwise read as wire and join the two terminals
    (2026-11-28, f145: the 2 mA source)."""
    H, W = ink.shape; g = cv2.GaussianBlur((ink * 255).astype(np.uint8), (5, 5), 1.2)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; out = []
    for p2 in (24, 18, 14, 11):                                                 # strict first; each found circle is checked on the ink
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=6 * t, param1=120, param2=p2, minRadius=max(4 * t, 8), maxRadius=int(0.3 * min(W, H)))
        for x, y, r in (c[0] if c is not None else []):
            a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
            best = None
            for rr in np.arange(r - 2, r + 2.5, 1.0):                         # the rim within a pixel or two of the fitted radius
                xs = np.clip((x + rr * np.cos(a)).astype(int), 0, W - 1); ys = np.clip((y + rr * np.sin(a)).astype(int), 0, H - 1)
                v = near[ys, xs].mean(); best = (v, rr) if best is None or v > best[0] else best
            if best[0] >= 0.8 and not any(np.hypot(x - q[0], y - q[1]) < max(r, q[2]) for q in out):
                out.append((float(x), float(y), float(best[1])))
    return out


def read(im, cuts=(), frac=0.0, text=True):
    """the wire nets and the part candidates of a circuit picture.
    Returns {'segs': [{'id', 'net', 'p': (x0, y0, x1, y1)}], 'nets': {name: [seg ids]}, 'parts': [{'tag', 'box', 'terms': [{'xy', 'net'}]}],
    'dots': [(x, y)], 'circles': [(x, y, r)], 'stroke': t}
    cuts: boxes of parts drawn on top of a wire (the model says a part's two terminals look like one net): the wire is cut there"""
    ink = ink_of(im); H, W = ink.shape; t = stroke(ink)
    L = max(12, int(frac * max(W, H)), 6 * t)                               # frac 0 (2026-11-29): the shortest wire from the stroke width alone; 3.5 % of the crop dropped the wires of a small circuit in a large crop (분야확장시험/회로평가)
    rings = circles(ink, t); wiry = ink.copy()
    for x, y, r in rings:                                                       # a wire stops at the rim of a round symbol
        cv2.circle(wiry.view(np.uint8), (int(round(x)), int(round(y))), int(round(r + t + 1)), 0, -1)
    for x0, y0, x1, y1 in cuts:
        wiry[max(int(y0), 0):int(y1) + 1, max(int(x0), 0):int(x1) + 1] = False
    if text:                                                                    # (2026-11-30) printed text is not wire: a piece of ink that
        import ocr_text as OT                                                   # lies mostly inside a box the OCR reads as text (the stems of
        wiry &= ~OT.text_ink_of(im, ink)                                        # R, V, T, 1, a "+" sign) made 48 % of the traced nets; a
    hs, hm = segments(wiry, True, L); vs, vm = segments(wiry, False, L)         # letter touching a wire is part of the wire's piece and stays
    segs = [{'h': True, 'c': c, 'a': a, 'b': b, 't': w} for c, a, b, w in hs] + [{'h': False, 'c': c, 'a': a, 'b': b, 't': w} for c, a, b, w in vs]
    for i, s in enumerate(segs):
        s['id'] = i
        s['p'] = (s['a'], s['c'], s['b'], s['c']) if s['h'] else (s['c'], s['a'], s['c'], s['b'])
    # junction dots: filled blobs clearly thicker than a stroke
    thick = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 3, 2 * t + 3)))
    dl, dn = ndimage.label(thick); dots = []
    for k, sl in enumerate(ndimage.find_objects(dl), 1):
        h_, w_ = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if max(h_, w_) <= 6 * t + 8 and 0.6 < w_ / max(h_, 1) < 1.6:
            dots.append(((sl[1].start + sl[1].stop - 1) / 2.0, (sl[0].start + sl[0].stop - 1) / 2.0))
    # joints: an H and a V stroke that meet; at an end of either it is a joint, a crossing joins only at a dot
    parent = list(range(len(segs))); links = []                                 # links: the joints, kept for splitting a net later

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    inked = cv2.dilate(wiry.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def bridged(x, y, ex, ey):
        """the ink runs unbroken from a stroke's end (ex, ey) to the other stroke at (x, y): measured, not a margin (a fixed margin
        joined an end to a parallel wire 12 px away, 2026-11-28, a multiplexer's OR inputs)"""
        n = int(max(abs(x - ex), abs(y - ey))) + 1
        xs = np.clip(np.round(np.linspace(ex, x, n)).astype(int), 0, W - 1); ys = np.clip(np.round(np.linspace(ey, y, n)).astype(int), 0, H - 1)
        return inked[ys, xs].mean() >= 0.9
    def reaches(s, x, y):
        """stroke s reaches the point (x, y) on its own line: the point is within it, or the ink runs on from its nearer end to it"""
        p = x if s['h'] else y
        if s['a'] <= p <= s['b']:
            return True
        e = s['a'] if p < s['a'] else s['b']
        return bridged(x, y, e, s['c']) if s['h'] else bridged(x, y, s['c'], e)
    for h in [s for s in segs if s['h']]:
        for v in [s for s in segs if not s['h']]:
            x, y = v['c'], h['c']
            tol = 2 * t + 3
            if not (h['a'] - tol <= x <= h['b'] + tol and v['a'] - tol <= y <= v['b'] + tol):
                continue
            ends = [(e, y) for e in (h['a'], h['b']) if abs(x - e) <= tol] + [(x, e) for e in (v['a'], v['b']) if abs(y - e) <= tol]
            # a joint at an end of either stroke, and both strokes reach the meeting point: only the horizontal one did in a
            # multiplexer where two outputs pass 10 px apart on their way to an OR gate (2026-11-29), which joined them
            end = bool(ends) and reaches(h, x, y) and reaches(v, x, y)
            dot = any(abs(dx - x) <= tol + t + 2 and abs(dy - y) <= tol + t + 2 for dx, dy in dots)
            if end or dot:
                parent[find(h['id'])] = find(v['id']); links.append((h['id'], v['id']))
    # two collinear strokes that overlap or touch are one wire (a stroke broken by a label or a small gap of the drawing)
    for a in segs:
        for b in segs:
            if a['id'] < b['id'] and a['h'] == b['h'] and abs(a['c'] - b['c']) <= t + 1 and a['a'] <= b['b'] + 2 and b['a'] <= a['b'] + 2:
                parent[find(a['id'])] = find(b['id']); links.append((a['id'], b['id']))
    # long straight diagonal strokes that run from wire to wire are wires too: latches draw their cross-coupled feedback as an X
    # (2026-11-29, a NAND latch read without its feedback). Short diagonals (a transistor's leads, arrow heads) and diagonals that
    # do not end on a wire are not.
    wmask = cv2.dilate((hm | vm).astype(np.uint8), np.ones((2 * t + 1, 2 * t + 1), np.uint8)) > 0
    Ld = max(4 * L, int(0.08 * max(W, H)))
    lines = cv2.HoughLinesP((wiry & ~wmask).astype(np.uint8) * 255, 1, np.pi / 180, threshold=max(10, int(0.5 * Ld)), minLineLength=Ld, maxLineGap=2 * t + 2)
    near = 3 * t + 6; diag = []

    def touch(px, py):
        """the H/V strokes whose ink comes within reach of (px, py)"""
        out_ = []
        for s in segs:
            if s.get('h') is None:
                continue
            if s['h']:
                d = np.hypot(px - min(max(px, s['a']), s['b']), py - s['c'])
            else:
                d = np.hypot(px - s['c'], py - min(max(py, s['a']), s['b']))
            if d <= near:
                out_.append(s['id'])
        return out_
    for ln in (np.asarray(lines).reshape(-1, 4) if lines is not None else []):
        x1, y1, x2, y2 = [float(v) for v in ln]
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
        if not (15 <= ang <= 165 and not 75 <= ang <= 105):
            continue
        if any(np.hypot(x1 - q[0], y1 - q[1]) + np.hypot(x2 - q[2], y2 - q[3]) <= 2 * near or
               np.hypot(x1 - q[2], y1 - q[3]) + np.hypot(x2 - q[0], y2 - q[1]) <= 2 * near for q in diag):
            continue                                                              # the same stroke found twice
        n = int(np.hypot(x2 - x1, y2 - y1)) + 1
        xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(int), 0, W - 1); ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(int), 0, H - 1)
        if inked[ys, xs].mean() < 0.9:
            continue
        # extend to the wires it meets (the wire mask took a few pixels off each end)
        ux, uy = (x2 - x1) / n, (y2 - y1) / n; a_, b_ = touch(x1, y1), touch(x2, y2)
        for k in range(1, near + 1):
            if a_ and b_:
                break
            if not a_:
                x1, y1 = x1 - ux, y1 - uy; a_ = touch(x1, y1)
            if not b_:
                x2, y2 = x2 + ux, y2 + uy; b_ = touch(x2, y2)
        if not (a_ and b_):
            continue
        diag.append((x1, y1, x2, y2))
        s = {'h': None, 'c': None, 'a': None, 'b': None, 't': t, 'id': len(segs), 'p': (x1, y1, x2, y2)}
        segs.append(s); parent.append(s['id'])
        for j in a_ + b_:
            parent[find(j)] = find(s['id']); links.append((j, s['id']))
    roots = {}
    for s in segs:
        s['net'] = roots.setdefault(find(s['id']), 'n%d' % (len(roots) + 1))
    nets = {}
    for s in segs:
        nets.setdefault(s['net'], []).append(s['id'])
    # part candidates: ink that is not a wire, grouped (a capacitor's two plates, a source's circle and its signs), touching wire ends
    wm = (hm | vm).astype(np.uint8)
    for x1, y1, x2, y2 in diag:
        cv2.line(wm, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, t + 2)
    wire = cv2.dilate(wm, np.ones((3, 3), np.uint8)) > 0
    rest = ink & ~wire
    grp = cv2.dilate(rest.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * t + 5, 4 * t + 5))) > 0
    gl, gn = ndimage.label(grp)
    ends = []
    for s in segs:
        x0, y0, x1, y1 = s['p']; ends += [((x0, y0), s['net']), ((x1, y1), s['net'])]
    parts = []
    for k, sl in enumerate(ndimage.find_objects(gl), 1):
        body = (gl[sl] == k) & rest[sl]
        if body.sum() < 4 * t * t:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop - 1, sl[1].start, sl[1].stop - 1
        reach = 3 * t + 4; terms = []
        for (ex, ey), net in ends:
            if x0 - reach <= ex <= x1 + reach and y0 - reach <= ey <= y1 + reach:
                yy, xx = int(round(min(max(ey, y0), y1))), int(round(min(max(ex, x0), x1)))
                if any(abs(q['xy'][0] - ex) < 2 * t and abs(q['xy'][1] - ey) < 2 * t for q in terms):
                    continue
                if (gl[max(yy - reach, 0):yy + reach + 1, max(xx - reach, 0):xx + reach + 1] == k).any():
                    terms.append({'xy': (float(ex), float(ey)), 'net': net})
        parts.append({'box': (int(x0), int(y0), int(x1), int(y1)), 'terms': terms, 'ink': int(body.sum())})
    parts.sort(key=lambda p: (p['box'][1] // 40, p['box'][0]))
    for i, p in enumerate(parts, 1):
        p['tag'] = 'P%d' % i
    return {'segs': [{'id': s['id'], 'net': s['net'], 'p': tuple(float(v) for v in s['p']), 't': s['t']} for s in segs], 'nets': nets,
            'parts': parts, 'dots': dots, 'circles': rings, 'stroke': t, 'W': W, 'H': H, 'links': links}


def draw_ids(im, R, path):
    """(2026-11-30) the picture faded with every traced stroke redrawn in colour and numbered by its id: what the stroke-choice
    call looks at to say which strokes are not wire"""
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    o = cv2.cvtColor(((0.45 + 0.55 * a) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR); fs = max(0.42, min(R['W'], R['H']) / 1100.0)
    for s in R['segs']:
        x0, y0, x1, y1 = [int(round(v)) for v in s['p']]; c = PALETTE[s['id'] % len(PALETTE)][::-1]
        cv2.line(o, (x0, y0), (x1, y1), c, max(2, R['stroke'] + 1))
    for s in R['segs']:
        x0, y0, x1, y1 = [int(round(v)) for v in s['p']]; c = PALETTE[s['id'] % len(PALETTE)][::-1]; mx, my = (x0 + x1) // 2, (y0 + y1) // 2
        cv2.putText(o, str(s['id']), (mx + 3, my - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, str(s['id']), (mx + 3, my - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1, cv2.LINE_AA)
    cv2.imencode('.png', o)[1].tofile(path)
    return path


def without(R, drop):
    """(2026-11-30) the reading with the strokes the stroke-choice call says are not wire taken out: the rest joined again through
    the same joints, nets named n1, n2, ... afresh, and each part's terminals put on the net of the nearest stroke left"""
    drop = {int(i) for i in drop or ()}
    if not drop:
        return R
    keep = [s for s in R['segs'] if s['id'] not in drop]; new = {s['id']: k for k, s in enumerate(keep)}
    links = [(new[a], new[b]) for a, b in R.get('links') or [] if a in new and b in new]
    parent = list(range(len(keep)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in links:
        parent[find(a)] = find(b)
    roots = {}
    for k in range(len(keep)):
        roots.setdefault(find(k), []).append(k)
    order = sorted(roots.values(), key=lambda ids: min(min(keep[i]['p'][1], keep[i]['p'][3]) * 10000 + min(keep[i]['p'][0], keep[i]['p'][2]) for i in ids))
    name = {}
    for n, ids in enumerate(order, 1):
        for i in ids:
            name[i] = 'n%d' % n
    segs = [dict(s, id=k, net=name[k]) for k, s in enumerate(keep)]
    nets = {}
    for s in segs:
        nets.setdefault(s['net'], []).append(s['id'])
    t = R.get('stroke') or 2; parts = []
    for p in R['parts']:
        terms = []
        for q in p['terms']:
            best = min(segs, key=lambda s: _pd(q['xy'], s['p'])) if segs else None
            if best is not None and _pd(q['xy'], best['p']) <= 3 * t + 6:
                terms.append(dict(q, net=best['net']))
        parts.append(dict(p, terms=terms))
    return dict(R, segs=segs, nets=nets, links=links, parts=parts, dropped=[s['p'] for s in R['segs'] if s['id'] in drop])


def put_back(R, R0, ids):
    """(2026-12-01) strokes the stroke choice took out that are wire after all (the reading put a part's pin on them: a pin sits on
    wire), put back into the reading R that was made without them. R0 is the reading before the choice; ids are stroke ids of R0.
    The names the reading call saw stay: a stroke that was joined to exactly one net still in R joins that net again; otherwise it
    is a net of its own with a new name (the pins on it then say which node it is)."""
    key = lambda p: tuple(round(float(v), 1) for v in p)
    at = {key(s['p']): s['id'] for s in R['segs']}; old = {s['id']: s for s in R0['segs']}
    segs = [dict(s) for s in R['segs']]; nets = {n: list(v) for n, v in R['nets'].items()}; links = [tuple(l) for l in R.get('links') or []]
    num = max([int(re.sub(r'\D', '', n) or 0) for n in nets] + [0]); done = {}
    for i in ids:
        s0 = old.get(i)
        if s0 is None or key(s0['p']) in at:
            continue
        nb = [b if a == i else a for a, b in R0.get('links') or [] if i in (a, b)]
        kept = [at[key(old[o]['p'])] for o in nb if o in old and key(old[o]['p']) in at]
        names = {segs[k]['net'] for k in kept}
        if len(names) == 1:
            name = names.pop()
        else:
            num += 1; name = 'n%d' % num; kept = []
        k = len(segs); segs.append(dict(s0, id=k, net=name)); nets.setdefault(name, []).append(k); at[key(s0['p'])] = k; done[i] = k
        links += [(k, o) for o in kept]
    gone = {key(p) for p in R.get('dropped') or []} - {key(old[i]['p']) for i in done}
    return dict(R, segs=segs, nets=nets, links=links, dropped=[p for p in R.get('dropped') or [] if key(p) in gone], put_back=sorted(done))


def _pd(xy, p):
    x0, y0, x1, y1 = p; dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else min(1.0, max(0.0, ((xy[0] - x0) * dx + (xy[1] - y0) * dy) / L2))
    return float(np.hypot(xy[0] - (x0 + u * dx), xy[1] - (y0 + u * dy)))


def draw_tags(im, R, path, grid=False):
    """the picture with every net coloured and named and every part candidate boxed and numbered (for the model and for people).
    grid: a light pixel grid with its coordinates on the edges, so that the reading can say where a part's pins are"""
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    o = (0.55 + 0.45 * a) * 255; o = cv2.cvtColor(o.astype(np.uint8), cv2.COLOR_RGB2BGR)
    if grid:
        H_, W_ = o.shape[:2]; gs = max(0.4, min(W_, H_) / 1400.0)
        for v in range(50, max(W_, H_), 50):
            c = (200, 200, 235) if v % 100 else (170, 170, 225)
            if v < W_:
                cv2.line(o, (v, 0), (v, H_ - 1), c, 1)
            if v < H_:
                cv2.line(o, (0, v), (W_ - 1, v), c, 1)
            if v % 100 == 0:
                for xy in ((v + 2, int(14 * gs / 0.4)), (2, v - 3)):                 # the number at the top edge and at the left edge
                    if xy[0] < W_ and xy[1] < H_:
                        cv2.putText(o, str(v), xy, cv2.FONT_HERSHEY_SIMPLEX, gs, (90, 90, 200), 1, cv2.LINE_AA)
    names = sorted(R['nets'], key=lambda n: (int(re.sub(r'\D', '', n) or 0), n)); col = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
    th = max(2, R['stroke'] + 1); fs = max(0.45, min(R['W'], R['H']) / 900.0)
    for s in R['segs']:
        x0, y0, x1, y1 = [int(round(v)) for v in s['p']]; c = col[s['net']][::-1]
        cv2.line(o, (x0, y0), (x1, y1), c, th + 1)
    for n in names:                                                             # the name once, on the longest stroke of the net
        s = max((R['segs'][i] for i in R['nets'][n]), key=lambda s: abs(s['p'][2] - s['p'][0]) + abs(s['p'][3] - s['p'][1]))
        x, y = (s['p'][0] + s['p'][2]) / 2, (s['p'][1] + s['p'][3]) / 2
        cv2.putText(o, n, (int(x) + 3, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, n, (int(x) + 3, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, col[n][::-1], 2, cv2.LINE_AA)
    for p in R['parts']:
        x0, y0, x1, y1 = p['box']; cv2.rectangle(o, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 0, 0), 1)
        cv2.putText(o, p['tag'], (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, p['tag'], (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        for q in p['terms']:
            cv2.circle(o, (int(q['xy'][0]), int(q['xy'][1])), th + 2, col[q['net']][::-1], -1)
    for x, y in R['dots']:
        cv2.circle(o, (int(x), int(y)), th + 4, (0, 0, 0), 1)
    cv2.imencode('.png', o)[1].tofile(path)
    return path
