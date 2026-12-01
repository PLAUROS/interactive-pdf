# Curves inside a chosen frame (설계/통합설계/LLM_CV_통합설계_2판.md, S3), first version for the first scope of the design:
# curves that are a function of x, told apart by ink colour, or lying in one ink without crossing each other.
# The axes are given (picked by the model from candidates.py), so nothing here decides what an axis is.
#   1. take out of the ink: the chosen axes, dashed and dotted lines, grid lines, the other two edges of a boxed plot, text
#   2. split the rest by ink (hue for coloured strokes, black / grey for the others)
#   3. in each ink, column by column: the vertical runs of ink; how many curves there are is the usual number of runs
#      per column (the CV's own count, made before any model answer)
#   4. one curve: the runs are linked across the columns by dynamic programming (small vertical jumps, gaps bridged);
#      several curves in one ink: the k-th run from the top belongs to the k-th curve, which is only right when they do not cross
# The result has the layout of the other CV results ({axes, box, curves, ...}) so the same overlays and checks apply.
# Usage: python -I frame_trace.py <figure png> <x axis tag> <y axis tag or none> <out prefix>
import io, json, os, sys
import numpy as np
import cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvkit as K
import gencv as GV
import candidates as C

MIN_SHARE = 0.15       # an ink class is a curve only if it spans this share of the x axis
PIECE_SHARE = 0.03     # pieces down to this share are kept until the merge (pulses of a train, small lobes)
GAP_SHARE = 0.06       # a curve may be missing over this share of the x axis and still be linked
S8 = np.ones((3, 3), np.uint8)
TEXT_OUT = True        # switch for before/after measurements
NAMES = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta']


def _band(mask, l, pad):
    p = int(round(l['pos'])); t = max(int(l['thick']), 1) // 2 + pad
    if l['dir'] == 'h':
        mask[max(p - t, 0):p + t + 1, max(l['a'] - 2, 0):l['b'] + 3] = True
    else:
        mask[max(l['a'] - 2, 0):l['b'] + 3, max(p - t, 0):p + t + 1] = True


def _bridge(body, ink, l, pad):
    """put back the ink of an erased line where a stroke crosses it: ink just before the band and just after it, at about the same place"""
    p = int(round(l['pos'])); t = max(int(l['thick']), 1) // 2 + pad
    m, src = (body, ink) if l['dir'] == 'h' else (body.T, ink.T)
    lo, hi = p - t, p + t
    if lo - 3 < 0 or hi + 3 >= m.shape[0]:
        return
    a_, b_ = max(l['a'] - 2, 0), min(l['b'] + 3, m.shape[1])
    before = m[lo - 3:lo, a_:b_].any(axis=0); after = m[hi + 1:hi + 4, a_:b_].any(axis=0)
    k = np.ones(5, bool)
    both = np.convolve(before, k, 'same').astype(bool) & np.convolve(after, k, 'same').astype(bool) & (before | after)
    cols = np.flatnonzero(both) + a_
    for x in cols:
        m[lo:hi + 1, x] |= src[lo:hi + 1, x]


def _classes(im, body):
    """ink classes of the pixels of body: {name: mask}"""
    mx, mn = im.max(axis=2), im.min(axis=2); lum = im.mean(axis=2)
    hue = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 0]                         # 0..360
    col = body & ((mx - mn) > 0.22)
    out = {}
    edges = [0, 18, 45, 70, 165, 205, 262, 292, 342, 360.1]; names = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta', 'red']
    for k in range(len(names)):
        m = col & (hue >= edges[k]) & (hue < edges[k + 1])
        if m.any():
            out[names[k]] = out.get(names[k], np.zeros_like(body)) | m
    # 2026-11-28: two shades of one hue (a dark-red and a red curve) are two inks. The core of the strokes (eroded mask) is split
    # in two by lightness when the two groups are far apart and both large; every pixel goes to the nearer group, and pixels next
    # to the other group's core are dropped, so the pale rim of a dark stroke does not become a second curve.
    split = {}
    for name, m in out.items():
        core = cv2.erode(K.u8(m), np.ones((2, 2), np.uint8)) > 0
        v = mx[core]
        if len(v) < 200:
            continue
        thr, _ = cv2.threshold((v * 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        lo, hi = v[v * 255 <= thr], v[v * 255 > thr]
        if len(lo) < 0.2 * len(v) or len(hi) < 0.2 * len(v) or float(np.median(hi) - np.median(lo)) < 0.18:
            continue
        cut = thr / 255.0; dark = m & (mx <= cut); light = m & (mx > cut)
        dk_core = cv2.erode(K.u8(dark), np.ones((2, 2), np.uint8)) > 0; lt_core = cv2.erode(K.u8(light), np.ones((2, 2), np.uint8)) > 0
        # one stroke whose shade varies along or across it (anti-aliasing, a scan) is not two inks: the light core then lies right
        # next to the dark core. Two curves of two shades touch only where they cross.
        if lt_core.sum() == 0 or (lt_core & (cv2.dilate(K.u8(dk_core), np.ones((7, 7), np.uint8)) > 0)).sum() > 0.25 * lt_core.sum():
            continue
        dark &= ~(cv2.dilate(K.u8(lt_core), np.ones((3, 3), np.uint8)) > 0) | dk_core
        light &= ~(cv2.dilate(K.u8(dk_core), np.ones((5, 5), np.uint8)) > 0)
        split[name] = (dark, light)
    for name, (dark, light) in split.items():
        del out[name]; out['dark ' + name] = dark; out['light ' + name] = light
    grey = body & ~col
    # anti-aliased edge pixels of a black stroke are grey: a pixel is 'grey ink' only when no black pixel is next to it
    black_core = grey & (lum < 0.35)
    near_black = cv2.dilate(K.u8(black_core), np.ones((5, 5), np.uint8)) > 0
    out['black'] = grey & near_black
    out['grey'] = grey & ~near_black
    return {k: v for k, v in out.items() if v.sum() >= 60}


def _runs(colmask):
    d = np.diff(np.concatenate([[0], colmask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def _link(cols, x0, maxgap):
    """cols[k]: runs [(y0, y1)] of column x0 + k. One path through the columns: the chain of runs with the smallest total vertical movement.
    Returns the pieces (lists of (x, run)); a piece ends where no run follows within maxgap columns."""
    best = {}; prev_x = None; pieces = []; back = {}
    for k, runs in enumerate(cols):
        if not runs:
            continue
        x = x0 + k; cur = {}
        for j, (a, b) in enumerate(runs):
            mid = 0.5 * (a + b); bestc, bestp = 0.0, None
            if prev_x is not None and x - prev_x <= maxgap:
                for (pj, (pa, pb, pc)) in best.items():
                    jump = 0.0 if (a <= pb + 1 and pa <= b + 1) else min(abs(a - pb), abs(pa - b))        # touching runs: no jump (a steep edge)
                    c = pc + jump + 0.05 * abs(mid - 0.5 * (pa + pb))
                    if bestp is None or c < bestc:
                        bestc, bestp = c, pj
            cur[j] = (a, b, bestc); back[(x, j)] = (prev_x, bestp) if bestp is not None else None
        if prev_x is not None and x - prev_x > maxgap:
            pieces.append((prev_x, min(best, key=lambda j: best[j][2])))
        best, prev_x = cur, x
    if prev_x is not None:
        pieces.append((prev_x, min(best, key=lambda j: best[j][2])))
    out = []
    for (x, j) in pieces:
        chain = []
        node = (x, j)
        while node is not None:
            chain.append(node); node = back.get(node)
        out.append(chain[::-1])
    return out


def _path(chain, cols, x0, width):
    """the chain of runs as a polyline; a tall run (a steep edge) gives two points so that the edge stays vertical"""
    pts = []; prev = None
    for k, (x, j) in enumerate(chain):
        a, b = cols[x - x0][j]
        if b - a <= 2.5 * width + 2:
            pts.append([float(x), 0.5 * (a + b)])
        else:
            first, last = (a + width / 2, b - width / 2)
            if prev is not None and abs(prev - last) < abs(prev - first):
                first, last = last, first
            elif prev is None and k + 1 < len(chain):                     # the first column: leave towards the next column (a pulse starts on the axis)
                na, nb = cols[chain[k + 1][0] - x0][chain[k + 1][1]]; nxt = 0.5 * (na + nb)
                if abs(nxt - first) < abs(nxt - last):
                    first, last = last, first
            pts.append([float(x), float(first)]); pts.append([float(x), float(last)])
        prev = pts[-1][1]
    return pts


def _end_on(c, end, ax_y, band):
    """the end of a piece lies on the x axis: a point within a few columns of that end comes as close to the axis as the band plus half
    the stroke (the axis band was erased, so a pulse edge stops a few rows short of it, and the last column may be a thin corner)"""
    pts = c['path']; x_end = pts[end][0]
    return min(abs(p[1] - ax_y) for p in pts if abs(p[0] - x_end) <= 4) <= band + c.get('width', 3) / 2.0 + 1


def _merge(curves, ax_y, band, xa, xb, yaxis_x, on_axis=False):
    """pieces of one ink that belong together: ends that meet (the corner of a square wave), and pieces whose facing ends both lie on
    the x axis (a pulse train: the signal is zero between the pulses and runs along the axis, where its ink cannot be told from the axis).
    A stretch added along an axis is an assumption, marked on_axis; the verification call sees it drawn like the rest."""
    span = max(xb - xa, 1); out = []
    for ink in sorted({c['colour'] for c in curves}):
        pieces = sorted((c for c in curves if c['colour'] == ink), key=lambda c: c['path'][0][0]); merged = [pieces[0]]; joins = 0
        if any(c.get('tracked') for c in pieces):                               # joined by direction in _join_smooth
            out += pieces; continue
        for nxt in pieces[1:]:
            cur = merged[-1]; e, s_ = cur['path'][-1], nxt['path'][0]
            both_on = _end_on(cur, -1, ax_y, band) and _end_on(nxt, 0, ax_y, band)
            at_y = yaxis_x is not None and abs(e[0] - yaxis_x) <= 10 and abs(s_[0] - yaxis_x) <= 10         # both ends at the vertical axis: an edge lying on it
            if np.hypot(e[0] - s_[0], e[1] - s_[1]) <= 12 or (both_on and abs(e[0] - s_[0]) <= 8) or at_y:      # ends that meet, also across an axis
                cur['path'] = cur['path'] + nxt['path']
            elif both_on and s_[0] - e[0] > 8:
                cur['path'] = cur['path'] + [[e[0], ax_y], [s_[0], ax_y]] + nxt['path']; cur['on_axis'] = True; joins += 1
            else:
                merged.append(nxt)
        for c in merged:
            s_, e = c['path'][0], c['path'][-1]
            if joins and _end_on(c, 0, ax_y, band) and s_[0] - xa > 0.03 * span:
                c['path'] = [[float(xa), ax_y], [s_[0], ax_y]] + c['path']; c['on_axis'] = True
            elif on_axis and yaxis_x is not None and c is merged[0] and abs(s_[0] - yaxis_x) <= 6 and abs(s_[1] - ax_y) > band and yaxis_x - xa > 0.03 * span:
                c['path'] = [[float(xa), ax_y], [float(yaxis_x), ax_y]] + c['path']; c['on_axis'] = True      # a step: the riser lies on the vertical axis
            if joins and _end_on(c, -1, ax_y, band) and xb - e[0] > 0.03 * span:
                c['path'] = c['path'] + [[e[0], ax_y], [float(xb), ax_y]]; c['on_axis'] = True
        out += merged
    return out


MAX_TRACKS = 3             # crossing curves of one ink are followed only when there are at most this many (a family of many is left out)


def _track(cols, x0, width, maxgap):
    """2026-11-28: several curves of one ink that cross, followed column by column as moving targets. Each track predicts where it
    goes next from the slope of its last points; the runs of a column are given to the tracks they lie closest to the predictions of.
    Where two curves overlap, one run holds both predictions: both tracks pass through it on their predicted lines, so each
    leaves the crossing on its own side. A run no track takes starts a new track. Returns [[(x, y)]], or None if it does not hold
    together (too many tracks at once)."""
    tracks = []                                                                 # {'pts': [(x, y)], 'last': x}
    w = max(width, 1.0); gate0 = max(6.0, 3.0 * w)
    for k, runs in enumerate(cols):
        x = x0 + k
        live = [t for t in tracks if x - t['last'] <= maxgap]
        if len(live) > 2 * MAX_TRACKS:
            return None
        preds = []
        for t in live:
            P = t['pts'][-8:]
            if len(P) >= 3 and P[-1][0] > P[0][0]:
                s = np.polyfit([p[0] for p in P], [p[1] for p in P], 1)[0]
            else:
                s = 0.0
            preds.append(P[-1][1] + s * (x - P[-1][0]))
        pairs = []
        for i, p in enumerate(preds):
            for j, (a, b) in enumerate(runs):
                d = 0.0 if a - w <= p <= b + w else min(abs(p - a), abs(p - b))
                if d <= gate0 + 0.5 * w * (x - live[i]['last'] - 1):
                    pairs.append((d, i, j))
        pairs.sort(); took_t = {}; took_r = {}
        for d, i, j in pairs:
            if i in took_t:
                continue
            a, b = runs[j]
            if took_r.get(j) and (b - a + 1) < 1.6 * w:                       # a thin run holds one curve only
                continue
            took_t[i] = j; took_r.setdefault(j, []).append(i)
        for j, ts in took_r.items():
            a, b = runs[j]
            for i in ts:
                if len(ts) == 1 and b - a <= 2.5 * w + 2:
                    y = 0.5 * (a + b)                                           # alone in a thin run: its centre
                else:
                    y = float(np.clip(preds[i], a + w / 2, b - w / 2))            # sharing a run, or a steep part: on the predicted line
                live[i]['pts'].append((x, y)); live[i]['last'] = x
        for j, (a, b) in enumerate(runs):
            if j not in took_r and b - a <= 2.5 * w + 2:                         # a tall run nobody takes is a vertical edge: no new track
                tracks.append({'pts': [(x, 0.5 * (a + b))], 'last': x})
    out = [t['pts'] for t in tracks if len(t['pts']) >= 3]
    # a track that runs on top of a longer one (both took the same stroke for a while, e.g. right after a crossing) is a duplicate
    out.sort(key=lambda t: -(t[-1][0] - t[0][0])); keep = []
    for t in out:
        dup = False
        for k in keep:
            ky = {int(x): y for x, y in k}; d = [abs(y - ky[int(x)]) for x, y in t if int(x) in ky]
            if len(d) >= 0.5 * len(t) and float(np.median(d)) <= 1.5 * w:
                dup = True; break
        if not dup:
            keep.append(t)
    return keep


def _join_smooth(curves, reach=14, max_turn=35.0, ax_y=None, band=0, axis_gap=0):
    """pieces of one ink that a crossing or an erased axis cut apart: an end joins the start of another piece that lies within reach
    and leaves in nearly the same direction (the smoothest one when several are near). Across an erased x axis the gap may be
    longer (axis_gap) when both ends lie on the axis and both run nearly flat there (a curve that touches the axis)."""
    def ang(path, end):
        P = path[-12:] if end else path[:12]
        dx, dy = P[-1][0] - P[0][0], P[-1][1] - P[0][1]
        return np.degrees(np.arctan2(dy, dx if dx else 1e-6))
    changed = True
    while changed:
        changed = False; best = None
        for i, A in enumerate(curves):
            for j, B in enumerate(curves):
                if i == j or A['colour'] != B['colour'] or not (A.get('tracked') or B.get('tracked')):
                    continue
                e, s_ = A['path'][-1], B['path'][0]
                if s_[0] < e[0] - 2:
                    continue
                a1, a2 = ang(A['path'], True), ang(B['path'], False)
                near = np.hypot(s_[0] - e[0], s_[1] - e[1]) <= reach
                flat = lambda a: min(abs(a), abs(180 - abs(a))) <= 25
                on_ax = ax_y is not None and abs(e[1] - ax_y) <= band and abs(s_[1] - ax_y) <= band and s_[0] - e[0] <= axis_gap and flat(a1) and flat(a2)
                if not (near or on_ax):
                    continue
                turn = abs((a1 - a2 + 180) % 360 - 180)
                # how far the start of B lies off A's end carried on in A's direction: two ends leaving a crossing point can both
                # be near in angle, but only the right one lies on the line the curve was going along
                off = abs((s_[1] - e[1]) - np.tan(np.radians(a1)) * (s_[0] - e[0])) if abs(a1) < 85 or abs(a1) > 95 else abs(s_[0] - e[0])
                cost = off + 0.3 * turn
                if turn <= max_turn and (best is None or cost < best[0]):
                    best = (cost, i, j)
        if best:
            _, i, j = best; A, B = curves[i], curves[j]
            if ax_y is not None and np.hypot(B['path'][0][0] - A['path'][-1][0], B['path'][0][1] - A['path'][-1][1]) > reach:
                A['path'] = A['path'] + [[A['path'][-1][0], ax_y], [B['path'][0][0], ax_y]]; A['on_axis'] = True
            A['path'] = A['path'] + B['path']; A['tracked'] = True; del curves[j]; changed = True
    return curves


FILL_K = 9                 # a shaded area is ink this thick in every direction (an opening with a disc of this size keeps it)


def _unfill(im, body):
    """2026-11-28: shaded areas (the region between two curves, a strip, a highlighted band) are ink to the tracer and turn the
    curves along their edges into one blob. An area that survives an opening with a FILL_K disc and is light (median lightness
    above 0.55: a grey or pale tint, never a solid dark mark) is taken out, except the pixels clearly darker than it (the curve
    drawn on its edge)."""
    lum = im.mean(axis=2)
    fill = cv2.morphologyEx(K.u8(body), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FILL_K, FILL_K))) > 0
    if not fill.any():
        return body, 0
    lab, n = ndimage.label(fill, S8); out = body.copy(); k = 0
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        if m.sum() < 4 * FILL_K * FILL_K:
            continue
        med = float(np.median(lum[sl][m]))
        if med <= 0.55:
            continue
        grow = cv2.dilate(K.u8(m), np.ones((5, 5), np.uint8)) > 0            # the anti-aliased rim of the area goes with it
        o = out[sl]; o &= ~(grow & (lum[sl] > med - 0.12)); k += 1
    return out, k


def _join_inks(curves, notes):
    """2026-11-28: one curve drawn in two inks (a stretch highlighted in another colour, y^2 = x^3 between (1,1) and (4,8)): an end
    of one ink that touches the start of another and carries on in the same direction is the same curve. Two curves of two inks
    meet like this only where one is recoloured; at a crossing neither has an end."""
    def ang(path, end):
        # the direction a little way in from the end: the last few columns of a stroke drawn over another are often flat
        k0 = min(8, len(path) // 4); Q = path[::-1] if end else path; P = Q[k0:k0 + 25]
        if len(P) < 2:
            P = Q[:2]
        a = np.degrees(np.arctan2(P[-1][1] - P[0][1], (P[-1][0] - P[0][0]) or 1e-6))
        return (a + 180) % 360 - 180 if not end else (np.degrees(np.arctan2(P[0][1] - P[-1][1], (P[0][0] - P[-1][0]) or 1e-6)))
    changed = True
    while changed:
        changed = False; best = None
        for i, A in enumerate(curves):
            for j, B in enumerate(curves):
                if i == j or A.get('end_ink', A['colour']) == B.get('start_ink', B['colour']):   # the inks that meet at this end
                    continue
                e, s_ = A['path'][-1], B['path'][0]
                reach = max(10.0, 2.5 * max(A['width'], B['width']))
                d = np.hypot(s_[0] - e[0], s_[1] - e[1])
                if s_[0] < e[0] - reach or d > reach:
                    continue
                turn = abs((ang(A['path'], True) - ang(B['path'], False) + 180) % 360 - 180)
                if turn <= 25 and (best is None or d + 0.3 * turn < best[0]):
                    best = (d + 0.3 * turn, i, j)
        if best:
            _, i, j = best; A, B = curves[i], curves[j]
            notes.append('a %s piece and a %s piece joined as one curve (one stretch drawn in another ink)' % (A['colour'], B['colour']))
            A['path'] = A['path'] + [q for q in B['path'] if q[0] > A['path'][-1][0]]; A['inks'] = sorted(set(A.get('inks', [A['colour']]) + B.get('inks', [B['colour']])))
            A['start_ink'] = A.get('start_ink', A['colour']); A['end_ink'] = B.get('end_ink', B['colour'])
            A['covers'] = None; del curves[j]; changed = True
    return curves


def _xspan(c):
    xs = [p[0] for p in c['path']]
    return max(xs) - min(xs)


def join_pieces(g, im, slack=None, on_ink=0.7):
    """(2026-11-29) one curve that the tracer found as several pieces: a marker or a label sitting on it (the equivalence point S on
    a titration curve), or a part so steep that each column holds one long run, cuts it, and the pieces were then counted as
    separate curves. Two pieces of the same colour are joined when one ends about where the next begins along x and the straight
    connection between the end and the start runs on ink for most of its length; nothing about the kind of figure is assumed."""
    cs = list(g.get('curves') or [])
    if len(cs) < 2:
        return g
    H, W = im.shape[:2]; slack = slack if slack is not None else max(6.0, 0.03 * W)
    ink = C.ink_soft(im)

    def ends(c):
        P = np.asarray(c['path'], float); return P[0], P[-1]

    def inked(p, q):
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        if n <= 2:
            return 1.0
        xs = np.clip(np.round(np.linspace(p[0], q[0], n)).astype(int), 0, W - 1); ys = np.clip(np.round(np.linspace(p[1], q[1], n)).astype(int), 0, H - 1)
        near = np.zeros(n, bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near |= ink[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)]
        return float(near.mean())
    rgb = np.asarray(im, float); rgb = rgb * (255.0 if rgb.max() <= 1.0 else 1.0)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, 2)

    def colour_of(c):
        P = np.asarray(c['path'], float); P = P[np.linspace(0, len(P) - 1, min(len(P), 200)).astype(int)]
        return np.median(rgb[np.clip(P[:, 1].round().astype(int), 0, H - 1), np.clip(P[:, 0].round().astype(int), 0, W - 1)], 0)

    def same_ink(col, p, q, need=0.7, tol=70.0):
        # the gap is crossed by the curve's own ink for most of the way (a dot or a label on it covers a little); between the two
        # branches of a curve going off to infinity there is paper, or a line of another colour
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        if n <= 3:
            return True
        xs = np.round(np.linspace(p[0], q[0], n)).astype(int); ys = np.round(np.linspace(p[1], q[1], n)).astype(int); hit = 0
        for x, y in zip(xs, ys):
            win = rgb[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].reshape(-1, 3)
            hit += bool(len(win)) and float(np.min(np.linalg.norm(win - col, axis=1))) < tol
        return hit / n >= need
    joined = True
    while joined:
        joined = False
        for a in cs:
            for b in cs:
                if a is b or a.get('colour') != b.get('colour'):
                    continue
                _, ae = ends(a); bs, _ = ends(b)
                if not (-slack <= bs[0] - ae[0] <= slack) or inked(ae, bs) < on_ink or not same_ink(colour_of(a), ae, bs):
                    continue
                m = dict(a); m['path'] = [list(map(float, q)) for q in np.asarray(a['path'])] + [list(map(float, q)) for q in np.asarray(b['path'])]
                m['pieces'] = (a.get('pieces') or 1) + (b.get('pieces') or 1)
                if a.get('covers') is not None and b.get('covers') is not None:
                    m['covers'] = round(float(a['covers']) + float(b['covers']), 3)
                if a.get('len') is not None and b.get('len') is not None:
                    m['len'] = round(float(a['len']) + float(b['len']) + float(np.hypot(*(bs - ae))), 1)
                cs = [c for c in cs if c is not a and c is not b] + [m]
                g.setdefault('notes', []).append('%s: two pieces joined across a gap that lies on ink (%s and %s)' % (a.get('colour'), a.get('id'), b.get('id')))
                joined = True; break
            if joined:
                break
    g['curves'] = cs
    return g


def trace(im, rec, x_id, y_id=None, on_axis=False):
    # on_axis: the model said that the curve runs along an axis for a stretch (a step). Only then is a first piece that starts on the
    # vertical axis continued down that axis and along the x axis. Without that word the rule made three right traces wrong (2026-11-28).
    H, W = im.shape[:2]; ink = C.ink_soft(im)
    by = {l['id']: l for l in rec['h_lines'] + rec['v_lines'] if 'id' in l}
    hx = by[x_id]; vy = by.get(y_id) if y_id else None
    erase = np.zeros((H, W), bool); lines_out = [hx] + ([vy] if vy else [])
    _band(erase, hx, 2)
    if vy:
        _band(erase, vy, 2)
    kinds = [g['kind'] for g in rec['groups']]; notes = []
    for l in rec['h_lines'] + rec['v_lines']:
        if l is hx or l is vy:
            continue
        g = kinds[l['group']] if 'group' in l else None
        if g in ('broken', 'grid'):
            _band(erase, l, 2); lines_out.append(l)
        elif vy and l['dir'] == 'h' and abs(l['a'] - hx['a']) <= 0.03 * W and abs(l['b'] - hx['b']) <= 0.03 * W and min(abs(l['pos'] - vy['a']), abs(l['pos'] - vy['b'])) <= 6:
            _band(erase, l, 2); lines_out.append(l); notes.append('frame edge %s removed' % l.get('id'))
        elif vy and l['dir'] == 'v' and abs(l['a'] - vy['a']) <= 0.03 * H and abs(l['b'] - vy['b']) <= 0.03 * H and min(abs(l['pos'] - hx['a']), abs(l['pos'] - hx['b'])) <= 6:
            _band(erase, l, 2); lines_out.append(l); notes.append('frame edge %s removed' % l.get('id'))
    erased = []
    xa, xb = hx['a'], hx['b']
    y0, y1 = (max(vy['a'] - int(0.05 * H), 0), min(vy['b'] + int(0.05 * H), H - 1)) if vy else (0, H - 1)
    body = ink & ~erase; region = np.zeros((H, W), bool); region[y0:y1 + 1, xa:xb + 1] = True; body &= region
    for l in lines_out:
        _bridge(body, ink & region, l, 2)
    body, nfill = _unfill(im, body)
    if nfill:
        notes.append('%d shaded area(s) taken out (the strokes darker than the shading kept)' % nfill)
    if TEXT_OUT:                                                                # (2026-11-29) printed words, whatever their size, as the OCR reads them
        import ocr_text as OT
        txt = OT.text_ink_of(im, body)
        if txt.any():
            body &= ~txt; notes.append('text read by OCR taken out (%d px)' % int(txt.sum()))
    # (2026-11-29) text is taken out by the OCR above; the rule that took every small ink piece for text or a marker (with its
    # exception for a pulse standing on the axis) and the fraction-bar rule were removed after switching them off changed no
    # drawing of the 50 saved tracing jobs by more than 2 % (분야확장시험/규칙정리/ablate_tracer.py)
    span = xb - xa + 1
    curves = []; counts = {}; maxgap = max(8, int(GAP_SHARE * span)); crossed = set()
    classes = _classes(im, body)
    for name, m in classes.items():
        # one connected piece of one ink at a time: curves of the same ink that do not touch are separate pieces
        lab, n = ndimage.label(cv2.morphologyEx(K.u8(m), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0, S8)
        for k, sl in enumerate(ndimage.find_objects(lab), 1):
            if sl[1].stop - sl[1].start < PIECE_SHARE * span:                     # 2026-11-28: narrower pieces (one pulse of a train, a side lobe) are kept
                continue                                                          # until the merge; the merged curve must still span MIN_SHARE
            comp = np.zeros_like(m); comp[sl] = (lab[sl] == k) & m[sl]
            c0, c1 = sl[1].start, sl[1].stop - 1
            cols = [_runs(comp[:, x]) for x in range(c0, c1 + 1)]
            used = [len(r) for r in cols if r]
            if not used:
                continue
            n_cv = int(np.percentile(used, 85)); counts[name] = counts.get(name, 0) + n_cv
            heights = [b_ - a_ + 1 for r in cols for (a_, b_) in r]
            width = float(np.percentile(heights, 30)) if heights else 3.0
            if n_cv >= 2:                                                       # curves of one ink that touch or cross
                tracks = _track(cols, c0, width, maxgap) if n_cv <= MAX_TRACKS else None
                tracks = [t for t in tracks or [] if t[-1][0] - t[0][0] >= PIECE_SHARE * span]
                long_ = sum(1 for t in tracks if t[-1][0] - t[0][0] >= MIN_SHARE * span)   # short tracks (arrowheads, leaders, cut ends) are not counted
                if not tracks or long_ > MAX_TRACKS:                             # short tracks alone are pieces to be joined (ends cut off by a dot)
                    notes.append('%s: %d curves of one ink touch or cross (not traced)' % (name, n_cv)); crossed.add(name); continue
                notes.append('%s: %d curves of one ink cross; followed through the crossings (%d tracks)' % (name, n_cv, len(tracks)))
                for t in tracks:
                    curves.append({'path': [[float(x), float(y)] for x, y in t], 'colour': name, 'width': round(width, 1), 'pieces': 1, 'tracked': True})
                continue
            chains = sorted(_link(cols, c0, maxgap), key=lambda c: -(c[-1][0] - c[0][0]))
            ch = chains[0]
            if ch[-1][0] - ch[0][0] >= PIECE_SHARE * span:
                curves.append({'path': _path(ch, cols, c0, width), 'colour': name, 'width': round(width, 1), 'pieces': len(chains)})
    # 2026-11-28: narrow pieces are kept only for an ink that has no crossing curves (otherwise they are the loose ends of the crossing
    # curves: tails along the axis, the flat end of a family)
    curves = [c for c in curves if not (_xspan(c) < MIN_SHARE * span and c['colour'] in crossed)]
    # a piece that runs alongside a stroke of another ink is part of that stroke: the pale rim of a blue line read as grey, or the
    # half of an orange line whose hue fell on the red side. Inside a band around the piece, the other ink then has more pixels than
    # the piece's own ink. Two curves of two inks are side by side only where they cross, so there the piece's own ink wins.
    rim = []
    for c in curves:
        band = np.zeros((H, W), np.uint8); pts = np.asarray(c['path']).round().astype(np.int32)
        cv2.polylines(band, [pts.reshape(-1, 1, 2)], False, 1, thickness=int(2 * c['width']) + 5); band = band > 0
        own = int((classes[c['colour']] & band).sum())
        other = max([int((mo & band).sum()) for o, mo in classes.items() if o != c['colour']] or [0])
        if other > own:
            rim.append(c); notes.append('%s: a piece along a stroke of another ink left out' % c['colour'])
    curves = [c for c in curves if not any(c is r for r in rim)]
    if any(c.get('tracked') for c in curves):
        curves = _join_smooth(curves, reach=max(14, 3.5 * max(c['width'] for c in curves)), ax_y=float(hx['pos']),
                              band=max(int(hx['thick']), 1) // 2 + 8, axis_gap=0.12 * span)
    if curves:
        curves = _merge(curves, float(hx['pos']), max(int(hx['thick']), 1) // 2 + 5, xa, xb, float(vy['pos']) if vy else None, on_axis)
    if len({c['colour'] for c in curves}) > 1:
        curves = _join_inks(curves, notes)
    curves = [c for c in curves if max(p_[0] for p_ in c['path']) - min(p_[0] for p_ in c['path']) >= MIN_SHARE * span]
    full_lines = [l for l in rec['h_lines'] if l is not hx and l['b'] - l['a'] >= 0.9 * span]
    kept = []
    for c in curves:
        ys_ = np.array([p_[1] for p_ in c['path']])
        xs_ = np.array([p_[0] for p_ in c['path']])
        on = next((l for l in full_lines if (np.abs(ys_ - l['pos']) <= 3).mean() >= 0.9), None)
        if on is not None:
            notes.append('a straight line across the whole width (%s) left out' % on.get('id', 'untagged')); continue
        kept.append(c)
    curves = kept
    curves.sort(key=lambda c: (c['path'][0][1]))
    for k, c in enumerate(curves, 1):
        c['id'] = 'C%d' % k; c['len'] = round(float(sum(np.hypot(*np.diff(np.asarray(c['path']), axis=0).T))), 1)
        xs = [p[0] for p in c['path']]; c['covers'] = round((max(xs) - min(xs)) / max(xb - xa, 1), 3)
    ys = [p[1] for c in curves for p in c['path']] or [hx['pos']]
    ax = {'yaxis_x': float(vy['pos']) if vy else float(xa), 'y_top': int(vy['a']) if vy else int(min(ys)), 'y_bottom': int(vy['b']) if vy else int(max(max(ys), hx['pos'])),
          'xaxis_y': float(hx['pos']), 'x_start': int(xa), 'x_end': int(xb), 'kind': 'chosen', 'x_tag': x_id, 'y_tag': y_id if vy else None}
    return {'axes': ax, 'box': [int(xa), int(min(ax['y_top'], min(ys))), int(xb), int(max(ax['y_bottom'], max(ys)))], 'curves': curves, 'extra': [], 'v_dashed': [], 'h_dashed': [],
            'ticks': [], 'points': [], 'count_by_ink': counts, 'notes': notes}


def main():
    src, x_id, y_id, pref = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    im, f = GV.normalise(K.load(src)); rec = C.find(im)
    g = trace(im, rec, x_id, None if y_id == 'none' else y_id)
    io.open(pref + '_trace.json', 'w', encoding='utf-8').write(json.dumps({'w': im.shape[1], 'h': im.shape[0], 'scale': round(f, 3), 'graphs': [g]}))
    print('%s | curves %s | count by ink %s | %s' % (os.path.basename(src), [(c['id'], c['colour'], c['covers']) for c in g['curves']], g['count_by_ink'], '; '.join(g['notes'])))


if __name__ == '__main__':
    main()
