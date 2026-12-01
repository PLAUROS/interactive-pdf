# Samples of a stem plot on a chosen baseline (설계/통합설계/LLM_CV_통합설계_2판.md, 5A). The baseline is the horizontal axis
# the model picked from candidates.py. No judgement of what the figure is: this runs when the model said "stem plot".
#   bars    - thin vertical ink standing on the baseline, upward or downward
#   dots    - a round bulge of ink on the baseline itself: a sample whose value is zero
#   marks   - whether a bar ends in a filled dot (wider than the bar at its free end)
#   lattice - the samples sit at a regular pitch; each gets an index along it, and those off the lattice are flagged
# A tall bar without an end mark, where the other bars have one, is the vertical axis at n = 0 and is left out.
# Usage: python -I stem_trace.py <figure png> <baseline tag> <out prefix>
import io, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvkit as K
import gencv as GV
import candidates as C

BAR_MIN = 7            # a bar rises at least this far from the baseline (pixels of the normalised picture)
BAR_WIDE = 14          # wider than this is not a bar
DOT_MIN, DOT_MAX = 4, 18              # width of a dot sitting on the baseline


def _groups(flag):
    d = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def _rise(ink, x, start, step, limit):
    """how far the ink runs from row start in direction step (one-pixel breaks allowed, but not right at the line:
    a tick label printed close under the axis is not joined to it, a bar is)"""
    if not (0 <= start < limit and 0 <= start + step < limit and ink[start, x] and ink[start + step, x]):
        return 0
    y = start; miss = 0; last = start - step
    while 0 <= y < limit:
        if ink[y, x]:
            last = y; miss = 0
        else:
            miss += 1
            if miss > 1:
                break
        y += step
    return abs(last - (start - step))


def trace(im, rec, x_id):
    H, W = im.shape[:2]; ink = C.ink_soft(im)
    by = {l['id']: l for l in rec['h_lines'] + rec['v_lines'] if 'id' in l}
    hx = by[x_id]; base = int(round(hx['pos'])); t = max(int(hx['thick']), 1) // 2 + 1
    xa, xb = hx['a'], hx['b']; top, bot = base - t - 1, base + t + 1
    up = np.array([_rise(ink, x, top, -1, H) if 0 <= top < H else 0 for x in range(xa, xb + 1)])
    dn = np.array([_rise(ink, x, bot, 1, H) if 0 <= bot < H else 0 for x in range(xa, xb + 1)])
    samples = []
    for sign, prof in ((-1, up), (1, dn)):
        for a, b in _groups(prof >= BAR_MIN):
            if b - a + 1 > BAR_WIDE:
                continue                                                        # a filled shape or a curve leaving the axis, not a bar
            h = int(prof[a:b + 1].max()); xc = xa + float(np.average(np.arange(a, b + 1), weights=prof[a:b + 1]))
            tip = base + sign * (t + 1 + h)
            # the free end: a filled dot is wider than the bar. Width of the ink across the bar near the tip against its width mid-way
            def width_at(y):
                y = int(min(max(y, 0), H - 1)); row = ink[y, max(int(xc) - 14, 0):int(xc) + 15]
                g = _groups(row); mid = min(int(xc), 14)
                return next((q1 - q0 + 1 for q0, q1 in g if q0 <= mid <= q1), 0)
            prof_w = [width_at(base + sign * (t + 1 + k)) for k in range(h + 1)]                # width of the ink along the bar, from the baseline to the tip
            thin = max(float(np.median([w_ for w_ in prof_w if w_ > 0] or [1])), 1.0)
            fat = [k for k, w_ in enumerate(prof_w) if w_ >= max(5, 1.8 * thin)]
            mark = bool(fat); y = float(tip); on_line = False
            if fat:                                                                 # the sample value is the centre of the dot, not the far edge of the ink
                top_run = [k for k in fat if max(fat) - k <= 12]
                y = float(base + sign * (t + 1 + 0.5 * (min(top_run) + max(top_run)))); on_line = h - max(fat) > 3
            samples.append({'x': round(xc, 1), 'y': y, 'kind': 'bar', 'height': int(round((base - y))), 'width': b - a + 1, 'mark': mark, 'on_line': on_line, 'full': h,
                            'fat_frac': round(len(fat) / float(h + 1), 2), 'thin_w': thin})
    # dots on the baseline: a bulge of ink on both sides of the line, where no bar stands
    barcols = np.zeros(xb - xa + 1, bool)
    for s in samples:
        k = int(round(s['x'])) - xa; barcols[max(k - 8, 0):k + 9] = True
    win = ink[max(base - 8, 0):base + 9, xa:xb + 1].sum(axis=0) - (2 * t + 1)        # ink beyond the baseline's own thickness, either side
    bulge = (win >= 3) & ~barcols                                              # a label under a zero dot no longer counts as a bar, so the dot is free to be found
    for a, b in _groups(bulge):
        if 3 <= b - a + 1 <= DOT_MAX:
            samples.append({'x': round(xa + 0.5 * (a + b), 1), 'y': float(base), 'kind': 'dot', 'height': 0, 'width': b - a + 1, 'mark': True})
    samples.sort(key=lambda s: s['x'])
    notes = []
    # 2026-11-28, after the stem verification: two kinds of false bars
    bars_ = [s for s in samples if s['kind'] == 'bar']
    if len(bars_) >= 3:                                                       # a printed digit touching the axis: its strokes are thicker than every bar
        usual_w = float(np.median([s['thin_w'] for s in bars_]))
        for s in [s for s in bars_ if s['thin_w'] >= 1.5 * usual_w and s['thin_w'] >= 5]:
            samples.remove(s); notes.append('a thick short piece at x=%.0f left out (a printed digit)' % s['x'])
    dot_w = [s['width'] for s in samples if s['kind'] == 'dot']
    if dot_w:                                                                 # a "bar" shorter than a dot is ink next to a zero dot (a digit under it, a line through it)
        dw = float(np.median(dot_w))
        for s in [s for s in samples if s['kind'] == 'bar' and abs(s['height']) < 1.2 * dw]:
            s.update(kind='dot', y=float(base), height=0, mark=True); notes.append('a bar shorter than a dot at x=%.0f taken as a zero sample' % s['x'])
    # a digit printed against the axis looks like a short bar, but it is wider than the bars and has no end mark
    marked = [s['width'] for s in samples if s['kind'] == 'bar' and s['mark']]
    if marked:
        usual = float(np.median(marked))
        for s in [s for s in samples if s['kind'] == 'bar' and not s['mark'] and s['width'] > 1.6 * usual]:
            samples.remove(s); notes.append('a wide markless piece at x=%.0f left out (a label)' % s['x'])
    # the vertical axis at n = 0: a bar with no end mark, taller than the others, where most bars carry a mark
    bars = [s for s in samples if s['kind'] == 'bar']
    if len(bars) >= 2 and sum(s['mark'] for s in bars) >= 0.6 * (len(bars) - 1):
        for s in [s for s in bars if not s['mark']]:
            others = [o['full'] for o in bars if o is not s]
            if s['full'] >= 1.2 * max(others):
                samples.remove(s); notes.append('a tall bar without an end mark at x=%.0f left out as the vertical axis' % s['x'])
    # lattice
    pitch = None
    if len(samples) >= 3:
        xs = np.array([s['x'] for s in samples]); d = np.diff(xs)
        pitch = float(np.median(d[d <= 1.5 * np.percentile(d, 25)])) if len(d) else None       # the usual small step; larger steps are skipped places
    if pitch and pitch >= 4:
        x0 = samples[0]['x']; xs = np.array([s['x'] for s in samples])
        for _ in range(3):
            ks = np.round((xs - x0) / pitch)
            if len(set(ks)) >= 2:
                pitch, x0 = [float(v) for v in np.polyfit(ks, xs, 1)]
        for s in samples:
            k = (s['x'] - x0) / pitch; s['k'] = int(round(k)); s['off'] = round(abs(k - round(k)), 2)
        bad = [s for s in samples if s['off'] > 0.25]
        if bad:
            notes.append('%d sample(s) off the lattice' % len(bad))
    ys = [s['y'] for s in samples] or [base]
    ax = {'yaxis_x': float(xa), 'y_top': int(min(ys)), 'y_bottom': int(max(max(ys), base)), 'xaxis_y': float(hx['pos']), 'x_start': int(xa), 'x_end': int(xb), 'kind': 'baseline', 'x_tag': x_id}
    return {'axes': ax, 'box': [int(xa), int(min(ys)), int(xb), int(max(max(ys), base))], 'kind': 'stem', 'samples': samples, 'pitch': round(pitch, 2) if pitch else None,
            'bars_up': sum(1 for s in samples if s['height'] > 0), 'bars_down': sum(1 for s in samples if s['height'] < 0), 'dots': sum(1 for s in samples if s['kind'] == 'dot'),
            'marked': sum(1 for s in samples if s['kind'] == 'bar' and s['mark']), 'notes': notes, 'curves': [], 'extra': [], 'v_dashed': [], 'h_dashed': [], 'ticks': [], 'points': []}


def rings(ink, t):
    """(2026-11-29) small closed rings in the ink: the hollow circles that end the bars of many stem plots (6.003 draws every sample
    so). Measured as holes: the inside of a ring is paper the ink closes in. A line through a ring (the baseline through a zero
    sample, the vertical axis through n = 0) splits its hole; touching pieces are joined again. A hole is a ring when the joined
    piece is round (a printed 0 or o is taller than it is wide) and the ink around it is closed. Returns [(cx, cy, r)]."""
    from scipy import ndimage
    holes = ndimage.binary_fill_holes(ink) & ~ink
    lab, n = ndimage.label(holes)
    boxes = [(sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1) for sl in ndimage.find_objects(lab)]
    area = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) if n else []
    gap = t + 3; groups = [[i] for i in range(n)]                               # pieces are joined first: a bold ring's hole, cut by a line, is a few pixels each side
    changed = True
    while changed:                                                              # join pieces of one hole split by a line
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                bi = _bb(boxes, groups[i]); bj = _bb(boxes, groups[j])
                ox = min(bi[2], bj[2]) - max(bi[0], bj[0]); oy = min(bi[3], bj[3]) - max(bi[1], bj[1])
                side = oy >= 0.6 * min(bi[3] - bi[1], bj[3] - bj[1]) and -gap <= ox <= 0       # left and right halves
                stack = ox >= 0.6 * min(bi[2] - bi[0], bj[2] - bj[0]) and -gap <= oy <= 0     # upper and lower halves
                if side or stack:
                    groups[i] += groups[j]; del groups[j]; changed = True; break
            if changed:
                break
    out = []
    for g in groups:
        x0, y0, x1, y1 = _bb(boxes, g); w, h = x1 - x0 + 1, y1 - y0 + 1
        if not (3 <= w <= 60 and 3 <= h <= 60 and 0.72 <= w / float(h) <= 1.38):
            continue
        filled = sum(area[i] for i in g)
        if filled < 0.45 * w * h:                                               # a round hole fills about pi/4 of its box (less a line through it)
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1); r = 0.25 * (w + h)
        # the ink closes round it: on a circle a little outside the hole, nearly every point is ink
        k = np.linspace(0, 2 * np.pi, 48, endpoint=False); rr = r + t * 0.5 + 0.5
        xs = np.clip(np.round(cx + rr * np.cos(k)).astype(int), 0, ink.shape[1] - 1); ys = np.clip(np.round(cy + rr * np.sin(k)).astype(int), 0, ink.shape[0] - 1)
        near = np.array([ink[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].any() for x, y in zip(xs, ys)])
        if near.mean() >= 0.85:
            out.append((float(cx), float(cy), float(r)))
    return out


def _bb(boxes, g):
    return (min(boxes[i][0] for i in g), min(boxes[i][1] for i in g), max(boxes[i][2] for i in g), max(boxes[i][3] for i in g))


def along(ink, y, xa, xb, hop):
    """the extent of a horizontal line followed along its row from [xa, xb], stepping over gaps no wider than hop (a ring drawn over
    the line with white inside leaves a gap of its hole's width)"""
    W = ink.shape[1]; row = ink[max(y - 2, 0):y + 3].any(axis=0)
    def run(x, step):
        while True:
            nxt = [x + step * k for k in range(1, int(hop) + 2) if 0 <= x + step * k < W and row[x + step * k]]
            if not nxt:
                return x
            x = nxt[0]
    return run(xa, -1), run(xb, 1)


def baseline_of(ink, found):
    """the axis of a stem plot from its rings: the largest set of rings at one height, joined by ink along that row from ring to ring.
    Returns (y, x start, x end, thickness) or None"""
    best = None
    for cx, cy, r in found:
        row = [q for q in found if abs(q[1] - cy) <= max(2.0, 0.4 * r)]
        if len(row) < 2:
            continue
        row.sort(key=lambda q: q[0]); y = int(round(float(np.median([q[1] for q in row]))))
        joined = all(ink[max(y - 2, 0):y + 3, int(a[0] + a[2]):int(b_[0] - b_[2]) + 1].any(axis=0).mean() >= 0.9
                     for a, b_ in zip(row, row[1:]) if b_[0] - b_[2] > a[0] + a[2])
        if joined and (best is None or len(row) > len(best[1])):
            best = (y, row)
    if not best:
        return None
    y, row = best; W = ink.shape[1]; xa, xb = int(row[0][0]), int(row[-1][0])
    while xb + 1 < W and ink[max(y - 2, 0):y + 3, xb + 1].any():               # the axis runs on past the last ring (to the arrow or n)
        xb += 1
    while xa - 1 >= 0 and ink[max(y - 2, 0):y + 3, xa - 1].any():
        xa -= 1
    col = ink[:, (xa + xb) // 2]; t = 2
    return float(y), xa, xb, t


def lattice(samples, notes):
    """each sample's index along the regular pitch the samples sit at; those off it are flagged"""
    pitch = None
    if len(samples) >= 3:
        xs = np.array([s['x'] for s in samples]); d = np.diff(xs)
        pitch = float(np.median(d[d <= 1.5 * np.percentile(d, 25)])) if len(d) else None
    if pitch and pitch >= 4:
        x0 = samples[0]['x']; xs = np.array([s['x'] for s in samples])
        for _ in range(3):
            ks = np.round((xs - x0) / pitch)
            if len(set(ks)) >= 2:
                pitch, x0 = [float(v) for v in np.polyfit(ks, xs, 1)]
        for s in samples:
            k = (s['x'] - x0) / pitch; s['k'] = int(round(k)); s['off'] = round(abs(k - round(k)), 2)
        bad = [s for s in samples if s['off'] > 0.25]
        if bad:
            notes.append('%d sample(s) off the lattice' % len(bad))
    return pitch


def trace_rings(im, rec, x_id):
    """(2026-11-29) a stem plot whose samples end in hollow circles: every ring found in the picture is a candidate sample; a ring
    on the baseline is a zero sample; a ring off it is a sample when a bar of ink joins it to the baseline in its own column. The
    vertical axis, a printed digit and the dots of an ellipsis are not rings with a bar, so they drop out without a rule of their
    own. Same output as trace()."""
    H, W = im.shape[:2]; ink = C.ink_soft(im)
    by = {l['id']: l for l in rec['h_lines'] + rec['v_lines'] if 'id' in l}
    samples, notes = [], []
    if x_id in by:
        hx = by[x_id]; base = float(hx['pos']); t = max(int(hx['thick']), 1); xa, xb = hx['a'], hx['b']; found = rings(ink, t)
        xa, xb = along(ink, int(round(base)), xa, xb, max([2 * q[2] + t for q in found] + [6]))   # the axis runs on through bold rings
        #                                                                         (drawn over it, white inside) that cut the line candidate short
    else:                                                                       # rings on the axis cut it into pieces too short to be a
        found = rings(ink, 2); b = baseline_of(ink, found)                      # line candidate (x[n] = delta[n]): the axis is measured
        if b is None:                                                           # from the zero rings that sit on it in a row
            return {'axes': None, 'box': None, 'kind': 'stem', 'samples': [], 'pitch': None, 'bars_up': 0, 'bars_down': 0, 'dots': 0, 'marked': 0,
                    'notes': ['no baseline: no line candidate and no row of rings on a line'], 'curves': [], 'extra': [], 'v_dashed': [], 'h_dashed': [],
                    'ticks': [], 'points': [], 'ends': 'hollow'}
        base, xa, xb, t = b; x_id = None; notes.append('baseline measured from the rings on it (y=%.0f)' % base)
    for cx, cy, r in found:
        if not (xa - 2.5 * r - t <= cx <= xb + 2.5 * r + t):                   # the first ring may sit at the very end of the axis line
            continue
        if abs(cy - base) <= max(2.0, 0.6 * r):
            samples.append({'x': round(cx, 1), 'y': round(cy, 1), 'kind': 'dot', 'height': 0, 'width': int(round(2 * r)), 'mark': True, 'ring': True})
            #               the ring where it is printed (a pixel or two off the axis line is how it was drawn); its value is 0
            continue
        y0, y1 = (cy + r, base - t) if cy < base else (base + t, cy - r)       # the column between the ring and the baseline
        ys = np.arange(int(np.floor(min(y0, y1))), int(np.ceil(max(y0, y1))) + 1)
        if len(ys) < 2:
            continue
        x = int(round(cx)); col = ink[np.clip(ys, 0, H - 1)][:, max(x - 1, 0):x + 2].any(axis=1)
        touching = abs(cy - base) - r <= max(t + 2, 1.5 * r)                    # a small value: the ring nearly sits on the axis, its bar shorter than the ring
        if touching or col.mean() >= 0.85:
            samples.append({'x': round(cx, 1), 'y': cy, 'kind': 'bar', 'height': int(round(base - cy)), 'width': max(t, 2), 'mark': True, 'ring': True,
                            'on_line': False, 'full': int(round(abs(base - cy) + r))})
        else:
            notes.append('a ring at x=%.0f with no bar to the baseline left out' % cx)
    samples.sort(key=lambda s: s['x'])
    pitch = lattice(samples, notes)
    ys = [s['y'] for s in samples] or [base]
    ax = {'yaxis_x': float(xa), 'y_top': int(min(ys)), 'y_bottom': int(max(max(ys), base)), 'xaxis_y': float(base), 'x_start': int(xa), 'x_end': int(xb), 'kind': 'baseline', 'x_tag': x_id}
    return {'axes': ax, 'box': [int(xa), int(min(ys)), int(xb), int(max(max(ys), base))], 'kind': 'stem', 'samples': samples, 'pitch': round(pitch, 2) if pitch else None,
            'bars_up': sum(1 for s in samples if s['height'] > 0), 'bars_down': sum(1 for s in samples if s['height'] < 0), 'dots': sum(1 for s in samples if s['kind'] == 'dot'),
            'marked': sum(1 for s in samples if s['kind'] == 'bar'), 'notes': notes, 'curves': [], 'extra': [], 'v_dashed': [], 'h_dashed': [], 'ticks': [], 'points': [],
            'ends': 'hollow'}

def overlay(im, g, path):
    """every sample over the picture: a yellow-and-black bar from the baseline to the sample and a magenta ring on it; dots get a ring only"""
    from PIL import Image, ImageDraw
    P = Image.fromarray((im * 255).astype(np.uint8)).convert('RGB'); d = ImageDraw.Draw(P); a = g['axes']
    d.line([(a['x_start'], a['xaxis_y']), (a['x_end'], a['xaxis_y'])], fill=(0, 200, 230), width=3)
    for s in g['samples']:
        if s['kind'] == 'bar':
            d.line([(s['x'], a['xaxis_y']), (s['x'], s['y'])], fill=(255, 235, 0), width=7); d.line([(s['x'], a['xaxis_y']), (s['x'], s['y'])], fill=(0, 0, 0), width=2)
        r = 7 if s['kind'] == 'bar' else 6
        d.ellipse([s['x'] - r, s['y'] - r, s['x'] + r, s['y'] + r], outline=(230, 0, 160) if s.get('off', 0) <= 0.25 else (255, 0, 0), width=3)
    P.save(path)


def main():
    src, x_id, pref = sys.argv[1], sys.argv[2], sys.argv[3]
    im, f = GV.normalise(K.load(src)); rec = C.find(im); g = trace(im, rec, x_id)
    io.open(pref + '_stems.json', 'w', encoding='utf-8').write(json.dumps({'w': im.shape[1], 'h': im.shape[0], 'graphs': [g]}))
    overlay(im, g, pref + '_stems.png')
    print('%s | %d samples: %d up, %d down, %d dots; pitch %s | %s' % (os.path.basename(src), len(g['samples']), g['bars_up'], g['bars_down'], g['dots'], g['pitch'], '; '.join(g['notes'])))


if __name__ == '__main__':
    main()
