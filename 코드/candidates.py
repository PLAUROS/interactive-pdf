# Line candidates for the frame of a graph (설계/통합설계/LLM_CV_통합설계_2판.md, S1). No judgement here: every long straight
# horizontal or vertical stroke is listed with what was measured on it, and the model picks the axes by number later.
# What differs from gencv.axis_lines / find_graphs:
#   - ink is found by local contrast, so a one-pixel pale axis counts (a fixed darkness threshold lost it);
#   - a line may be broken by small gaps (a curve crossing with a white halo, dots sitting on the axis, dashes);
#   - the shortest line taken is a share of the picture size, lower for vertical lines (a y axis can be short);
#   - no arrowhead, colour or position is required; a horizontal line alone is a possible frame (many stem plots and
#     waveforms have no vertical axis);
#   - repeated lines are listed as one group and not tagged one by one: vertical lines standing on one horizontal line
#     (stems, sample bars, guide lines) and the inner lines of a grid. Lines at the two ends of the horizontal line, the
#     outer lines of a grid and a line much longer than its neighbours stay tagged: they may be axes or frame edges.
# Positions are in the pixels of the normalised picture (gencv.normalise), like every other CV result. The tag picture is
# drawn larger for small figures (view_scale) so that the tags stay readable and cover little.
# Usage: python -I candidates.py <figure png> <out prefix>   -> <prefix>_cand.json, <prefix>_cand.txt, <prefix>_cand.png
import io, json, os, sys
import numpy as np
import cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cvkit as K
import gencv as GV

CONTRAST = 0.12        # ink: at least this much darker than the paper round it (share of the paper's brightness)
GAP_SHARE, GAP_MIN = 0.02, 6          # gaps of up to this share of the picture side are bridged along a line
H_SHARE, H_MIN = 0.25, 60             # a horizontal line is at least this share of the picture width
V_SHARE, V_MIN = 0.12, 36             # a vertical line is at least this share of the picture height
T_MAX = 16             # a band thicker than this is a filled shape or a row of text, not a line
FILLED = 13            # ink that holds a disc of this diameter is a filled shape
ROW_FILL = 0.45        # along a line at least this share of the pixels is ink (a dashed line passes, a row cutting through separate bars does not)
CAP = 16               # more lines than this to tag: the picture is refused as too crowded (no ranking by length)
GROUP_MIN = 4          # this many similar lines are listed as one group
GROUP_FILL = 0.7       # thin pale stems are not fully inked along their length; dashed guide lines are about half
TAG_FILL = 0.75        # a line inked along less than this share is dashed or dotted: counted, but not offered as an axis
VIEW_MIN, VIEW_MAX = 700, 2400        # longer side of the tag picture, in pixels sent to the model
S8 = np.ones((3, 3), np.uint8)


def ink_soft(im):
    """everything drawn, pale thin strokes included: darker than the local paper, or clearly coloured"""
    lum = im.mean(axis=2)
    paper = cv2.blur(cv2.dilate(lum, np.ones((31, 31), np.uint8)), (31, 31))
    contrast = np.clip((paper - lum) / np.maximum(paper, 1e-3), 0, 1)
    mx, mn = im.max(axis=2), im.min(axis=2)
    return (contrast > CONTRAST) | (((mx - mn) > 0.25) & (mx > 0.35))


def _lines(ink, horizontal, lmin, gap):
    """long thin bands along one direction: [{pos, a, b, thick, fill}] (pos across, a..b along)"""
    m = ink if horizontal else ink.T
    filled = cv2.morphologyEx(K.u8(m), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FILLED, FILLED))) > 0
    flab, fn = ndimage.label(filled, S8); box = np.zeros_like(m)
    for k, sl in enumerate(ndimage.find_objects(flab), 1):                    # only box-like filled areas (tinted label boxes): a bundle of curves
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start          # meeting on an axis is thick too, and the axis must stay
        comp = flab[sl] == k
        if hh >= 30 and ww >= 30 and comp.sum() >= 0.6 * hh * ww:
            box[sl] |= comp
    m = m & ~(cv2.dilate(K.u8(box), np.ones((5, 5), np.uint8)) > 0)
    closed = cv2.morphologyEx(K.u8(m), cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((1, lmin), np.uint8))
    # only rows that are really inked along their length: bars standing close together on an axis (stems, hatching) bridge into
    # long runs too, row after row, and would swallow the axis into one thick band
    dense = cv2.blur(m.astype(np.float32), (lmin, 1)) >= ROW_FILL
    dense = cv2.dilate(K.u8(dense), np.ones((1, lmin), np.uint8)) > 0
    mask = (opened > 0) & dense; out = []; live = []
    # row by row: runs of one row join the band of the row above only when their two ends agree. A thick curve lying on an
    # axis then stays apart from the axis (its runs are shorter), where a connected-component test lost both as one thick blob.
    def close_band(bd):
        if len(bd['rows']) > T_MAX:
            return
        a_, b_ = int(np.median(bd['as'])), int(np.median(bd['bs'])); r0, r1 = bd['rows'][0], bd['rows'][-1]
        cnt = m[r0:r1 + 1, a_:b_ + 1].sum(axis=1).astype(float)              # real ink (not the bridged gaps) per row of the band
        if b_ - a_ < 0.8 * lmin or cnt.max() < ROW_FILL * (b_ - a_ + 1):
            return
        rows = np.flatnonzero(cnt >= 0.6 * cnt.max())
        out.append({'pos': float(r0 + rows.mean()), 'a': a_, 'b': b_, 'thick': int((cnt >= 0.5 * cnt.max()).sum()), 'fill': round(float(cnt.max() / (b_ - a_ + 1)), 2)})
    for y in range(mask.shape[0]):
        row = mask[y].astype(np.int8); d = np.diff(np.concatenate([[0], row, [0]]))
        runs = [(int(a_), int(b_) - 1) for a_, b_ in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b_ - a_ >= 0.8 * lmin]
        nxt = []
        for a_, b_ in runs:
            tol = max(10, int(0.02 * (b_ - a_)))
            bd = next((q for q in live if not q.get('hit') and abs(q['as'][-1] - a_) <= tol and abs(q['bs'][-1] - b_) <= tol), None)
            if bd is None:
                bd = {'rows': [], 'as': [], 'bs': []}
            else:
                bd['hit'] = True
            bd['rows'].append(y); bd['as'].append(a_); bd['bs'].append(b_); nxt.append(bd)
        for q in live:
            if not q.pop('hit', False):
                close_band(q)
        for q in nxt:
            q.pop('hit', None)
        live = nxt
    for q in live:
        close_band(q)
    out.sort(key=lambda l: (l['pos'], l['a'])); merged = []
    for l in out:                                                             # the same line found twice, and the pieces of one broken (dashed, dotted) line
        p = next((q for q in merged if abs(q['pos'] - l['pos']) <= 3 and ((l['a'] <= q['b'] + gap and q['a'] <= l['b'] + gap) or (l['fill'] < 0.9 and q['fill'] < 0.9))), None)
        if p:
            if l['b'] - l['a'] > p['b'] - p['a']:
                p['pos'], p['thick'], p['fill'] = l['pos'], l['thick'], l['fill']
            p['a'], p['b'] = min(p['a'], l['a']), max(p['b'], l['b'])
        else:
            merged.append(dict(l))
    # letters of a label written along this direction (a rotated axis title): several broken lines side by side
    keep = []
    for l in merged:
        near = [q for q in merged if q is not l and q['fill'] < 0.9 and abs(q['pos'] - l['pos']) <= 16 and q['a'] <= l['b'] and l['a'] <= q['b']]
        if l['fill'] < 0.9 and len(near) >= 2:
            continue
        keep.append(l)
    return keep


def _colour(im, ink, l, horizontal):
    p = int(round(l['pos'])); a, b = l['a'], l['b'] + 1
    px = im[max(p - 1, 0):p + 2, a:b][ink[max(p - 1, 0):p + 2, a:b]] if horizontal else im[a:b, max(p - 1, 0):p + 2][ink[a:b, max(p - 1, 0):p + 2]]
    if len(px) == 0:
        return 'unknown'
    rgb = np.median(px, axis=0); mx, mn = float(rgb.max()), float(rgb.min())
    if mx - mn < 0.18:
        return 'black' if rgb.mean() < 0.35 else 'grey'
    return GV.hue_name(float(cv2.cvtColor(np.float32([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0, 0]))


def _ticks(m, l):
    """short stubs standing on the line: the larger count of the two sides (m: ink with the line running along the rows)"""
    p = int(round(l['pos'])); t = max(l['thick'], 1); best = 0
    for lo, hi in ((p - t - 8, p - t - 1), (p + t + 1, p + t + 8)):
        lo, hi = max(lo, 0), min(hi, m.shape[0] - 1)
        if hi <= lo:
            continue
        band = m[lo:hi + 1, l['a']:l['b'] + 1].sum(axis=0) >= 0.7 * (hi - lo + 1)      # ink through nearly the whole band: a stub
        runs = np.diff(np.concatenate([[0], band.astype(np.int8), [0]]))
        widths = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
        best = max(best, int((widths <= 7).sum()))
    return best


def _arrow(m, l, at_end):
    """an arrowhead at one end: the ink across the line is clearly wider a few pixels before the end and narrows to the tip"""
    p = int(round(l['pos'])); t = max(l['thick'], 1); reach = 14
    xs = list(range(l['b'] - reach, l['b'] + 1)) if at_end else list(range(l['a'] + reach, l['a'] - 1, -1))      # from inside towards the tip
    ext = []
    for x in xs:
        if not 0 <= x < m.shape[1]:
            return False
        rows = np.flatnonzero(m[max(p - 12, 0):p + 13, x])
        ext.append(int(rows.max() - rows.min() + 1) if len(rows) else 0)
    return bool(ext) and max(ext[:10]) >= max(7, 3 * t) and ext[-1] <= max(ext[:10]) - 3


def _group_grid(ls, side, groups):
    """the inner lines of a grid: lines with the same ends, evenly spaced. The two outer ones stay tagged."""
    tol = max(8, int(0.03 * side)); used = set()
    for l in ls:
        if id(l) in used or 'group' in l:
            continue
        same = sorted([m for m in ls if id(m) not in used and 'group' not in m and abs(m['a'] - l['a']) <= tol and abs(m['b'] - l['b']) <= tol], key=lambda m: m['pos'])
        if len(same) < GROUP_MIN + 2:
            continue
        gaps = np.diff([m['pos'] for m in same])
        if gaps.std() > 0.25 * gaps.mean():
            continue
        for m in same:
            used.add(id(m))
        for m in same[1:-1]:
            m['group'] = len(groups)
        groups.append({'kind': 'grid', 'dir': same[0]['dir'], 'count': len(same) - 2, 'first': round(same[1]['pos'], 1), 'last': round(same[-2]['pos'], 1)})


def _group_on(hs, vs, W, groups):
    """vertical lines standing on (or crossing) one horizontal line: stems, sample bars, guide lines"""
    tol = max(6, int(0.015 * W))
    for hi, h in enumerate(hs):
        if 'group' in h:
            continue
        on = [v for v in vs if 'group' not in v and v['fill'] >= GROUP_FILL and h['a'] - 4 <= v['pos'] <= h['b'] + 4 and v['a'] - 6 <= h['pos'] <= v['b'] + 6
              and abs(v['pos'] - h['a']) > tol and abs(v['pos'] - h['b']) > tol]             # a line at either end of the horizontal line may be an axis or a frame edge
        if len(on) >= GROUP_MIN:
            med = float(np.median([v['length'] for v in on])); on = [v for v in on if v['length'] <= 1.5 * med]      # a much longer line may be the vertical axis
        if len(on) >= GROUP_MIN:
            for v in on:
                v['group'] = len(groups)
            groups.append({'kind': 'on a line', 'on': hi, 'count': len(on), 'first': round(min(v['pos'] for v in on), 1), 'last': round(max(v['pos'] for v in on), 1),
                           'tallest': max(v['length'] for v in on)})


def view_scale(W, H):
    """how much larger (or smaller) the picture is drawn for the model: small figures are enlarged so that tags cover little"""
    m = max(W, H)
    return VIEW_MIN / m if m < VIEW_MIN else (VIEW_MAX / m if m > VIEW_MAX else 1.0)


def find(im):
    """im: normalised RGB float picture. Returns the candidate record."""
    H, W = im.shape[:2]; ink = ink_soft(im)
    gh, gv = max(GAP_MIN, int(GAP_SHARE * W)), max(GAP_MIN, int(GAP_SHARE * H))
    hs = _lines(ink, True, max(H_MIN, int(H_SHARE * W)), gh)
    vs = _lines(ink, False, max(V_MIN, int(V_SHARE * H)), gv)
    for ls, m, d in ((hs, ink, 'h'), (vs, ink.T, 'v')):
        for l in ls:
            solid = l['fill'] >= 0.9                                         # ticks and arrowheads are only measured on solid lines: on dotted ones they are noise
            l.update(dir=d, length=l['b'] - l['a'], colour=_colour(im, ink, l, d == 'h'), solid=solid, ticks=_ticks(m, l) if solid else 0,
                     arrow_start=solid and _arrow(m, l, False), arrow_end=solid and _arrow(m, l, True))
    groups = []
    _group_grid(hs, W, groups); _group_grid(vs, H, groups); _group_on(hs, vs, W, groups)
    for ls, d in ((hs, 'h'), (vs, 'v')):                                     # dashed and dotted lines: counted, never an axis
        broken = [l for l in ls if 'group' not in l and l['fill'] < TAG_FILL]
        if broken:
            for l in broken:
                l['group'] = len(groups)
            groups.append({'kind': 'broken', 'dir': d, 'count': len(broken)})
    tagged = [l for l in hs + vs if 'group' not in l]
    for k, l in enumerate(tagged, 1):
        l['id'] = 'L%d' % k
    pairs = []
    for v in vs:
        for h in hs:
            if 'group' in v or 'group' in h:
                continue
            if h['a'] - 12 <= v['pos'] <= h['b'] + 12 and v['a'] - 12 <= h['pos'] <= v['b'] + 12:
                corner = abs(h['a'] - v['pos']) <= 14 and abs(v['b'] - h['pos']) <= 14
                tee = not corner and (abs(v['a'] - h['pos']) <= 14 or abs(v['b'] - h['pos']) <= 14 or abs(h['a'] - v['pos']) <= 14 or abs(h['b'] - v['pos']) <= 14)
                pairs.append({'h': h['id'], 'v': v['id'], 'kind': 'corner' if corner else ('tee' if tee else 'cross')})
    return {'w': W, 'h': H, 'h_lines': hs, 'v_lines': vs, 'groups': groups, 'pairs': pairs, 'tagged': len(tagged), 'too_many': len(tagged) > CAP,
            'view_scale': round(view_scale(W, H), 3)}


def table(rec):
    """the candidates as the text table that goes with the tag picture"""
    rows = []
    for l in rec['h_lines'] + rec['v_lines']:
        if 'id' not in l:
            continue
        ends = ('left', 'right') if l['dir'] == 'h' else ('top', 'bottom')
        arrows = [e for e, k in zip(ends, ('arrow_start', 'arrow_end')) if l[k]]
        rows.append('%s: %s line, %s, %d%% of the picture %s, %s%s%s' % (
            l['id'], 'horizontal' if l['dir'] == 'h' else 'vertical', l['colour'], round(100 * l['length'] / (rec['w'] if l['dir'] == 'h' else rec['h'])),
            'width' if l['dir'] == 'h' else 'height', 'solid' if l['solid'] else 'broken or dashed', ', %d tick marks on it' % l['ticks'] if l['ticks'] else '',
            ''))                                                              # arrowheads are not written yet: the test fires on 163 of 180 figures (2026-11-28), so it is noise
    for g in rec['groups']:
        if g['kind'] == 'broken':
            rows.append('(not tagged) %d dashed or dotted %s lines' % (g['count'], 'horizontal' if g['dir'] == 'h' else 'vertical'))
        elif g['kind'] == 'grid':
            rows.append('(not tagged) %d evenly spaced %s grid lines between two tagged lines' % (g['count'], 'horizontal' if g['dir'] == 'h' else 'vertical'))
        else:
            rows.append('(not tagged) %d vertical bars or lines standing on %s' % (g['count'], rec['h_lines'][g['on']].get('id', 'a grid line')))
    return '\n'.join(rows)


def draw(im, rec, path):
    """the tag picture: each tagged line in two tones, its number in a pill placed where it covers the least ink and no other pill"""
    from PIL import Image, ImageDraw, ImageFont
    s = rec.get('view_scale', 1.0); W, H = int(round(rec['w'] * s)), int(round(rec['h'] * s))
    base = (im * 255).astype(np.uint8)
    if s != 1.0:
        base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    ink = ink_soft(base.astype(np.float32) / 255.0)
    P = Image.fromarray(base).convert('RGB'); d = ImageDraw.Draw(P)
    try:
        font = ImageFont.truetype('arialbd.ttf', 17)
    except Exception:
        font = ImageFont.load_default()
    pw, ph, off = 36, 22, 9; placed = []
    lines = [l for l in rec['h_lines'] + rec['v_lines'] if 'id' in l]
    colour = lambda l: (230, 0, 160) if l['dir'] == 'h' else (0, 140, 60)
    for l in lines:                                                           # the lines first, the pills over them
        a, b, p = l['a'] * s, l['b'] * s, l['pos'] * s
        pts = [(a, p), (b, p)] if l['dir'] == 'h' else [(p, a), (p, b)]
        d.line(pts, fill=(255, 255, 255), width=5); d.line(pts, fill=colour(l), width=2)
    for l in sorted(lines, key=lambda l: -l['length']):
        a, b, p = l['a'] * s, l['b'] * s, l['pos'] * s; best = None
        for frac in (0.5, 0.3, 0.7, 0.15, 0.85, 0.05, 0.95):
            for side in (-1, 1):
                along = a + frac * (b - a)
                if l['dir'] == 'h':
                    x, y = along - pw / 2, p + (off if side > 0 else -off - ph)
                else:
                    x, y = p + (off if side > 0 else -off - pw), along - ph / 2
                x, y = int(min(max(x, 1), W - pw - 1)), int(min(max(y, 1), H - ph - 1))
                clash = any(x < q[0] + pw + 2 and q[0] < x + pw + 2 and y < q[1] + ph + 2 and q[1] < y + ph + 2 for q in placed)
                score = (clash, float(ink[y:y + ph, x:x + pw].mean()))
                if best is None or score < best[0]:
                    best = (score, x, y, along)
        _, x, y, along = best; placed.append((x, y))
        anchor = (along, p) if l['dir'] == 'h' else (p, along)
        d.line([(x + pw / 2, y + ph / 2), anchor], fill=colour(l), width=1)   # a thin leader from the pill to its line
        d.rounded_rectangle([x, y, x + pw, y + ph], radius=9, fill=colour(l)); d.text((x + 6, y + 1), l['id'], fill=(255, 255, 255), font=font)
    P.save(path)


def main():
    src, pref = sys.argv[1], sys.argv[2]
    im, f = GV.normalise(K.load(src)); rec = find(im); rec['scale'] = round(f, 3)
    io.open(pref + '_cand.json', 'w', encoding='utf-8').write(json.dumps(rec))
    io.open(pref + '_cand.txt', 'w', encoding='utf-8').write(table(rec))
    draw(im, rec, pref + '_cand.png')
    print('%s | %d horizontal, %d vertical (%d tagged), %d group(s), %d pair(s)%s' % (os.path.basename(src), len(rec['h_lines']), len(rec['v_lines']), rec['tagged'],
                                                                                    len(rec['groups']), len(rec['pairs']), ' | too many' if rec['too_many'] else ''))


if __name__ == '__main__':
    main()
