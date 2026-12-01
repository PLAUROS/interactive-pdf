# Splitting a picture into its graph panels (2026-11-28), for the demo service. No model call.
# Recursive cuts along blank bands (rows, then columns, then rows again inside each piece: the XY-cut of page layout analysis).
# A piece is a panel only if it holds a long straight horizontal stroke (an axis or a box edge); pieces without one (a caption
# "(a)", a title, a label off to the side) join the panel nearest to them. The service trusts a split only when the number of
# panels equals the number call 1 gave ("graph_panels"): the two are found independently, so one graph is not cut in pieces
# by a blank band inside it.
import numpy as np
import cvkit as K, candidates as C

GAP_SHARE = 0.025          # a blank band this share of the picture (and at least MIN_GAP px) separates pieces
MIN_GAP = 8
AXIS_SHARE = 0.45          # a horizontal stroke this share of the piece's width (and at least MIN_AXIS px) makes the piece a panel
MIN_AXIS = 60
MARGIN = 6                 # px added around each panel


def _runs(v, gap):
    """non-blank stretches of a 1-D boolean profile, split where at least gap blank entries lie between them"""
    idx = np.flatnonzero(v)
    if len(idx) == 0:
        return []
    out = []; s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap:
            out.append((s, p + 1)); s = i
        p = i
    out.append((s, p + 1))
    return out


def _cut(ink, box, gap, axis, depth):
    y0, y1, x0, x1 = box; sub = ink[y0:y1, x0:x1]
    if not sub.any():
        return []
    prof = sub.any(axis=1 if axis == 0 else 0)
    runs = _runs(prof, gap)
    if len(runs) <= 1 and depth > 0:
        rs = _runs(sub.any(axis=0 if axis == 0 else 1), gap)                 # nothing to cut this way: try the other way once
        if len(rs) <= 1:
            ys = _runs(sub.any(axis=1), 0); xs = _runs(sub.any(axis=0), 0)
            return [(y0 + ys[0][0], y0 + ys[-1][1], x0 + xs[0][0], x0 + xs[-1][1])]
        axis, runs = 1 - axis, rs
    elif len(runs) <= 1:
        ys = _runs(sub.any(axis=1), 0); xs = _runs(sub.any(axis=0), 0)
        return [(y0 + ys[0][0], y0 + ys[-1][1], x0 + xs[0][0], x0 + xs[-1][1])]
    out = []
    for a, b in runs:
        nb = (y0 + a, y0 + b, x0, x1) if axis == 0 else (y0, y1, x0 + a, x0 + b)
        out += _cut(ink, nb, gap, 1 - axis, depth + 1) if depth < 6 else [nb]
    return out


def _has_axis(ink, b):
    y0, y1, x0, x1 = b; sub = ink[y0:y1, x0:x1]; w = x1 - x0
    need = max(MIN_AXIS, AXIS_SHARE * w)
    if w < need:
        return False
    for row in sub:
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        if len(s) and (e - s).max() >= need:
            return True
    return False


def _dist(a, b):
    dy = max(0, max(a[0], b[0]) - min(a[1], b[1])); dx = max(0, max(a[2], b[2]) - min(a[3], b[3]))
    return float(np.hypot(dx, dy))


GAP_TRIES = (GAP_SHARE,)                  # 2026-11-28: narrower bands (0.015, 0.01) were tried to reach the wanted count; on f405 that cut a caption underline off as a "panel", so only one band width is used


def split(im, want=None):
    """panels of a picture (float RGB as cvkit.load gives): [(x0, y0, x1, y1)] in pixels, top to bottom then left to right,
    with the pieces that were cut. want: the panel count call 1 gave; narrower bands are tried until that count comes out"""
    ink = C.ink_soft(im); best = None
    for share in GAP_TRIES if want else GAP_TRIES[:1]:
        best = _split(im, ink, share)
        if want is None or len(best[0]) == want:
            break
    return best


def _split(im, ink, share):
    H, W = im.shape[:2]
    gap = max(MIN_GAP, int(share * max(H, W)))
    pieces = _cut(ink, (0, H, 0, W), gap, 0, 0)
    panels = [p for p in pieces if _has_axis(ink, p)]
    if not panels:
        return [], pieces
    boxes = [list(p) for p in panels]
    for p in pieces:
        if p in panels:
            continue
        k = min(range(len(panels)), key=lambda i: _dist(p, panels[i]))      # a caption or label joins the nearest panel
        b = boxes[k]; b[0], b[1], b[2], b[3] = min(b[0], p[0]), max(b[1], p[1]), min(b[2], p[2]), max(b[3], p[3])
    out = [(max(b[2] - MARGIN, 0), max(b[0] - MARGIN, 0), min(b[3] + MARGIN, W), min(b[1] + MARGIN, H)) for b in boxes]
    out = _merge_overlaps(out)
    out.sort(key=lambda r: (round(r[1] / max(H * 0.1, 1)), r[0]))
    return out, pieces


def _merge_overlaps(rs):
    rs = [list(r) for r in rs]; changed = True
    while changed:
        changed = False
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0:
                    rs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]; del rs[j]; changed = True; break
            if changed:
                break
    return [tuple(r) for r in rs]


if __name__ == '__main__':
    import sys
    im = K.load(sys.argv[1]); ps, pieces = split(im, int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(len(ps), ps, len(pieces))
