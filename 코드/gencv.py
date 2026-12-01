# General image processing for figures of any course (no model call here). It differs from cvkit.py, which was written
# around one textbook's drawing style, in what it takes for granted:
#   - size: the picture is first rescaled so that its typical stroke is about as thick as in the pictures the size limits
#     were set on, and a tinted paper colour is turned white;
#   - curves: any strongly coloured stroke (colours are found from the picture, or taken from a hint), and dark curves
#     when a hint says the curve is black;
#   - axes: any pair of long solid lines that meet or cross (corner at lower left, crossing in the middle, two sides of
#     a frame), several pairs per picture (several panels); a curve only has to lie inside the pair's span;
#   - circuits: a wire network with terminals, sources, junctions or grounds - a ground symbol is not required; only the
#     outline of a tinted device body is taken out, not everything that lies on a tinted background.
# Hints (from the model's first reading of the page) are optional: {"type", "graph": {"curve_colors": [...]}, ...}.
import numpy as np
import cv2
import networkx as nx
from scipy import ndimage
import cvkit as K

HUES = {'red': [(342, 360), (0, 18)], 'orange': [(18, 45)], 'yellow': [(45, 70)], 'green': [(70, 165)], 'cyan': [(165, 205)], 'blue': [(205, 262)],
        'purple': [(262, 292)], 'violet': [(262, 292)], 'magenta': [(292, 342)], 'pink': [(292, 342)]}
TARGET_STROKE = 2.6


def stroke_width(im):
    """typical thickness of the dark strokes: their area divided by the length of their centre lines"""
    dark = im.mean(axis=2) < 0.6
    if dark.sum() < 80:
        return TARGET_STROKE
    return float(dark.sum() / max(K.thin(dark).sum(), 1))


def normalise(im):
    """(picture with white paper and standard stroke thickness, scale factor applied)"""
    q = (im * 15.99).astype(np.int32); key = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    vals, counts = np.unique(key, return_counts=True)
    bg = im[key == vals[counts.argmax()]].mean(axis=0)
    if bg.min() > 0.55 and bg.min() < 0.965:                                # light paper that is not white
        im = np.clip(im / bg, 0, 1).astype(np.float32)
    f = float(np.clip(TARGET_STROKE / stroke_width(im), 0.45, 2.0))
    if 0.76 < f < 1.3:                                                      # close enough to the size the limits were set on
        return im, 1.0
    H, W = im.shape[:2]
    im2 = cv2.resize(im, (max(int(round(W * f)), 8), max(int(round(H * f)), 8)), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return np.clip(im2, 0, 1).astype(np.float32), f


def hue_name(h):
    for name, spans in HUES.items():
        if any(a <= h < b for a, b in spans):
            return name
    return 'red'


def solid_mask(dark, L=70):
    s = np.zeros(dark.shape, bool)
    for horizontal in (True, False):
        for (pos, a, b, t) in K.long_lines(dark, L, horizontal):
            p = int(round(pos))
            if horizontal:
                s[max(p - 4, 0):p + 5, a:b + 1] = True
            else:
                s[a:b + 1, max(p - 4, 0):p + 5] = True
    return s


# ---------------------------------------------------------------- curves in the ink of the axes (added 2026-11-28, CV개선/)
# A time waveform is often drawn in black like its axes (vS beside a cyan vO), and many plain figures have no colour at all.
# Such a curve cannot be told apart from the axes by colour, so it is found by shape inside an axis pair that is already known:
# what is left of the ink when the long straight lines are taken out, as long thin pieces, joined again where an axis or
# another curve cut them, and kept only if it runs across the graph like a function of x (wires of a circuit do not).


def graph_details(m, dots, g):
    """dashed guide lines, labelled ticks and marked points of one graph (same rules as cvkit, inside the graph's span)"""
    ax = g['axes']; box = (g['box'][0] - 4, g['box'][1] - 6, g['box'][2] + 6, g['box'][3] + 4)
    solid = solid_mask(m['dark'])
    cp = np.array([p for c in g['curves'] for p in c['path']] + [[d[0], d[1]] for d in dots], float).reshape(-1, 2)
    anch = lambda x, y: bool(len(cp)) and bool((np.hypot(cp[:, 0] - x, cp[:, 1] - y) <= 14).any())
    xa, ya = ax['xaxis_y'], ax['yaxis_x']
    vd = [v for v in K.dashed_lines(m['dark'], solid, True, box) if abs(v[0] - ya) > 10 and (abs(v[2] - xa) <= 18 or abs(v[1] - xa) <= 18 or anch(v[0], v[1]) or anch(v[0], v[2]))]
    hd = [h for h in K.dashed_lines(m['dark'], solid, False, box) if abs(h[0] - xa) > 10 and (abs(h[1] - ya) <= 16 or abs(h[2] - ya) <= 16 or anch(h[1], h[0]) or anch(h[2], h[0])
                                                                                         or any(abs(h[1] - v[0]) <= 14 or abs(h[2] - v[0]) <= 14 for v in vd))]
    g['v_dashed'] = [{'id': 'V%d' % (i + 1), 'x': v[0], 'y0': v[1], 'y1': v[2]} for i, v in enumerate(vd)]
    g['h_dashed'] = [{'id': 'H%d' % (i + 1), 'y': h[0], 'x0': h[1], 'x1': h[2]} for i, h in enumerate(hd)]
    g['ticks'] = [dict(t, id='t%d' % (i + 1)) for i, t in enumerate(K.find_ticks(m['dark'], ax, vd))]
    gd = [d for d in dots if box[0] - 6 <= d[0] <= box[2] and box[1] <= d[1] <= box[3] + 6]
    g['points'] = [{'id': 'P%d' % (i + 1), 'x': round(d[0], 1), 'y': round(d[1], 1), 'r': round(d[2], 1)} for i, d in enumerate(sorted(gd))]
    for i, c in enumerate(g['curves']):
        c['id'] = 'C%d' % (i + 1)
    return g


