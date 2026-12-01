# Shared image-processing parts for lecture figures (no model call anywhere in this file).
# Everything works on the figure crop as an RGB array in 0..1 and returns positions in crop pixels.
#   curves   : coloured strokes followed along their centre line (skeleton), so steep, vertical and zigzag strokes
#              and several curves that share a stretch (a family leaving one origin) are each returned as one ordered path
#   axes     : the pair of long solid lines that end in arrowheads and meet at an origin
#   dashed   : collinear rows / columns of short dashes
#   ticks    : short stubs on the x axis and dashed lines that reach it, each matched to the text cluster printed below
#   dots     : filled round marks (operating points, wire junctions)
#   circuit  : wire centre lines as a graph, with ground symbols, open terminals, junction dots and free wire ends
import numpy as np
import cv2
import networkx as nx
from scipy import ndimage

S8 = np.ones((3, 3), bool)


def load(path):
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)        # np.fromfile: paths with Korean letters
    return a[..., ::-1].astype(np.float32) / 255.0


def ell(d):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def u8(m):
    return m.astype(np.uint8)


def masks(im):
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    mean = im.mean(axis=2); sat = im.max(axis=2) - im.min(axis=2)
    cyan = (B > 0.6) & (G > 0.45) & (R < 0.5)                              # the stroke colour of curves and current arrows
    dark = (mean < 0.68) & (sat < 0.25)                                    # grey to black: axes, wires, text
    black = (mean < 0.40) & (sat < 0.25)
    fill = (R > 0.55) & (R < 0.93) & (B > 0.9) & (B - R > 0.05) & ~cyan    # pale blue: the body of a device symbol
    fill = cv2.morphologyEx(u8(fill), cv2.MORPH_OPEN, ell(9)) > 0          # areas only, not the soft edge of a stroke
    return {'cyan': cyan, 'dark': dark, 'black': black, 'fill': fill}


def thin(mask):
    """Zhang-Suen thinning: a one pixel wide centre line of every stroke."""
    img = u8(mask).copy(); img[0, :] = img[-1, :] = 0; img[:, 0] = img[:, -1] = 0
    while True:
        changed = False
        for step in (0, 1):
            P2 = np.roll(img, 1, 0); P6 = np.roll(img, -1, 0); P4 = np.roll(img, -1, 1); P8 = np.roll(img, 1, 1)
            P3 = np.roll(P2, -1, 1); P9 = np.roll(P2, 1, 1); P5 = np.roll(P6, -1, 1); P7 = np.roll(P6, 1, 1)
            N = [P2, P3, P4, P5, P6, P7, P8, P9]
            Bn = sum(N)
            An = sum(((N[i] == 0) & (N[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            kill = (img == 1) & (Bn >= 2) & (Bn <= 6) & (An == 1) & c
            if kill.any():
                img[kill] = 0; changed = True
        if not changed:
            return img.astype(bool)


def graph_of(skel):
    ys, xs = np.nonzero(skel)
    pts = set(zip(xs.tolist(), ys.tolist()))
    G = nx.Graph(); G.add_nodes_from(pts)
    for (x, y) in pts:
        for dx, dy in ((1, 0), (0, 1)):
            if (x + dx, y + dy) in pts:
                G.add_edge((x, y), (x + dx, y + dy), weight=1.0)
        for dx, dy in ((1, 1), (1, -1)):                                   # a diagonal step only where no square step does the same
            q = (x + dx, y + dy)
            if q in pts and (x + dx, y) not in pts and (x, y + dy) not in pts:
                G.add_edge((x, y), q, weight=1.414)
    return G


def prune(G, min_len):
    """remove short side twigs left by thinning (an end that reaches a fork within min_len pixels)"""
    for _ in range(3):
        cut = []
        for e in [n for n in G if G.degree(n) == 1]:
            walk = [e]; prev = None; cur = e; length = 0.0
            while True:
                nb = [n for n in G[cur] if n != prev]
                if len(nb) != 1:
                    break
                length += G[cur][nb[0]]['weight']; prev, cur = cur, nb[0]
                if G.degree(cur) >= 3 or length > min_len:
                    break
                walk.append(cur)
            if length <= min_len and G.degree(cur) >= 3:
                cut += walk
        if not cut:
            break
        G.remove_nodes_from(cut)
    return G


def find_dots(black):
    """filled round marks. Thin lines are removed first; what is left is a mark only if it fills its enclosing circle
    (an arrowhead is a triangle and fills well under half of it)."""
    op = cv2.morphologyEx(u8(black), cv2.MORPH_OPEN, ell(5))
    cs, _ = cv2.findContours(op, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        (cx, cy), R = cv2.minEnclosingCircle(c)
        area = cv2.contourArea(c) + len(c) / 2                              # contour area misses half of the rim pixels
        if 3.5 <= R <= 13 and area / (np.pi * R * R) >= 0.74:
            out.append((float(cx), float(cy), float(R) + 1.0))
    return out


def long_lines(mask, L, horizontal):
    """solid straight lines at least L pixels long: (position across, start, end, thickness)"""
    k = np.ones((1, L), np.uint8) if horizontal else np.ones((L, 1), np.uint8)
    op = cv2.morphologyEx(u8(mask), cv2.MORPH_OPEN, k) > 0
    lab, n = ndimage.label(op, S8)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ys, xs = sl
        if horizontal:
            t = ys.stop - ys.start; out.append(((ys.start + ys.stop - 1) / 2, xs.start, xs.stop - 1, t))
        else:
            t = xs.stop - xs.start; out.append(((xs.start + xs.stop - 1) / 2, ys.start, ys.stop - 1, t))
    return [l for l in out if l[3] <= 9]


def dashed_lines(dark, solid, vertical, box):
    """collinear runs of at least three short dashes inside box = (x0, y0, x1, y1): (position, start, end, number of dashes)"""
    k = np.ones((6, 1), np.uint8) if vertical else np.ones((1, 6), np.uint8)
    op = (cv2.morphologyEx(u8(dark), cv2.MORPH_OPEN, k) > 0) & ~solid
    lab, n = ndimage.label(op, S8)
    segs = []
    for sl in ndimage.find_objects(lab):
        ys, xs = sl
        across, along = (xs, ys) if vertical else (ys, xs)
        if across.stop - across.start <= 5 and 6 <= along.stop - along.start <= 60:
            cx, cy = (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                segs.append(((across.start + across.stop - 1) / 2, along.start, along.stop - 1))
    segs.sort()
    out = []; i = 0
    while i < len(segs):
        j = i
        while j + 1 < len(segs) and segs[j + 1][0] - segs[j][0] <= 1.5 and segs[j + 1][0] - segs[i][0] <= 3:
            j += 1
        grp = sorted(segs[i:j + 1], key=lambda s: s[1]); i = j + 1
        chain = [grp[0]]
        for s in grp[1:] + [None]:
            if s is not None and 2 <= s[1] - chain[-1][2] <= 34:
                chain.append(s); continue
            lens = np.array([c[2] - c[1] + 1 for c in chain])                  # printed dashes are all the same length; strokes of text are not
            if len(chain) >= 4 and chain[-1][2] - chain[0][1] >= 40 and (np.abs(lens - np.median(lens)) <= 2).mean() >= 0.7:
                out.append((round(float(np.mean([c[0] for c in chain])), 1), int(chain[0][1]), int(chain[-1][2]), len(chain)))
            chain = [s] if s is not None else []
    return out


def find_ticks(dark, ax, vdashed):
    """places on the x axis that carry a printed label: the origin, short stubs, and dashed lines that come down to the axis.
    Each is kept only if a cluster of text sits right below it; the text itself is read later by the model."""
    xa, ya, xe = ax['xaxis_y'], ax['yaxis_x'], ax['x_end']
    yi = int(round(xa))
    cand = [(ya, 'origin')]
    op = cv2.morphologyEx(u8(dark), cv2.MORPH_OPEN, np.ones((6, 1), np.uint8)) > 0
    lab, n = ndimage.label(op, S8)
    for sl in ndimage.find_objects(lab):
        ys, xs = sl
        hgt = ys.stop - ys.start
        x = (xs.start + xs.stop - 1) / 2
        if xs.stop - xs.start <= 5 and 8 <= hgt <= 34 and ys.start < yi - 3 and yi - 3 <= ys.stop - 1 <= yi + 3 and ya + 8 < x < xe - 30                 and all(abs(x - v[0]) > 4 for v in vdashed) and not dark[yi + 4:yi + 10, max(int(x) - 4, 0):int(x) + 6].any():   # a stub stands on the axis and does not cross it
            cand.append((x, 'stub'))
    for (x, y0, y1, nd) in vdashed:
        if y1 >= yi - 16 and all(abs(x - c[0]) > 4 for c in cand):
            cand.append((x, 'dashed'))
    has_text = dark[yi + 7:yi + 46, :].any(axis=0)
    ticks = []
    solid_kinds = sum(1 for c in cand if c[1] != 'dashed')
    for (x, kind) in sorted(cand):
        xi = int(round(x))
        if kind == 'dashed' and solid_kinds >= 3:
            continue
        if has_text[max(xi - 9, 0):xi + 10].any() and all(abs(x - t['x']) > 6 for t in ticks):
            ticks.append({'x': round(float(x), 1), 'kind': kind})
    return ticks


# ---------------------------------------------------------------- circuit


