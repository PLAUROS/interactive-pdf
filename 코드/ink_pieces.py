# Numbered ink pieces for a figure (2026-11-29), the "Set-of-Mark" step: the drawn ink, without printed text (ocr_text.text_ink) and
# without the two chosen axes, thinned to centre lines and cut at every fork and crossing. Each piece gets a number on a marked copy
# of the figure. A model that reads the figure then answers with numbers only ("curve 1 = pieces 3, 8, 12"), never with pixels;
# code turns the chosen pieces into points for a segmenter (SAM) or draws them back on the ink. Nothing here decides what a piece is.
#   pieces(im, axes) -> [{'id', 'pts': N x 2 array of (x, y) along the piece, 'len'}]
#   draw(im, pieces, path)  the marked picture
import numpy as np, cv2, networkx as nx
import cvkit as K, candidates as C


def ink_of(im, axes=(), pad=2):
    import ocr_text as OT
    ink = C.ink_soft(im); ink = ink & ~OT.text_ink_of(im, ink)
    for l in axes:
        if not l:
            continue
        p = int(round(l['pos'])); t = max(int(l['thick']), 1) // 2 + pad
        if l['dir'] == 'h':
            ink[max(p - t, 0):p + t + 1, max(l['a'], 0):l['b'] + 1] = False
        else:
            ink[max(l['a'], 0):l['b'] + 1, max(p - t, 0):p + t + 1] = False
    return ink


def _order(G, comp):
    """the nodes of one piece in order along it: from an end (a node of degree 1) if there is one, else from anywhere (a loop)"""
    S = G.subgraph(comp); ends = [n for n in S if S.degree(n) <= 1]
    return list(nx.dfs_preorder_nodes(S, ends[0] if ends else next(iter(S))))


def fill_pinholes(ink):
    """(2026-11-29) tiny holes inside a thick stroke (an anti-aliased pale rim read as paper in spots) filled: each one becomes a
    small loop of the centre line and two forks, and cut the curve into pieces too short to keep (a hysteresis loop drawn 4 px
    wide had 176 such holes, 377 forks). A hole counts as tiny up to about two stroke widths squared; a drawn ring or a closed
    curve encloses far more."""
    from scipy import ndimage
    sk = K.thin(ink)
    if not sk.any():
        return ink
    w = 2.0 * float(np.median(cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)[sk]))
    holes = ndimage.binary_fill_holes(ink) & ~ink; lab, n = ndimage.label(holes)
    if not n:
        return ink
    size = np.bincount(lab.ravel()); tiny = np.where(size <= max(12.0, 2.0 * w * w))[0]; tiny = tiny[tiny > 0]
    return ink | np.isin(lab, tiny)


def _colour(im, pts):
    q = pts.round().astype(int); return np.median(im[q[:, 1].clip(0, im.shape[0] - 1), q[:, 0].clip(0, im.shape[1] - 1)], axis=0)


def _head(q, at_end, k=12):
    q = q[-k:] if at_end else q[:k][::-1]                                       # pointing out of the piece at that end
    v = q[-1] - q[0]; return v / (np.hypot(*v) or 1.0)


def _sang(u, v):
    """signed angle from u to v, degrees"""
    return float(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)))


def _bend(q, at_end, k=10):
    """(2026-11-29) how fast a piece turns at an end, degrees per pixel (signed, outwards): the heading over the last k points against
    the k before them. 0 for a piece too short to tell, or a straight one."""
    if len(q) < 2 * k + 1:
        return 0.0
    r = q if at_end else q[::-1]
    h1 = r[-k - 1] - r[-2 * k - 1]; h2 = r[-1] - r[-k - 1]
    n1, n2 = np.hypot(*h1), np.hypot(*h2)
    return _sang(h1 / n1, h2 / n2) / k if n1 and n2 else 0.0


def _rot(v, deg):
    t = np.radians(deg); c, s_ = np.cos(t), np.sin(t); return np.array([v[0] * c - v[1] * s_, v[0] * s_ + v[1] * c])


def join_through(im, ps, reach, max_turn=12.0, colour_gap=0.15):
    """(2026-11-29) two pieces cut apart at a crossing are joined again before numbering when it is clear-cut: their ends are within
    reach, of one colour, and the second goes on in the first one's direction, the bend each end already has carried across the gap
    (turn under max_turn degrees at both ends), and each
    end is the other's best partner with no close second (the next best turns at least twice as much). Anything less clear stays
    cut and is left to the model. Fewer numbers to read where many curves cross many times (five sines: more than 60 pieces)."""
    if len(ps) < 2:
        return ps
    ps = [dict(p) for p in ps]
    for _ in range(len(ps)):
        cols = [_colour(im, p['pts']) for p in ps]; cands = {}
        for i, a in enumerate(ps):
            for ea in (0, 1):
                pa = a['pts'][-1] if ea else a['pts'][0]; ha = _head(a['pts'], bool(ea))
                for j, b in enumerate(ps):
                    if j == i:
                        continue
                    for eb in (0, 1):
                        pb = b['pts'][-1] if eb else b['pts'][0]; d = np.hypot(*(pb - pa))
                        if d > reach or np.abs(cols[i] - cols[j]).max() > colour_gap:
                            continue
                        hb = -_head(b['pts'], bool(eb)); step = (pb - pa) / (d or 1.0)
                        straight = np.degrees(np.arccos(np.clip(ha @ hb, -1, 1)))
                        if d > 2:
                            straight = max(straight, np.degrees(np.arccos(np.clip(ha @ step, -1, 1))), np.degrees(np.arccos(np.clip(step @ hb, -1, 1))))
                        # (2026-11-29) a curve keeps bending across the gap: the heading carried on at the ends' own rate of turn
                        # (_bend) is what the far side should show. The smaller of the two is used, so whatever joined as a straight
                        # continuation still joins (the bend measured on a short or stepped piece is noisy) and a bending curve also can
                        ca = _bend(a['pts'], bool(ea)); cb = -_bend(b['pts'], bool(eb))
                        bend = 0.5 * (ca + cb) * d
                        turn = abs(_sang(_rot(ha, bend), hb))
                        if d > 2:
                            turn = max(turn, abs(_sang(_rot(ha, bend / 2), step)), abs(_sang(step, _rot(hb, -bend / 2))))
                        turn = min(turn, straight)
                        cands.setdefault((i, ea), []).append((turn, j, eb))
        best = {}
        for k, v in cands.items():
            v.sort()
            if v[0][0] < max_turn and (len(v) == 1 or v[1][0] >= 2 * max(v[0][0], 1.0)):
                best[k] = (v[0][1], v[0][2])
        pair = next(((k, b) for k, b in best.items() if best.get(b) == k and k[0] != b[0]), None)
        if not pair:
            break
        (i, ea), (j, eb) = pair
        a = ps[i]['pts'] if ea else ps[i]['pts'][::-1]                          # a ends at the joint
        b = ps[j]['pts'] if not eb else ps[j]['pts'][::-1]                      # b starts at the joint
        new = {'pts': np.concatenate([a, b]), 'len': ps[i]['len'] + ps[j]['len']}
        ps = [p for k, p in enumerate(ps) if k not in (i, j)] + [new]
    return ps


def dash_runs(dashes, diag, width, max_turn=35.0):
    """(2026-11-29) dashes of one dashed line joined into one run: a dash's end is linked to the next dash when the gap is short for
    the dashes' size (at most 2.5 dash lengths, at least 3 stroke widths + 6 px, at most 6 % of the figure's diagonal) and the line
    goes on straight across the gap (the gap's direction within max_turn degrees of both dashes); each end takes only its best
    partner, and only when that end is the partner's best too. Tick marks lie across the line through them and do not link.
    dashes: point arrays along each dash. Returns runs of at least three dashes as lists of oriented point arrays."""
    n = len(dashes)
    if n < 3:
        return []
    cos = np.cos(np.radians(max_turn)); best = {}
    for i, a in enumerate(dashes):
        for ea in (0, 1):
            pa = a[-1] if ea else a[0]; ha = _head(a, bool(ea), k=max(3, min(12, len(a) - 1))); cand = []
            for j, b in enumerate(dashes):
                if j == i:
                    continue
                for eb in (0, 1):
                    pb = b[-1] if eb else b[0]; d = float(np.hypot(*(pb - pa)))
                    lim = min(max(2.5 * max(len(a), len(b)), 3 * width + 6), 0.06 * diag)
                    if d == 0 or d > lim:
                        continue
                    st = (pb - pa) / d; hb = -_head(b, bool(eb), k=max(3, min(12, len(b) - 1)))
                    if ha @ st >= cos and st @ hb >= cos:
                        cand.append((d * (2 - ha @ st - st @ hb), j, eb))
            if cand:
                best[(i, ea)] = min(cand)[1:]
    link = {k: v for k, v in best.items() if best.get(v) == k}
    seen = set(); runs = []
    for i in range(n):
        if i in seen or ((i, 0) in link and (i, 1) in link):
            continue                                                            # start at a dash with a free end
        start_end = 0 if (i, 0) not in link else 1
        run = []; cur, free = i, start_end
        while cur is not None and cur not in seen:
            seen.add(cur); q = dashes[cur] if free == 0 else dashes[cur][::-1]; run.append(q)
            nxt = link.get((cur, 1 - free))
            cur, free = (nxt[0], nxt[1]) if nxt else (None, None)
        if len(run) >= 3:
            runs.append(run)
    return runs


def fills_to_edges(im, ink, width, edge=0.08):
    """(2026-11-29) shaded areas replaced by their edges: ink much thicker than a stroke (what an opening with a disc four times the
    figure's usual stroke width, and at least 7 px, leaves; with half that, bold curves in a figure of thin dashes were taken for
    fills and came out as two parallel edges) is a fill, and thinning a fill draws its middle (a normal curve's shaded bands became a triangle). Inside a fill only
    the places where the colour changes are kept: the fill's own edge (a curve drawn as the top of the shading), the lines drawn on
    it, and the borders between bands. Strokes outside fills are untouched."""
    d = max(7, int(4 * max(width, 1.5))) | 1                                  # a drawn line, even a bold one, does not survive this opening
    fill = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))) > 0
    if fill.sum() < 0.01 * ink.size:
        return ink
    f32 = np.asarray(im, np.float32)
    g = np.max([np.hypot(cv2.Sobel(f32[..., c], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f32[..., c], cv2.CV_32F, 0, 1, ksize=3)) for c in range(3)], axis=0) / 4.0
    zone = cv2.dilate(fill.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return (ink & ~zone) | (zone & (g > edge))


def split_corners(pts, k=6, max_turn=55.0, min_len=10):
    """(2026-11-29) a piece cut where it turns a corner: a curve that ends on a vertical boundary line or a dashed guide meets it in
    an L, not a fork, and the two would stay one piece the model cannot take apart. The heading over k points before and after each
    point is compared; where it turns more than max_turn degrees, the piece is cut (the sharpest point of each turn). A smooth curve
    turns a few degrees over k points even where it bends hard over its length."""
    q = np.asarray(pts, float)
    if len(q) < 2 * k + 3:
        return [q]
    a = q[k:-k] - q[:-2 * k]; b = q[2 * k:] - q[k:-k]
    na = np.hypot(a[:, 0], a[:, 1]); nb = np.hypot(b[:, 0], b[:, 1]); ok = (na > 0) & (nb > 0)
    cos = np.where(ok, (a * b).sum(1) / np.maximum(na * nb, 1e-9), 1.0)
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    cuts = []; i = 0
    while i < len(turn):
        if turn[i] > max_turn:
            j = i
            while j + 1 < len(turn) and turn[j + 1] > max_turn:
                j += 1
            cuts.append(k + i + int(np.argmax(turn[i:j + 1]))); i = j + 1
        else:
            i += 1
    out = []; start = 0
    for c in cuts:
        if c - start >= min_len:
            out.append(q[start:c - 1])
        start = c + 2
    if len(q) - start >= min_len:
        out.append(q[start:])
    return [o for o in out if len(o) >= 2] or [q]


def pieces(im, axes=(), max_n=60, near_fork=3):
    H, W = im.shape[:2]; ink = fill_pinholes(ink_of(im, axes)); diag = float(np.hypot(H, W))
    sk = K.thin(ink)
    dts = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)[sk] if sk.any() else np.array([1.0])
    width = 2.0 * float(np.median(dts))
    edged = fills_to_edges(im, ink, 2.0 * float(np.percentile(dts, 10)))       # the thin end: where fills are most of the ink the median is a fill
    if edged is not ink:                                                       # shading: its edges instead of its middle
        ink = fill_pinholes(edged); sk = K.thin(ink)
    G = K.prune(K.graph_of(sk), 6)
    # (2026-11-29) dashes: short skeleton pieces with no fork, joined into runs along their line (dash_runs); a run is one numbered
    # piece, so that a dashed curve or guide line is chosen like a drawn one. Dashes left out of runs are kept or dropped as before.
    dash_comps = [c for c in nx.connected_components(G) if 3 <= len(c) <= 0.08 * diag and all(G.degree(x) < 3 for x in c)]
    runs = dash_runs([np.array(_order(G, c), float) for c in dash_comps], diag, width)
    in_run = set()
    if runs:
        lookup = {}
        for c in dash_comps:
            for x in c:
                lookup[x] = id(c)
        for r in runs:
            for q in r:
                in_run.add(lookup.get((int(q[0][0]), int(q[0][1]))))
    forks = [n for n in G if G.degree(n) >= 3]; cut = set(forks)
    for f in forks:                                                             # the few pixels around a fork belong to no piece
        cut |= set(nx.single_source_shortest_path_length(G, f, cutoff=near_fork))
    R = G.copy(); R.remove_nodes_from(cut)
    min_len = max(10.0, 0.015 * diag); out = []
    run_nodes = set()
    for c in dash_comps:
        if id(c) in in_run:
            run_nodes |= c
    for comp in nx.connected_components(R):
        if len(comp) < min_len or comp & run_nodes:
            continue
        for q in split_corners(np.array(_order(R, comp), float), min_len=int(min_len)):
            out.append({'pts': q, 'len': float(len(q))})
    out = join_through(im, out, reach=4 * near_fork + 12)
    for r in runs:
        out.append({'pts': np.concatenate(r), 'len': float(sum(len(q) for q in r)), 'dashed': True, 'segs': r})
    out.sort(key=lambda p: -p['len']); out = out[:max_n]
    out.sort(key=lambda p: (p['pts'][:, 0].mean(), p['pts'][:, 1].mean()))       # numbers run left to right
    for k, p in enumerate(out, 1):
        p['id'] = k
    return out


CHOOSE_PROMPT = """The first picture is a figure from a lecture PDF. The second is the same figure, faded, with its drawn ink cut into numbered pieces: the ink was cut at every crossing and fork, and printed text and the two axes were taken out first, so one curve of the figure is usually several pieces.

A dashed or dotted line has already been joined into one piece where its dashes line up.

For each curve a reader would follow as one line (main curves, boundaries of a shaded region, guide or asymptote lines), list the numbers of the pieces that lie on it, in order along the curve. A piece belongs to at most one curve. Where two curves cross, follow each curve's own direction and smoothness through the crossing. Leave out pieces that are arrows, leader lines, tick marks, the frame of the plot, or bits of letters. A curve that has no piece (too pale to be cut out) is listed with an empty list.

Answer with JSON only:
{"curves": [{"name": "<short, e.g. y = cosh x>", "role": "main" | "boundary" | "guide", "pieces": [<numbers>]}], "unused": [<numbers>]}"""


def _on_ink(a, b, ink, share=0.7):
    """whether the straight step from a to b runs over drawn ink for most of its length (a crossing where many lines meet leaves a
    wide cut, but the ink is still there)"""
    if ink is None:
        return False
    n = max(int(np.hypot(*(b - a))), 2); t = np.linspace(0, 1, n)[:, None]; q = (a + (b - a) * t).round().astype(int)
    H, W = ink.shape; q[:, 0] = q[:, 0].clip(0, W - 1); q[:, 1] = q[:, 1].clip(0, H - 1)
    near = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(near[q[:, 1], q[:, 0]].mean()) >= share


def _smooth(path_end, nxt, max_turn=25.0):
    """whether the step from the end of a path to the start of the next piece carries on in the direction of both (a curve that
    goes straight through a crossing); a jump in a curve turns sharply at the step"""
    def heading(q, at_end):
        q = q[-12:] if at_end else q[:12]
        v = (q[-1] - q[0]) if len(q) >= 2 else np.zeros(2)
        return v / (np.hypot(*v) or 1.0)
    step = nxt[0] - path_end[-1]; n = np.hypot(*step)
    if n == 0:
        return True
    step = step / n; a, b = heading(path_end, True), heading(nxt, False)
    cos = np.cos(np.radians(max_turn))
    return float(a @ step) >= cos and float(step @ b) >= cos


RECHOOSE_PROMPT = """You chose numbered pieces for the curves of a figure from a lecture PDF, and a checker compared the curves drawn from your choice with the figure. The first picture is the figure, the second the numbered pieces, the third the curves drawn from your choice (yellow over the figure).

Your choice was:
%s

The checker wrote, curve by curve (covers: how much of the printed curve the drawn one follows; strays: whether it leaves the curve; note: where):
%s

Choose again with the same numbers. Add the pieces that were left out where a curve was drawn short or missed its start or end (small pieces near forks, the ends of dashed parts), and take out pieces that made a curve run onto something else (a boundary line, a guide, a label, another curve). Keep what the checker found right.

Answer with JSON only, in the same form as before:
{"curves": [{"name": "<short>", "role": "main" | "boundary" | "guide", "pieces": [<numbers>]}], "unused": [<numbers>]}"""


FORMULA_CHOOSE_PROMPT = """The first picture is a figure from a lecture PDF. The second is the same figure, faded, with its drawn ink cut into numbered pieces: the ink was cut at every crossing and fork, printed text and the two axes were taken out first, and a dashed line whose dashes line up is one piece.

The figure was described with these curves:
%s

For each curve id above, list the numbers of the pieces that lie on that printed curve (several pieces when it is cut at crossings). Where two curves cross, follow each curve's own direction and smoothness through the crossing. A piece belongs to at most one curve. A curve that is not drawn, or has no piece, gets an empty list.

Answer with JSON only: {"curves": {"<id>": [<numbers>], ...}}"""


def curve_fields(ps, choice, ink, width=5):
    """(2026-11-29) per curve id, the distance to the ink of its chosen pieces (the pieces drawn back on the drawn ink): what each
    formula is fitted against (replot.Fields). Curves without a valid piece are left out and use the whole picture."""
    by = {p['id']: p for p in ps}; H, W = ink.shape; out = {}
    for cid, ids in ((choice or {}).get('curves') or {}).items():
        m = np.zeros((H, W), np.uint8)
        for j in ids if isinstance(ids, list) else []:
            if isinstance(j, int) and j in by:
                for seg in by[j].get('segs') or [by[j]['pts']]:
                    cv2.polylines(m, [np.asarray(seg).round().astype(np.int32).reshape(-1, 1, 2)], False, 1, width)
        own = (m > 0) & ink
        if own.sum() >= 10:
            out[str(cid)] = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
    return out


def chain(chosen, max_gap, ink=None):
    """the chosen pieces of one curve joined into paths: from the piece with the end farthest from all the others, the piece whose
    nearer end is closest to the path's end is added next (turned round if needed), across the gaps the cuts left at forks,
    crossings and the erased axes; a gap wider than max_gap starts a new path unless the ink runs across it or the curve carries
    straight on across it (no sharp turn at either end, up to four times max_gap)"""
    left = [np.asarray(p['pts'], float) for p in chosen if len(p['pts']) >= 2]
    if not left:
        return []
    ends = lambda q: (q[0], q[-1])

    def lonely(k):
        others = [e for j, q in enumerate(left) if j != k for e in ends(q)]
        if not others:
            return (0.0, 0)
        d0 = min(np.hypot(*(left[k][0] - e)) for e in others); d1 = min(np.hypot(*(left[k][-1] - e)) for e in others)
        return (d0, 0) if d0 >= d1 else (d1, 1)
    k0 = max(range(len(left)), key=lambda k: lonely(k)[0]); cur = left.pop(k0); paths = []
    others = [e for q in left for e in ends(q)]                               # start at its end that is farther from the rest
    if others and min(np.hypot(*(cur[0] - e)) for e in others) < min(np.hypot(*(cur[-1] - e)) for e in others):
        cur = cur[::-1]
    path = [cur]
    while left:
        tip = path[-1][-1]
        best = min(range(len(left)), key=lambda j: min(np.hypot(*(tip - left[j][0])), np.hypot(*(tip - left[j][-1]))))
        q = left.pop(best)
        if np.hypot(*(tip - q[-1])) < np.hypot(*(tip - q[0])):
            q = q[::-1]
        far = np.hypot(*(tip - q[0])) > max_gap
        if far and not _on_ink(tip, q[0], ink) and not (np.hypot(*(tip - q[0])) <= 4 * max_gap and _smooth(path[-1], q)):
            paths.append(np.concatenate(path)); path = [q]
        else:
            path.append(q)
    paths.append(np.concatenate(path))
    return paths


def extend_end(path, ink, max_len, k=8, max_turn=30.0, max_total=35.0):
    """(2026-11-29) a curve's end carried on along its ink: the pieces leave out the few pixels round a fork and the bits shorter than
    the minimum piece, so a chosen curve stops a little short of where it is drawn (a curve reaching a guide line, the end of a
    dashed curve). From the end, one pixel at a time in the direction the curve was going (turning at most max_turn degrees per
    step towards the ink), while there is ink, for at most max_len pixels, and never more than max_total degrees off the direction it
    had at the end (it climbed a dashed boundary it met at a right angle, 2026-11-29)."""
    if ink is None or len(path) < 3:
        return path
    H, W = ink.shape; q = [np.asarray(p, float) for p in path]
    h = q[-1] - q[-min(k, len(q))]; n = np.hypot(*h)
    if n == 0:
        return path
    h = h / n; h0 = h.copy(); p = q[-1].copy(); added = []
    for _ in range(int(max_len)):
        best = None
        for t in np.radians(np.linspace(-max_turn, max_turn, 7)):
            d = np.array([h[0] * np.cos(t) - h[1] * np.sin(t), h[0] * np.sin(t) + h[1] * np.cos(t)])
            x, y = (p + 1.5 * d).round().astype(int)
            if 0 <= x < W and 0 <= y < H and ink[y, x]:
                if best is None or abs(t) < abs(best[0]):
                    best = (t, d)
        if best is None:
            break
        nh = 0.7 * h + 0.3 * best[1]; nh = nh / (np.hypot(*nh) or 1.0)
        if float(nh @ h0) < np.cos(np.radians(max_total)):                      # turned onto another line (a dashed boundary met at an angle)
            break
        p = p + best[1]; h = nh; added.append(p.copy())
    return np.concatenate([np.asarray(path, float), np.array(added)]) if added else path


def to_graph(ps, answer, base, H, W, ink=None):
    """the model's choice as a tracer result ({axes, box, curves, notes}, the axes and box of the given tracer result): main curves
    (boundaries when no curve is called main), each chosen set of pieces chained into its path(s)"""
    by = {p['id']: p for p in ps}; cs = [c for c in (answer or {}).get('curves') or [] if isinstance(c, dict)]
    pick = [c for c in cs if c.get('role') == 'main'] or [c for c in cs if c.get('role') == 'boundary']
    gap = max(20.0, 0.05 * np.hypot(H, W)); curves = []
    for n, c in enumerate(pick, 1):
        chosen = [by[j] for j in c.get('pieces') or [] if isinstance(j, int) and j in by]
        for k, path in enumerate(chain(chosen, gap, ink)):
            reach = max(10.0, 0.015 * np.hypot(H, W)) + 8                       # what the minimum piece and the fork cut can leave out
            path = extend_end(extend_end(np.asarray(path, float), ink, reach)[::-1], ink, reach)[::-1]
            curves.append({'id': 'C%d' % n + ('' if k == 0 else '.%d' % k), 'path': [[float(x), float(y)] for x, y in path], 'colour': 'ink',
                           'width': 2.0, 'pieces': len(chosen), 'name': c.get('name')})
    g = {k: base[k] for k in ('axes', 'box') if k in (base or {})}
    g['curves'] = curves; g['notes'] = ['%d numbered pieces; the model chose %s' % (len(ps), [(c.get('name'), c.get('pieces')) for c in pick])]
    return g


PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 160, 160), (240, 50, 230), (128, 128, 0),
           (0, 0, 128), (170, 110, 40), (128, 0, 0), (0, 128, 128)]


def draw(im, ps, path, scale=None):
    """the figure faded, each piece in its own colour, its number in a white box beside its middle"""
    H, W = im.shape[:2]; s = scale or max(1.0, 1100.0 / max(H, W))
    base = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    base = (255 - (255 - base) * 0.35).astype(np.uint8); base = cv2.resize(base, (int(W * s), int(H * s)), interpolation=cv2.INTER_CUBIC)
    for p in ps:
        col = PALETTE[(p['id'] - 1) % len(PALETTE)]
        for seg in p.get('segs') or [p['pts']]:                                 # a dashed run is drawn dash by dash
            q = (np.asarray(seg) * s).round().astype(np.int32); cv2.polylines(base, [q.reshape(-1, 1, 2)], False, col, 3)
    for p in ps:
        col = PALETTE[(p['id'] - 1) % len(PALETTE)]; m = p['pts'][len(p['pts']) // 2] * s
        txt = str(p['id']); (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        x, y = int(m[0]) + 6, int(m[1]) - 6
        cv2.rectangle(base, (x - 2, y - th - 3), (x + tw + 2, y + 3), (255, 255, 255), -1); cv2.rectangle(base, (x - 2, y - th - 3), (x + tw + 2, y + 3), col, 1)
        cv2.putText(base, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    ok, b = cv2.imencode('.png', base[..., ::-1]); b.tofile(path)
    return path
