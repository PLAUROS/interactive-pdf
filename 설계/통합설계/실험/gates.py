# The new check values of the integration design (LLM_CV_통합설계_2판.md, S5), computed from a CV result alone (no model):
#   residual   share of the ink inside the plot region, text left out, that the found axes, curves, guide lines and ticks do not explain
#   leftover   the longest unexplained ink piece, as a share of the plot region's diagonal (a missed curve leaves a long piece)
#   extent     width covered by the traced curves / width of the ink in the plot region that is not axis or text
#   n_cv       curve count estimated without the tracer: vertical ink runs per column, the 85th percentile over the columns
# "Text" here is a crude size rule (small connected pieces), so dashes of a dashed curve also count as text: stated in the report.
# The picture is the normalised picture the CV worked on, so pixel positions agree with the CV result.
import numpy as np
import cv2
from scipy import ndimage

GLYPH = 34          # a connected ink piece no wider and no taller than this (pixels of the normalised picture) is taken as text or a marker


def load(path):
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return a[..., ::-1].astype(np.float32) / 255.0


def ink_mask(im):
    mx, mn = im.max(axis=2), im.min(axis=2)
    return (im.mean(axis=2) < 0.62) | (((mx - mn) > 0.32) & (mx > 0.35))


def text_mask(ink):
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = np.zeros_like(ink)
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl[0].stop - sl[0].start <= GLYPH and sl[1].stop - sl[1].start <= GLYPH:
            out[sl] |= lab[sl] == k
    return out


def _poly(mask, pts, t):
    p = np.round(np.asarray(pts, float)).astype(np.int32).reshape(-1, 1, 2)
    if len(p) >= 2:
        cv2.polylines(mask, [p], False, 1, int(t))


def box_of(g, shape):
    a = g['axes']; H, W = shape[:2]
    if 'box' in g:
        x0, y0, x1, y1 = g['box']
    else:                                                                   # the short form kept in *_cv.json
        ys = [p[1] for c in g['curves'] for p in c['path']] or [a['xaxis_y']]
        x0, y0, x1, y1 = a['yaxis_x'], a['y_top'], a['x_end'], max(a['xaxis_y'], max(ys))
    pad = 6
    return max(int(x0) - pad, 0), max(int(y0) - pad, 0), min(int(x1) + pad, W - 1), min(int(y1) + pad, H - 1)


def measure(im, g, main_ids=None, whole=False):
    """g: one graph of a CV result ({axes, curves, extra, v_dashed, h_dashed, ticks, points}); main_ids: ids of the curves counted as main"""
    H, W = im.shape[:2]; a = g['axes']
    ink = ink_mask(im); text = text_mask(ink)
    x0, y0, x1, y1 = box_of(g, im.shape)
    if whole:                                                               # the whole picture (the panel the user picked), not the box the CV chose itself
        x0, y0, x1, y1 = 0, 0, W - 1, H - 1
    region = np.zeros((H, W), bool); region[y0:y1 + 1, x0:x1 + 1] = True
    curves = [c for c in g['curves'] if main_ids is None or c['id'] in main_ids]
    wid = float(np.median([c.get('width', 3) for c in g['curves']])) if g['curves'] else 3.0
    t = int(max(7, 3 * wid))
    axes = np.zeros((H, W), np.uint8)
    _poly(axes, [(a['yaxis_x'], a['y_top']), (a['yaxis_x'], a.get('y_bottom', y1))], t)
    _poly(axes, [(a.get('x_start', x0), a['xaxis_y']), (a['x_end'], a['xaxis_y'])], t)
    expl = axes.copy()
    for c in list(g['curves']) + list(g.get('extra', [])):
        _poly(expl, c['path'], t)
    for v in g.get('v_dashed', []):
        _poly(expl, [(v['x'], v['y0']), (v['x'], v['y1'])], t)
    for h in g.get('h_dashed', []):
        _poly(expl, [(h['x0'], h['y']), (h['x1'], h['y'])], t)
    for k in g.get('ticks', []):
        _poly(expl, [(k['x'], a['xaxis_y'] - 10), (k['x'], a['xaxis_y'] + 10)], t)
    for p in g.get('points', []):
        cv2.circle(expl, (int(p['x']), int(p['y'])), t, 1, -1)
    body = ink & ~text & region
    left = body & ~(expl > 0)
    residual = float(left.sum()) / max(int(body.sum()), 1)
    lab, n = ndimage.label(left, np.ones((3, 3))); longest = 0.0
    for sl in ndimage.find_objects(lab):
        longest = max(longest, float(np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)))
    diag = float(np.hypot(x1 - x0, y1 - y0))
    free = body & ~(axes > 0)                                               # ink that is not axis and not text
    cols = np.flatnonzero(free.any(axis=0))
    ink_w = float(cols.max() - cols.min()) if len(cols) else 0.0
    xs = [p[0] for c in curves for p in c['path']]
    cur_w = float(max(xs) - min(xs)) if xs else 0.0
    runs = []
    for x in cols:
        col = free[:, x].astype(np.int8)
        runs.append(int((np.diff(np.concatenate([[0], col])) == 1).sum()))
    n_cv = int(np.percentile(runs, 85)) if runs else 0
    axis_w = float(a['x_end'] - a.get('x_start', a['yaxis_x']))
    return {'residual': round(residual, 3), 'leftover': round(longest / max(diag, 1), 3), 'extent': round(cur_w / max(ink_w, 1), 3),
            'axis_share': round(cur_w / max(axis_w, 1), 3), 'n_cv': n_cv, 'n_traced': len(curves), 'ink_px': int(body.sum())}


def overlay(im, g, path, main_ids=None):
    """the traced curves drawn over the picture in two tones (yellow under black) so the extent shows on any ink colour; axes in cyan"""
    from PIL import Image, ImageDraw
    P = Image.fromarray((im * 255).astype(np.uint8)).convert('RGB'); d = ImageDraw.Draw(P); a = g['axes']
    x0, y0, x1, y1 = box_of(g, im.shape)
    d.line([(a['yaxis_x'], a['y_top']), (a['yaxis_x'], a.get('y_bottom', y1))], fill=(0, 200, 230), width=3)
    d.line([(a.get('x_start', x0), a['xaxis_y']), (a['x_end'], a['xaxis_y'])], fill=(0, 200, 230), width=3)
    for c in g['curves']:
        if main_ids is not None and c['id'] not in main_ids:
            continue
        pts = [tuple(p) for p in c['path']]
        if len(pts) >= 2:
            d.line(pts, fill=(255, 235, 0), width=9); d.line(pts, fill=(0, 0, 0), width=3)
            for q in (pts[0], pts[-1]):                                     # both ends marked
                d.ellipse([q[0] - 9, q[1] - 9, q[0] + 9, q[1] + 9], outline=(230, 0, 160), width=4)
    P.save(path)
