# Printed text in a figure picture, found and read by a learned OCR (2026-11-29): RapidOCR (Apache-2.0) running PaddleOCR's
# PP-OCRv6 small detection and recognition models (Apache-2.0) through onnxruntime on the CPU. The models ship inside the rapidocr
# package and are named here by path, so nothing is fetched at run time; the text-direction model is not used (tick labels and
# figure labels are upright).
# What it is for: where the words and numbers are, so that code can measure with them (an axis's scale and origin from two tick
# labels the model read; ink that is a label rather than a wire or a sample). It does not decide what a figure is.
#   read(image) -> [{'text', 'box': [x0, y0, x1, y1], 'score'}]   (pixels of the image given)
import os, threading
import numpy as np

_ENGINE = None; _LOCK = threading.Lock()


def engine():
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            import rapidocr
            from rapidocr import RapidOCR
            m = os.path.join(os.path.dirname(rapidocr.__file__), 'models')
            _ENGINE = RapidOCR(params={'Global.use_cls': False, 'Global.log_level': 'error',
                                       'Det.model_path': os.path.join(m, 'PP-OCRv6_det_small.onnx'),
                                       'Rec.model_path': os.path.join(m, 'PP-OCRv6_rec_small.onnx')})
        return _ENGINE


def read(im, min_score=0.5):
    """im: an RGB picture (float 0..1 or uint8). Returns the text lines found, each with its axis-aligned box"""
    a = np.asarray(im)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    bgr = np.ascontiguousarray(a[..., :3][..., ::-1])
    r = engine()(bgr)
    out = []
    if r is None or getattr(r, 'boxes', None) is None:
        return out
    for box, txt, sc in zip(r.boxes, r.txts, r.scores):
        if sc is None or sc < min_score or not str(txt).strip():
            continue
        b = np.asarray(box, float)
        out.append({'text': str(txt).strip(), 'box': [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 0].max()), float(b[:, 1].max())], 'score': float(sc)})
    return out


def read_both(im, min_score=0.5):
    """read() on the picture and on the picture turned a quarter turn (text written up the page, as R and matplotlib print the
    y tick labels), the turned words mapped back to the picture's pixels with 'turned': True"""
    a = np.asarray(im); H = a.shape[0]
    words = read(a, min_score)
    t = np.ascontiguousarray(np.rot90(a, k=-1))                                # clockwise: text that ran upward now runs left to right
    turned = []
    for w in read(t, min_score):
        x0, y0, x1, y1 = w['box']                                              # in the turned picture (x', y') = (H - 1 - y, x)
        turned.append(dict(w, box=[y0, H - 1 - x1, y1, H - 1 - x0], turned=True))
    # a turned label read whole ("0.4") and the same ink read upright as single characters ("4", "0"): the pieces go
    # a turned word is kept only where the upright pass read that ink as two or more single characters (text that runs upward); the
    # turned reading of upright text is noise ("60" read turned as "09") and goes
    inside = lambda b, c: b[0] >= c[0] - 2 and b[1] >= c[1] - 2 and b[2] <= c[2] + 2 and b[3] <= c[3] + 2
    keep, drop = [], set()
    for t_ in turned:
        singles = [k for k, w in enumerate(words) if len(w['text']) == 1 and inside(w['box'], t_['box'])]
        if len(singles) >= 2 and len(t_['text']) >= 2:
            keep.append(t_); drop.update(singles)
    return [w for k, w in enumerate(words) if k not in drop] + keep


_WORDS = {}


def words_of(im):
    """read_both(im), kept for the picture so that the axis labels, the formula fit and the tracer read it once"""
    import hashlib
    a = np.ascontiguousarray(np.asarray(im)); k = (a.shape, str(a.dtype), hashlib.md5(a.tobytes()).hexdigest())
    with _LOCK:
        hit = _WORDS.get(k)
    if hit is None:
        hit = read_both(a)
        with _LOCK:
            if len(_WORDS) > 64:
                _WORDS.clear()
            _WORDS[k] = hit
    return hit


def text_ink(ink, words, share=0.6, pad=2):
    """(2026-11-29) the ink that is printed text: each 8-connected piece of ink most of whose pixels lie inside a box the OCR read as
    text. A curve that runs through or past a label keeps its ink, since most of the curve lies outside the box; a letter touching
    a curve is part of the curve's piece and stays too. ink: bool picture; words: read()/read_both() output."""
    from scipy import ndimage
    ink = np.asarray(ink, bool); H, W = ink.shape; box = np.zeros((H, W), bool)
    for w in words:
        x0, y0, x1, y1 = w['box']
        box[max(int(y0) - pad, 0):min(int(np.ceil(y1)) + pad + 1, H), max(int(x0) - pad, 0):min(int(np.ceil(x1)) + pad + 1, W)] = True
    lab, n = ndimage.label(ink, np.ones((3, 3), int))
    if not n or not box.any():
        return np.zeros_like(ink)
    tot = np.bincount(lab.ravel(), minlength=n + 1); inn = np.bincount(lab[box].ravel(), minlength=n + 1)
    is_text = inn >= share * np.maximum(tot, 1); is_text[0] = False
    return is_text[lab]


def text_ink_of(im, ink):
    """text_ink with the picture's own words; nothing when the OCR cannot run"""
    try:
        return text_ink(ink, words_of(im))
    except Exception:
        return np.zeros(np.asarray(ink).shape, bool)


def number(text):
    """the value of a tick label, or None: 3, -2, 0.5, 1e-3, a true minus sign, pi and its multiples and fractions (pi/2, 2pi, -pi)"""
    import re
    s = str(text).strip().replace('−', '-').replace('–', '-').replace(' ', '').replace(',', '')
    s = s.replace('π', 'pi').replace('Π', 'pi')
    m = re.fullmatch(r'([+-]?)(\d*\.?\d*)?pi(?:/(\d+(?:\.\d+)?))?', s)
    if m and (m.group(2) or '') not in ('.',):
        k = float(m.group(2)) if m.group(2) else 1.0
        v = k * np.pi / (float(m.group(3)) if m.group(3) else 1.0)
        return -v if m.group(1) == '-' else v
    try:
        return float(s) if re.fullmatch(r'[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?', s) else None
    except ValueError:
        return None


def axis_scale(words, axis, line, other, W, H):
    """(2026-11-29) an axis's pixels per unit and the pixel of its value 0, from its printed tick labels: the numbers in a row under
    the x axis (or in a column left of the y axis), fitted as pixel = zero + scale * value. Labels that disagree with the others (a
    0 printed twice, a stray digit) are left out: the line through the most labels within a tolerance is kept. Returns
    {'scale', 'zero', 'n', 'resid'} or None when fewer than two labels agree.
    axis 'x' or 'y'; line: the axis line's candidate {'pos', 'a', 'b'}; other: the other axis's line (its labels are excluded)."""
    pts = []
    for w in words:
        v = number(w['text'])
        if v is None:
            continue
        x0, y0, x1, y1 = w['box']; h = max(y1 - y0, x1 - x0) if w.get('turned') else (y1 - y0); cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        if axis == 'x':
            near = -0.4 * h <= y0 - line['pos'] <= 2.5 * h and line['a'] - 2 * h <= cx <= line['b'] + 2 * h and not w.get('turned')
            if near:
                pts.append((v, cx, h))
        else:
            near = -0.4 * h <= line['pos'] - x1 <= 3.0 * h and line['a'] - 2 * h <= cy <= line['b'] + 2 * h
            if near:
                pts.append((v, cy, h))
    if len(pts) < 2:
        return None
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (v1, p1, h1), (v2, p2, _) = pts[i], pts[j]
            if v1 == v2 or p1 == p2:
                continue
            s = (p2 - p1) / (v2 - v1); z = p1 - s * v1; tol = max(2.0, 0.35 * h1)
            inl = [(v, p, hh) for v, p, hh in pts if abs(z + s * v - p) <= tol]
            if best is None or len(inl) > len(best):
                best = inl
    if not best or len(best) < 2:
        return None
    vs = np.array([v for v, _, _ in best]); ps = np.array([p for _, p, _ in best]); s, z = np.polyfit(vs, ps, 1)
    if axis == 'x' and s <= 0 or axis == 'y' and s >= 0:                       # values grow to the right and upward on a plain axis
        return None
    return {'scale': float(abs(s)), 'zero': float(z), 'n': int(len(best)), 'resid': float(np.abs(z + s * vs - ps).max()),
            'h': float(np.median([hh for _, _, hh in best]))}                 # the labels' height: a unit for 'near'
