# Circuit route (2026-11-28): a circuit figure (analog, logic gates, or a block diagram such as a processor datapath) becomes a
# checked netlist and an interactive view on the page. Built on the research in 설계/통합설계/research_notes/회로 인식과 상호작용:
#   circuit_cv.read    the code measures: wires, nets (joined at T/L joints and dotted crossings), part candidates, terminals
#   reading call       the model judges: what each numbered part is, its value, its terminal order; parts the code missed
#   netlist            parts x nets, checked for sense (two-terminal parts on two different nets, a ground, no floating part)
#   solve              analog: modified nodal analysis (numpy here for the check, the same algorithm in the page); logic: 0/1
#   check              the netlist drawn back over the picture, judged in a fresh call; values printed on the page compared
import io, os
import numpy as np
import pymupdf
from scipy import ndimage
from PIL import Image

SCALE = 2.5                                                                     # pixels per PDF point, as the rest of the service


def src_name(pdf):
    """the document's own name for a view's source line: the service keeps every upload as doc.pdf with meta.json beside it, so the
    file name read "doc" (2026-11-29)"""
    import json
    m = os.path.join(os.path.dirname(os.path.abspath(pdf)), 'meta.json')
    try:
        return json.load(io.open(m, encoding='utf-8'))['name']
    except Exception:
        return os.path.basename(pdf)


def cut(pdf, page_no, rect, out, name, scale=SCALE):
    """the figure as shown (fig) and, when the circuit is a picture with pen marks drawn over it as PDF vectors (a lecturer's red
    circles and lines, typed notes), the same figure without them (fig_clean) for the wire tracing. Where the circuit itself is
    vector line art (most textbooks) nothing is removed. Returns (shown path, path for tracing, what was removed)."""
    doc = pymupdf.open(pdf); page = doc[page_no - 1]; r = pymupdf.Rect(*rect)
    long_ = max(r.width, r.height)                                              # a small figure is drawn larger: at 2.5 px per point a
    if long_ * scale < 900:                                                     # 111 pt gate figure was 277 px and its input wires were
        scale = min(8.0, 900.0 / max(long_, 1.0))                               # shorter than the shortest wire tracing keeps (2026-11-29)
    shown = os.path.join(out, name + '.png'); page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=r).save(shown)
    cover = 0.0
    for im in page.get_images():
        for ir in page.get_image_rects(im[0]):
            cover += (ir & r).get_area()
    over = [d for d in page.get_drawings() if d['rect'].intersects(r)]
    if cover < 0.8 * r.get_area() or not over:
        return shown, shown, None
    page.add_redact_annot(r, fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED, text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    clean = os.path.join(out, name + '_clean.png'); page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=r).save(clean)
    # the vectors may be the circuit itself, drawn over a scanned page or a background picture (2026-11-29, a homework PDF whose
    # gates were vector strokes: the cleaned figure was blank). Measured: if taking the vectors away takes most of the ink with
    # it, they were the figure, and the figure is traced as shown.
    import cvkit as K, circuit_cv as CC
    a_, b_ = int(CC.ink_of(K.load(shown)).sum()), int(CC.ink_of(K.load(clean)).sum())
    if a_ and b_ < 0.3 * a_:
        return shown, shown, None
    return shown, clean, '%d vector marks drawn over the picture' % len(over)


def page_html(items):
    import json as _json
    here = os.path.dirname(os.path.abspath(__file__))
    tpl = open(os.path.join(here, 'circuit_template.html'), encoding='utf-8').read()
    import ui
    return ui.inline(tpl).replace('__DATA__', ui.data({'figs': items}))


BODY = ('and', 'or', 'not', 'nand', 'nor', 'xor', 'xnor', 'buffer', 'flipflop', 'mux', 'block')


def bodies(im, R, A):
    """the closed body of every gate or block the model named: the empty inside of its outline, found around its numbered box. Its
    straight edges (the flat back of an AND, a block's frame) read as wire on the first pass and joined every input together
    (2026-11-28, a 4:1 multiplexer read as one net); cutting the body out lets each wire end at the part as a terminal of its own."""
    import circuit_cv as CC
    ink = CC.ink_of(im); H, W = ink.shape; t = R['stroke']; box = {p['tag']: p['box'] for p in R['parts']}; out = {}
    for p in A.get('parts') or []:
        if p.get('type') not in BODY or p.get('tag') not in box:
            continue
        x0, y0, x1, y1 = box[p['tag']]; w, h = x1 - x0, y1 - y0
        m = 2.5 * max(w, h)                                                      # the numbered box may hold only the curved part of a gate:
        X0, Y0, X1, Y1 = max(0, int(x0 - m)), max(0, int(y0 - m)), min(W, int(x1 + m)), min(H, int(y1 + m))   # its flat back lies further out
        sub = ink[Y0:Y1, X0:X1]
        holes = ndimage.binary_fill_holes(sub) & ~sub
        lab, n = ndimage.label(holes); pick = []
        for k, sl in enumerate(ndimage.find_objects(lab), 1):
            hx0, hy0, hx1, hy1 = sl[1].start + X0, sl[0].start + Y0, sl[1].stop + X0, sl[0].stop + Y0
            area = (lab[sl] == k).sum()
            inbox = (lab[max(0, y0 - Y0):max(0, y1 + 1 - Y0), max(0, x0 - X0):max(0, x1 + 1 - X0)] == k).sum()
            if area > 4 * t * t and inbox >= 0.25 * area:                       # the inside of this part, not a space between wires
                pick.append((hx0, hy0, hx1, hy1))
        if pick:
            out[p['tag']] = (min(q[0] for q in pick) - 2 * t, min(q[1] for q in pick) - 2 * t, max(q[2] for q in pick) + 2 * t, max(q[3] for q in pick) + 2 * t)
    return out


