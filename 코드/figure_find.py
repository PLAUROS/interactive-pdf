# Figure finding on a page (2026-11-28): a scanned textbook page is one picture, so the PDF names no picture boxes (page_boxes in the
# demo service finds nothing). The model looks at the page and says where each figure is, roughly, with its caption number and kind;
# the code only measures: each box is widened a little and then trimmed to the ink inside it, so a loose box still ends on the drawing.
import io, json, os
import numpy as np
import pymupdf
from PIL import Image
import pipeline2 as P2

FIND_PROMPT = '''The image is one page of a textbook or of lecture notes. List every figure on the page: graphs, plots, diagrams, drawings of solids or devices, field pictures, circuit schematics, photographs. Do not list tables of text, equations or blocks of text.

Return only this JSON:
{"figures": [{"box": [x0, y0, x1, y1], "caption": "the figure number as printed, e.g. 그림 6.8 or Figure 3.2, or null", "kind": "one of function_plot, measured_plot, region_2d, solid_3d, diagram_3d, field_plot, band_diagram, circuit, device_cross_section, block_diagram, photo, other", "panels": 1, "equations_in_figure": true}]}

Rules:
- "box": in thousandths of the page width (x) and height (y), from the top left corner. It covers the drawing with its axis labels and printed labels, but not the caption line under it and not the body text around it.
- One entry per figure as numbered on the page; "panels" counts separate plots inside one figure, as (a), (b).
- "equations_in_figure": true if an equation or a formula is printed inside the drawing itself.
- An empty list if the page has no figure.'''


def page_png(page, path, long_side=1200):
    s = long_side / max(page.rect.width, page.rect.height)
    page.get_pixmap(matrix=pymupdf.Matrix(s, s)).save(path); return path


def trim(page, box, pad=0.008, scale=2.0):
    """the model's box (thousandths) as PDF points, widened by pad on each side and trimmed to the ink inside it"""
    W, H = page.rect.width, page.rect.height
    x0, y0, x1, y1 = [float(v) / 1000.0 for v in box]
    x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
    r = pymupdf.Rect(max(0, (x0 - pad) * W), max(0, (y0 - pad) * H), min(W, (x1 + pad) * W), min(H, (y1 + pad) * H))
    pm = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=r)
    a = np.asarray(Image.frombytes('RGB', (pm.width, pm.height), pm.samples)).astype(float) / 255
    ink = a.mean(axis=2) < 0.85
    rows, cols = np.nonzero(ink.sum(axis=1) >= 2)[0], np.nonzero(ink.sum(axis=0) >= 2)[0]
    if not len(rows) or not len(cols):
        return [round(v, 1) for v in (r.x0, r.y0, r.x1, r.y1)]
    m = 3                                                                        # a few points of white around the drawing
    return [round(max(0, r.x0 + cols[0] / scale - m), 1), round(max(0, r.y0 + rows[0] / scale - m), 1),
            round(min(W, r.x0 + (cols[-1] + 1) / scale + m), 1), round(min(H, r.y0 + (rows[-1] + 1) / scale + m), 1)]


def find(key, page, out, name):
    """the figures on one page: [{'rect': PDF points, 'box', 'caption', 'kind', 'panels', 'equations_in_figure'}], and the call record"""
    p = page_png(page, os.path.join(out, name + '_findpage.png'))
    a = P2.call(key, [p], FIND_PROMPT, 'low', 1500)
    figs = []
    for f in ((a['answer'] or {}).get('figures') or []):
        if not isinstance(f, dict) or not isinstance(f.get('box'), list) or len(f['box']) != 4:
            continue
        try:
            rect = trim(page, f['box'])
        except Exception:
            continue
        if rect[2] - rect[0] >= 40 and rect[3] - rect[1] >= 30:
            figs.append(dict(f, rect=rect))
    return figs, a
