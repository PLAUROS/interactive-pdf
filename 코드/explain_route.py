# The base layer for every figure (2026-11-28): explore and step through. Grounded in research_notes/그림 상호작용 아이디어
# (Connecting the Dots 2026: figure elements linked to the sentences that explain them, unsupported links deleted, quiz scores
# higher with N=18; signaling and spatial contiguity g = 0.53 / 0.63; segmenting). The same split as the other routes:
#   the model judges   which elements a student should understand, in the order the page explains them, with the sentence that
#                      supports each (copied from the page) and a rough box
#   the code measures  each box is snapped to the ink it covers; a label printed as PDF text is found exactly; each quote is looked
#                      up in the page's text layer and its place on the page kept, so the page itself can light up
#   a fresh call checks the numbered boxes and explanations against the figure and the page; wrong elements are dropped
import base64, io, json, os, re
import numpy as np
import pymupdf
from PIL import Image

READ_PROMPT = '''The first image is a figure cut from a lecture or textbook page. The second image is the whole page.

List the elements of the figure a student should understand: labelled lines and curves, regions, parts, arrows, points, axes that matter. Return only this JSON:
{
 "summary": "one or two sentences in Korean: what the figure shows, as the page explains it",
 "elements": [
  {"id": "E1", "name": "a short Korean name, e.g. 페르미 준위 E_F",
   "printed_label": "the label exactly as printed in the figure next to this element, or null",
   "box": [x0, y0, x1, y1],
   "explain": "one or two sentences in Korean, saying what the page says about this element",
   "quote": "the sentence of the page that says it, copied exactly as printed, or null if the page does not explain it",
   "step": 1}
 ]
}

Rules:
- "box": in thousandths of the FIRST image's width (x) and height (y), from its top left; it covers the element itself (the line, the region, the part), not its label unless the element is only a label.
- "step": the order in which the page explains the elements (1, 2, ...); null for an element the page does not explain.
- At most 10 elements, the ones the page talks about first. Do not add knowledge the page does not give: when the page says nothing about an element, keep "explain" to what the figure itself shows and set "quote" to null.
- Write "explain" in Korean even when the page is in English.
- Write symbols as a textbook sets them, marking subscripts and superscripts: V_{CC}, C_{pk}, g_m, r_π, v_{be}, x^2, e^{-t/τ} (in "name" and "explain"; "quote" stays exactly as printed).'''

CHECK_PROMPT = '''The first image is a figure cut from a page. The second image is the same figure with numbered boxes (E1, E2, ...) drawn by a program. The third image is the whole page. The list below gives, for each box, the name and the explanation the program will show to students when they point at it.

%s

For each box, check that it marks the element named (not a neighbour, not empty paper) and that the explanation is true to the figure and to the page. Return only this JSON:
{"wrong": [{"id": "E3", "problem": "the box marks the conduction band edge, not the Fermi level"}], "note": "one short phrase"}
An empty "wrong" list means every box and explanation is right.'''


def read_call(key, fig_png, page_png):
    import pipeline2 as P2
    return P2.call(key, [fig_png, page_png], READ_PROMPT, 'medium', 5000)


def snap(ink, box, W, H):
    """the model's rough box (thousandths) snapped to the ink it covers: the ink groups lying mostly inside the box, widened by 10%.
    Model coordinates are rough (research_notes: component IoU near 0 for every model); the ink is measured."""
    from scipy import ndimage
    x0, y0, x1, y1 = [float(v) / 1000.0 for v in box]
    x0, x1 = sorted((x0 * W, x1 * W)); y0, y1 = sorted((y0 * H, y1 * H))
    pw, ph = 0.1 * (x1 - x0) + 4, 0.1 * (y1 - y0) + 4
    X0, Y0, X1, Y1 = int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(W, x1 + pw)), int(min(H, y1 + ph))
    sub = ink[Y0:Y1, X0:X1]
    if sub.size == 0 or not sub.any():
        return [x0, y0, x1, y1], False
    lab, n = ndimage.label(sub); keep = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k; tot = m.sum()
        if tot < 6:
            continue
        keep.append((sl[1].start + X0, sl[0].start + Y0, sl[1].stop + X0, sl[0].stop + Y0, tot))
    if not keep:
        return [x0, y0, x1, y1], False
    bx = [min(k[0] for k in keep), min(k[1] for k in keep), max(k[2] for k in keep), max(k[3] for k in keep)]
    return [max(bx[0], X0), max(bx[1], Y0), min(bx[2], X1), min(bx[3], Y1)], True


def norm(s):
    """text in one form for matching: slides write math in italic Unicode letters (𝑔𝑚𝑣𝑏𝑒) where a quote has g_m v_be, and break a
    formula over lines (2026-11-29: 7 of 8 quotes on a lecture slide were not found). NFKC folds the letters; spaces, underscores,
    carets, braces and brackets go."""
    import unicodedata
    s = unicodedata.normalize('NFKC', str(s or '')).replace('−', '-').replace('–', '-').lower()
    return re.sub(r'[\s_^{}()\[\]\\$*]+', '', s)


def find_quote(page, quote, least=0.8):
    """where a quoted sentence sits on the page (PDF point rectangles, one per word of it), or None when the page's text does not
    contain it. Matched on the normalised text, exactly, or else on the closest stretch of the page when at least 80 % of it agrees
    (a formula whose root sign or fraction bar the text layer lost)."""
    import difflib
    q = norm(quote)
    if len(q) < 6:
        return None
    words = page.get_text('words'); S = ''; owner = []
    for k, w in enumerate(words):
        t = norm(w[4]); S += t; owner += [k] * len(t)
    i = S.find(q); span = (i, i + len(q)) if i >= 0 else None
    if span is None and len(q) >= 10:
        best = (0.0, None); L = len(q)
        for j in range(0, max(1, len(S) - L + 1)):
            if S[j] != q[0] and S[j + L - 1:j + L] != q[-1:]:
                continue
            r = difflib.SequenceMatcher(None, S[j:j + L], q, autojunk=False).ratio()
            if r > best[0]:
                best = (r, (j, j + L))
        if best[0] >= least:
            span = best[1]
    if span is None:
        return None
    ks = sorted(set(owner[span[0]:span[1]]))
    return [[round(words[k][0], 1), round(words[k][1], 1), round(words[k][2], 1), round(words[k][3], 1)] for k in ks] or None


def quote_html(page, rects):
    """the matched quote as the page prints it (2026-11-29): the text layer flattens "C_pk" to "Cpk", but each character keeps its
    span's size, baseline and font flags. Text smaller than the line's main text and set below its baseline is a subscript, above
    it a superscript; an italic font or a mathematical italic letter stays italic. Only the characters inside the matched words
    (same unrotated page coordinates as get_text('words')) are taken; a gap wider than a fifth of the type size is a space.
    Returns HTML (escaped), or None."""
    import html, unicodedata
    if not rects:
        return None
    W = [pymupdf.Rect(r) for r in rects]; toks = []
    for b in page.get_text('rawdict')['blocks']:
        for l in b.get('lines', []):
            sp = [s for s in l['spans'] if ''.join(c['c'] for c in s['chars']).strip()]
            if not sp:
                continue
            main = max(sp, key=lambda s: (len(s['chars']), s['size'])); size = main['size']; last = None; line = []
            dx, dy = l.get('dir') or (1.0, 0.0); along = lambda x, y: x * dx + y * dy; across = lambda x, y: -x * dy + y * dx   # a turned page writes down or up
            base = across(*main['origin'])
            for s in l['spans']:
                shift = across(*s['origin']) - base; small = s['size'] < 0.85 * size
                pos = 'sub' if small and shift > 0.12 * size else 'sup' if small and shift < -0.12 * size else ''
                ital_font = bool(s['flags'] & 2) or 'Italic' in s['font'] or 'Oblique' in s['font']
                for c in s['chars']:
                    r = pymupdf.Rect(c['bbox']); cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                    if not any(w.x0 - 0.5 <= cx <= w.x1 + 0.5 and w.y0 - 0.5 <= cy <= w.y1 + 0.5 for w in W):
                        continue
                    ch = c['c']; f = unicodedata.normalize('NFKC', ch)
                    a0 = min(along(r.x0, r.y0), along(r.x1, r.y1)); a1 = max(along(r.x0, r.y0), along(r.x1, r.y1))
                    if last is not None and a0 - last > 0.2 * size and f != ' ':
                        line.append((' ', '', False))
                    if f.strip() or f == ' ':
                        ital = f.isalpha() and (ital_font or (f != ch and 0x1D400 <= ord(ch) <= 0x1D7FF))
                        line.append((f, pos if f.strip() else '', ital))
                    last = a1
            if line:
                toks += line + [(' ', '', False)]
    out = []; cur = None; buf = ''
    def flush():
        if buf:
            x = html.escape(buf)
            if cur[1]:
                x = '<i>%s</i>' % x
            if cur[0]:
                x = '<%s>%s</%s>' % (cur[0], x, cur[0])
            out.append(x)
    for f, pos, ital in toks:
        k = (pos, ital) if f != ' ' else ('', False)
        if k != cur:
            flush(); cur, buf = k, ''
        buf += f
    flush()
    h = re.sub(r'\s+', ' ', ''.join(out)).strip()
    h = re.sub(r' ([,.;:)])', r'\1', h)
    return h or None

def label_rect(page, rect, label, scale_x, scale_y):
    """a printed label found as PDF text inside the figure: its box in figure pixels (exact), or None for a scanned page"""
    if not label:
        return None
    r = pymupdf.Rect(*rect)
    for w in page.get_text('words'):
        if pymupdf.Rect(w[:4]).intersects(r) and norm(w[4]) == norm(label):
            return [(w[0] - r.x0) * scale_x, (w[1] - r.y0) * scale_y, (w[2] - r.x0) * scale_x, (w[3] - r.y0) * scale_y]
    return None


def draw_numbered(im, els, path):
    import cv2
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    o = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2BGR); fs = max(0.5, min(o.shape[:2]) / 700.0)
    for e in els:
        x0, y0, x1, y1 = [int(v) for v in e['px']]
        cv2.rectangle(o, (x0, y0), (x1, y1), (20, 90, 230), 2)
        cv2.putText(o, e['id'], (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, e['id'], (x0 + 2, max(y0 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 90, 230), 2, cv2.LINE_AA)
    cv2.imencode('.png', o)[1].tofile(path); return path


def check_call(key, fig_png, numbered_png, page_png, els):
    import pipeline2 as P2
    listing = '\n'.join('%s: %s - %s' % (e['id'], e['name'], e['explain']) for e in els)
    return P2.call(key, [fig_png, numbered_png, page_png], CHECK_PROMPT % listing, 'medium', 2500)


def build(key, pdf, page_no, rect, out, name, scale=2.5, tell=lambda step, **info: None, src_name=None):
    """the explore and step-through layer for one figure. Returns {'html', 'elements', 'usd', 'record'} (html None when nothing
    survived the checks)"""
    import cvkit as K, circuit_cv as CC, figure_find as FF
    doc = pymupdf.open(pdf); page = doc[page_no - 1]; r = pymupdf.Rect(*rect)
    fig = os.path.join(out, name + '.png'); page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=r).save(fig)
    pp = FF.page_png(page, os.path.join(out, name + '_page.png'), 1500)
    im = K.load(fig); H, W = im.shape[:2]; ink = CC.ink_of(im)
    a = read_call(key, fig, pp); usd = a['usd']; A = a['answer'] or {}
    tell('read', usd=a['usd'], seconds=a['seconds'], answer=A)
    els = []
    has_text = len(page.get_text().strip()) > 40
    for k, e in enumerate(A.get('elements') or []):
        if not isinstance(e, dict) or not isinstance(e.get('box'), list) or len(e['box']) != 4:
            continue
        px, snapped = snap(ink, e['box'], W, H)
        lr = None if snapped else label_rect(page, rect, e.get('printed_label'), W / r.width, H / r.height)   # no ink there: the printed label, if it is text
        q = e.get('quote'); qr = find_quote(page, q) if (q and has_text) else None
        els.append({'id': e.get('id') or 'E%d' % (k + 1), 'name': e.get('name') or '', 'label': e.get('printed_label'), 'px': [float(v) for v in (lr or px)],
                    'explain': e.get('explain') or '', 'quote': q if (qr or not has_text) else None, 'quote_rects': qr,
                    'quote_checked': bool(qr) if has_text else None, 'quote_html': quote_html(page, qr) if qr else None, 'step': e.get('step') if isinstance(e.get('step'), int) else None, 'snapped': snapped})
    rec = {'answer': A, 'elements_read': [dict(e) for e in els]}
    if not els:
        return {'html': None, 'elements': [], 'usd': usd, 'record': rec}
    numbered = draw_numbered(im, els, os.path.join(out, name + '_numbered.png'))
    c = check_call(key, fig, numbered, pp, els); usd += c['usd']; C = c['answer'] or {}
    wrong = {w.get('id') for w in (C.get('wrong') or []) if isinstance(w, dict)}
    rec['check'] = C
    tell('check', usd=c['usd'], seconds=c['seconds'], answer=C, numbered=numbered, dropped=sorted(wrong))
    els = [e for e in els if e['id'] not in wrong]                              # what the check found wrong is not shown
    if not els:
        return {'html': None, 'elements': [], 'usd': usd, 'record': rec}
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=72, method=6)
    item = {'title': A.get('summary') or '', 'src': src_name or os.path.basename(pdf), 'page': page_no, 'page_w': page.rect.width, 'page_h': page.rect.height,
            'page_img': base64.b64encode(buf.getvalue()).decode(), 'rect': list(rect), 'W': W, 'H': H, 'summary': A.get('summary') or '',
            'elements': els, 'scanned': not has_text}
    return {'html': page_html([item]), 'elements': els, 'usd': usd, 'record': rec}


def page_html(items):
    here = os.path.dirname(os.path.abspath(__file__))
    tpl = io.open(os.path.join(here, 'explain_template.html'), encoding='utf-8').read()
    import ui
    return ui.inline(tpl).replace('__DATA__', ui.data({'figs': items}))
