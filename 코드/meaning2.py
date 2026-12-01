# Call 2 of the new pipeline (설계/통합설계/LLM_CV_통합설계_2판.md, S4): what the opened graph means.
#   curves - the traced graph gets its dashed guide lines, labelled ticks and marked points (gencv.graph_details, on the soft ink
#            with the traced curves taken out, so pale axes and blue labels count); the tag picture is drawn as analyze_general
#            draws it; the reading is prompt version 2 of read_figure.py, unchanged; the answer goes through read_figure.check and
#            graph_spec.convert, which decide the menus (A-H) exactly as for the old pipeline.
#   stems  - a new, short reading: the bars carry tags S1, S2 ... (zero dots are not tagged); the model gives the printed index
#            labels and height labels it can tie to a tagged bar. Checks of design 5A: the index labels must agree with the CV's
#            lattice, the heights with the labels; one label only gives "approx".
# Page text comes from the PDF page the picture was cut from.
import io, json, os, re, sys
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importlib.util
import cvkit as K, gencv as GV, candidates as C


def _load(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py')); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


RF, GS = _load('read_figure'), _load('graph_spec')
def _local_dirs():
    """folders where a lecture PDF is looked up by its file name: one per line in pdf_dirs.local.txt beside this file. The file is
    the owner's own and not part of the repository; without it the list is empty (the service always passes full paths)."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pdf_dirs.local.txt')
    if not os.path.exists(f):
        return []
    with open(f, encoding='utf-8') as fh:
        return [l.strip() for l in fh if l.strip() and not l.startswith('#')]


PDF_DIRS = _local_dirs()


def page_text(pdf_name, page):
    import pymupdf
    for d in PDF_DIRS:
        p = os.path.join(d, pdf_name)
        if os.path.exists(p):
            return pymupdf.open(p)[page - 1].get_text()
    return ''


def details(im, g):
    """dashed lines, labelled ticks and marked points for a traced graph; the curves get ids C1, C2 ..."""
    m = K.masks(im); dots = K.find_dots(m['black'])
    soft = C.ink_soft(im)
    cur = np.zeros(soft.shape, np.uint8)
    for c in g['curves']:
        p = np.round(np.asarray(c['path'], float)).astype(np.int32).reshape(-1, 1, 2)
        if len(p) >= 2:
            cv2.polylines(cur, [p], False, 1, max(5, int(2 * float(c.get('width', 3)) + 3)))
    m = dict(m, dark=soft & ~(cur > 0))                                       # pale axes and coloured labels count as ink; the curves do not
    for c in g['curves']:
        c.setdefault('shape', 'smooth')
    return GV.graph_details(m, dots, g)


def tag_picture(im, g, path):
    """the same letter tags as analyze_general.py draws (prompt version 2 refers to them)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    H, W = im.shape[:2]
    fig, a = plt.subplots(figsize=(W / 100, H / 100), dpi=100); a.imshow(im); a.axis('off')

    def tag(x, y, s, col):
        a.text(x, y, s, color='white', fontsize=9, fontweight='bold', va='center', ha='center', bbox=dict(facecolor=col, edgecolor='none', boxstyle='round,pad=0.15'))
    pal = ['#d0201a', '#e67e00', '#8e24aa', '#2e7d32', '#6d4c41', '#00838f']; ax = g['axes']
    a.plot([ax['yaxis_x']] * 2, [ax['y_top'], ax.get('y_bottom', ax['xaxis_y'])], color='lime', lw=2.2, alpha=.8)
    a.plot([ax.get('x_start', ax['yaxis_x']), ax['x_end']], [ax['xaxis_y']] * 2, color='lime', lw=2.2, alpha=.8)
    for i, c in enumerate(g['curves']):
        p = np.array(c['path']); a.plot(p[:, 0], p[:, 1], color=pal[i % 6], lw=1.6); tag(p[-1, 0] + 16, p[-1, 1] - 2, c['id'], pal[i % 6])
    for v in g['v_dashed']:
        a.plot([v['x']] * 2, [v['y0'], v['y1']], color='#ff6d00', lw=1); tag(v['x'], v['y0'] - 9, v['id'], '#ff6d00')
    for h in g['h_dashed']:
        a.plot([h['x0'], h['x1']], [h['y']] * 2, color='#00897b', lw=1); tag(h['x1'] + 14, h['y'], h['id'], '#00897b')
    for t in g['ticks']:
        tag(t['x'], ax['xaxis_y'] - 11, t['id'], '#1565c0')
    for p in g['points']:
        tag(p['x'] + 15, p['y'] - 13, p['id'], '#000')
    a.set_xlim(0, W); a.set_ylim(H, 0); fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, dpi=100); plt.close(fig)


def curve_inputs(im, g, text, pref):
    """writes <pref>.png, <pref>_check.png, <pref>_cv.json, <pref>_text.txt as read_figure.build_prompt2 expects; returns the cv record"""
    g = details(im, g); H, W = im.shape[:2]
    cv2.imencode('.png', (im[..., ::-1] * 255).astype(np.uint8))[1].tofile(pref + '.png')
    tag_picture(im, g, pref + '_check.png')
    ax = g['axes']
    cv = {'w': W, 'h': H, 'graph': {'axes': {k: ax[k] for k in ('yaxis_x', 'y_top', 'xaxis_y', 'x_end')}, 'curves': [{k: c[k] for k in ('id', 'path', 'colour', 'shape') if k in c} for c in g['curves']],
                                   'extra': [], 'v_dashed': g['v_dashed'], 'h_dashed': g['h_dashed'], 'ticks': g['ticks'], 'points': g['points']}, 'circuit': None}
    io.open(pref + '_cv.json', 'w', encoding='utf-8').write(json.dumps(cv))
    io.open(pref + '_text.txt', 'w', encoding='utf-8').write(text)
    return cv


STEM_PROMPT = '''The first image is a stem plot from lecture notes, as printed. The second image is the same figure with the samples an automatic program found: the baseline it used is light blue; each sample that is not zero has a small tag (S1, S2, ...) near it; samples lying on the axis (zero) carry a ring but no tag.

Words on the slide (context only):
"""
%s
"""

Read what is printed and fill in this JSON. Return only the JSON.

{
 "signal": {"symbol": "the printed name of the sequence such as x[n], else empty", "index": "the printed name of the index on the axis such as n or k, else empty", "ko": "이 신호가 무엇인지 한 문장"},
 "index_labels": [{"tag": "S3", "value": 0}],
 "height_labels": [{"tag": "S3", "value": 1}],
 "title_ko": "그림이 보여 주는 것 (짧은 명사구)"
}

- "index_labels": printed numbers along the axis that give the index of a tagged sample, such as the 0 printed under the sample at n = 0. Give the tag of the sample the number stands under (or above, for a sample below the axis) and the number. Only numbers that are printed; never a symbol such as N; never a number you work out. If a number stands under a zero sample (no tag), leave it out.
- "height_labels": printed numbers that give the value of a tagged sample, such as the 1 printed next to the top of a bar. Give the tag and the number. Only printed numbers; leave out a value printed on a vertical axis that has no clear sample next to it.
- Use only the tags shown. Korean sentences in plain polite Korean.'''


def stem_tag_picture(im, g, path):
    from PIL import Image, ImageDraw, ImageFont
    P = Image.fromarray((im * 255).astype(np.uint8)).convert('RGB'); d = ImageDraw.Draw(P); a = g['axes']
    try:
        font = ImageFont.truetype('arialbd.ttf', 13)
    except Exception:
        font = ImageFont.load_default()
    d.line([(a['x_start'], a['xaxis_y']), (a['x_end'], a['xaxis_y'])], fill=(0, 200, 230), width=2)
    k = 0
    for s in g['samples']:
        r = 5; d.ellipse([s['x'] - r, s['y'] - r, s['x'] + r, s['y'] + r], outline=(230, 0, 160), width=2)
        if s['kind'] == 'bar':
            k += 1; s['tag'] = 'S%d' % k
            up = s['y'] < a['xaxis_y']; tx, ty = s['x'] - 10, (s['y'] - 22 if up else s['y'] + 8)
            d.rounded_rectangle([tx, ty, tx + 22 + 6 * (k >= 10), ty + 15], radius=5, fill=(230, 0, 160)); d.text((tx + 3, ty), s['tag'], fill=(255, 255, 255), font=font)
    P.save(path)


def stem_check(g, A):
    """design 5A: n for every sample from the index labels and the lattice; values from the height labels. Returns (record, checks)"""
    by = {s.get('tag'): s for s in g['samples'] if s.get('tag')}
    il = [(by[x['tag']], x['value']) for x in (A.get('index_labels') or []) if isinstance(x, dict) and x.get('tag') in by and isinstance(x.get('value'), (int, float)) and not isinstance(x.get('value'), bool)]
    hl = [(by[x['tag']], x['value']) for x in (A.get('height_labels') or []) if isinstance(x, dict) and x.get('tag') in by and isinstance(x.get('value'), (int, float)) and not isinstance(x.get('value'), bool)]
    chk = {}
    lat = all('k' in s for s in g['samples']) and g.get('pitch')
    chk['lattice'] = ('pass', 'pitch %.1f px' % g['pitch']) if lat and not any(s.get('off', 0) > 0.25 for s in g['samples']) else ('fail', 'samples off the lattice or no lattice')
    if not il:
        chk['index'] = ('missing', 'no printed index number tied to a tagged sample')
    else:
        offs = {round(v - s['k']) for s, v in il}
        exact = all(abs((v - s['k']) - list(offs)[0]) < 1e-6 for s, v in il) if len(offs) == 1 else False
        if len(il) >= 2:
            chk['index'] = ('pass', '%d index labels agree with the lattice' % len(il)) if exact else ('fail', 'the index labels do not agree with the lattice')
        else:
            chk['index'] = ('approx', 'one index label only: n of the other samples follows from the lattice')
        if chk['index'][0] in ('pass', 'approx'):
            off = list(offs)[0]
            for s in g['samples']:
                s['n'] = int(s['k'] + off)
    if not hl:
        chk['height'] = ('missing', 'no printed value tied to a tagged sample')
    else:
        scales = [v / s['height'] for s, v in hl if s['height'] != 0]
        if not scales:
            chk['height'] = ('fail', 'labelled samples have no height')
        elif len(scales) >= 2:                                                  # agreement in pixels: a bar measures within 2.5 px or 4 % of the height its label asks for
            sc_ = float(np.median(scales))
            ok = all(abs(s['height'] - v / sc_) <= max(2.5, 0.04 * abs(s['height'])) for s, v in hl if s['height'] != 0)
            chk['height'] = ('pass', 'height labels agree') if ok else ('fail', 'the height labels do not agree with the bar heights')
        else:
            chk['height'] = ('approx', 'one height label only')
        if chk['height'][0] in ('pass', 'approx'):
            sc = float(np.median(scales))
            for s in g['samples']:
                s['value'] = round(s['height'] * sc, 3)
    menus = []
    if chk['lattice'][0] == 'pass' and chk['index'][0] in ('pass', 'approx'):
        menus.append('F')
        if chk['height'][0] in ('pass', 'approx'):
            menus.append('A')
    approx = [k for k in ('index', 'height') if chk[k][0] == 'approx']
    return menus, chk, approx
