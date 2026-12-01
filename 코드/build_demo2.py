# Demo page from the new pipeline (pipeline2.py + meaning_run.py): the PDF pages that hold an opened picture, shown as they are,
# with that picture made interactive in place through share_template.html. No model call here.
#   curves - the spec of graph_spec.convert (<id>_spec.json), the CV record given to the reading (<id>_m_cv.json) and the reading
#            (<id>_meaning.json) become the same "graph" object build_share_demo.py makes; "time play" (menu F) is a flag
#   stems  - the samples are traced again (stem_trace.py, deterministic) and numbered with the reading (meaning2.stem_check);
#            they become a "stem" object the template steps through
# A picture whose checks opened no menu is shown locked, with the reason.
# Usage: python -I build_demo2.py <out html> <result dir> <picture dir> <figures.json> [<result dir> <picture dir> <figures.json> ...]
import base64, io, json, os, re, sys
import numpy as np
import pymupdf
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cvkit as K, gencv as GV, candidates as C, stem_trace as ST, meaning2 as M2

GS = M2.GS; MENU_KO = GS.MENUS; log = []


def axis_scale(ticks, values):
    """pixel -> printed value along x from the numbered ticks (as in build_share_demo.py, without the axis-break case)"""
    pts = sorted((t['x'], values[t['id']]) for t in ticks if isinstance(values.get(t['id']), (int, float)) and not isinstance(values.get(t['id']), bool))
    if len(pts) < 2 or any(b[1] <= a[1] for a, b in zip(pts[:-1], pts[1:])):
        return None
    x, v = np.array(pts).T; a, b = np.polyfit(x, v, 1)
    return {'a': float(a), 'b': float(b), 'from': None, 'from_v': None}


def pdf_path(name):
    for d in M2.PDF_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def curve_fig(d, i, rect):
    S = json.load(io.open(os.path.join(d, i + '_spec.json'), encoding='utf-8'))
    cv = json.load(io.open(os.path.join(d, i + '_m_cv.json'), encoding='utf-8'))
    m = json.load(io.open(os.path.join(d, i + '_meaning.json'), encoding='utf-8')); M = m['answer'] or {}
    rec = json.load(io.open(os.path.join(d, i + '.json'), encoding='utf-8'))
    mg = M.get('graph') or {}; g = cv['graph']; menus = S['menus']
    widths = {c['id']: float(c.get('width', 3)) for c in (rec.get('graph') or {}).get('curves', []) if 'id' in c}
    fig = {'rect': rect, 'w': cv['w'], 'h': cv['h'], 'u': cv['w'] / max(rect[2] - rect[0], 1), 'title': M.get('title_ko') or '', 'summary': M.get('summary_ko') or '',
           'menus': [MENU_KO[k] for k in menus], 'graph': None, 'circuit': None}
    if not menus:
        fig['locked'] = '움직이는 데 필요한 정보(눈금 숫자, 시간축, 구간 이름 등)가 그림에 인쇄되어 있지 않거나 확인되지 않았습니다.'
        return fig
    role = {c['id']: c['role'] for c in S['curves']}
    main = [c for c in g['curves'] if role.get(c['id']) == 'main']
    vx = {v['id']: v['x'] for v in g['v_dashed']}; xs = [p[0] for c in main for p in c['path']] or [g['axes']['x_end']]
    regs = []
    for r in mg.get('regions') or []:
        if r.get('left') not in vx and r.get('left') != 'axis' or r.get('right') not in vx and r.get('right') != 'end':
            continue
        x0 = g['axes']['yaxis_x'] if r['left'] == 'axis' else vx[r['left']]
        x1 = max(max(xs) + 30, g['axes']['x_end'] - 40) if r['right'] == 'end' else vx[r['right']]
        if x1 > x0:
            regs.append({'x0': x0, 'x1': x1, 'name': r.get('name') or '', 'name_ko': r.get('name_ko') or r.get('name') or '', 'ko': r.get('ko') or ''})
    cal = axis_scale(g['ticks'], mg.get('ticks') or {}) if 'A' in menus else None
    if cal is not None:
        cal['approx'] = bool(S['axes']['x']['cal'] and S['axes']['x']['cal'].get('approx'))
    mc = mg.get('curves') or {}
    fig['graph'] = {'ax': {'x0': g['axes']['yaxis_x'], 'y0': g['axes']['xaxis_y'], 'top': g['axes']['y_top'], 'right': g['axes']['x_end']},
                    'curves': [{'id': c['id'], 'path': c['path'], 'width': widths.get(c['id'], 3.0), 'name': (mc.get(c['id']) or {}).get('name') or '', 'ko': (mc.get(c['id']) or {}).get('ko') or ''} for c in main],
                    'regions': regs if 'B' in menus else [],
                    'points': [dict(p, name=((mg.get('points') or {}).get(p['id']) or {}).get('name') or '', ko=((mg.get('points') or {}).get(p['id']) or {}).get('ko') or '') for p in g['points']],
                    'hlines': [dict(h, name=((mg.get('h_lines') or {}).get(h['id']) or {}).get('name') or '', ko=((mg.get('h_lines') or {}).get(h['id']) or {}).get('ko') or '') for h in g['h_dashed']],
                    'vlines': g['v_dashed'], 'ticks': [dict(t, v=(mg.get('ticks') or {}).get(t['id'])) for t in g['ticks']], 'cal': cal, 'nofamily': 'C' not in menus,
                    'x': mg.get('x') or {}, 'y': mg.get('y') or {}, 'family': mg.get('family_ko') or '', 'signal': 'E' in menus and bool((mg.get('signal') or {}).get('applies')) and len(main) == 1,
                    'signal_ko': (mg.get('signal') or {}).get('ko') or '', 'timeplay': 'F' in menus}
    log.append('%s: curve, menus %s, %d main curve(s), scale %s' % (i, ''.join(menus), len(main), 'yes' if cal else 'no'))
    return fig


def stem_fig(d, src, i, rect):
    m = json.load(io.open(os.path.join(d, i + '_meaning.json'), encoding='utf-8')); A = m['answer'] or {}
    rec = json.load(io.open(os.path.join(d, i + '.json'), encoding='utf-8'))
    im, f = GV.normalise(K.load(os.path.join(src, i + '.png'))); H, W = im.shape[:2]
    c1 = rec['call1']; cand = C.find(im); ids = {l['id'] for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}
    # (2026-11-29) the same tracer the pipeline used: hollow rings at the ends of the bars are measured as rings
    g = ST.trace_rings(im, cand, c1['x_axis'] if str(c1['x_axis']) in ids else None) if c1.get('end_marks') == 'hollow' else ST.trace(im, cand, c1['x_axis']); k = 0
    for s in g['samples']:
        if s['kind'] == 'bar':
            k += 1; s['tag'] = 'S%d' % k
    menus, chk, approx = M2.stem_check(g, A)
    sig = A.get('signal') or {}
    fig = {'rect': rect, 'w': W, 'h': H, 'u': W / max(rect[2] - rect[0], 1), 'title': A.get('title_ko') or '', 'summary': sig.get('ko') or '', 'menus': [MENU_KO[x] for x in menus],
           'graph': None, 'circuit': None}
    if not menus:
        fig['locked'] = '표본의 번호를 정할 숫자가 그림에 인쇄되어 있지 않거나 확인되지 않았습니다.'
        return fig
    a = g['axes']
    fig['stem'] = {'base': {'x0': a['x_start'], 'x1': a['x_end'], 'y': a['xaxis_y']}, 'symbol': sig.get('symbol') or '', 'index': sig.get('index') or 'n',
                   'samples': [{'x': s['x'], 'y': s['y'], 'n': s.get('n'), 'v': s.get('value') if 'A' in menus else None, 'zero': s['kind'] == 'dot'} for s in g['samples']],
                   'approx_n': 'index' in approx, 'approx_v': 'height' in approx}
    log.append('%s: stem, menus %s, %d samples, approx %s' % (i, ''.join(menus), len(g['samples']), approx))
    return fig


def main():
    out = sys.argv[1]; groups = [sys.argv[k:k + 3] for k in range(2, len(sys.argv), 3)]
    pages = {}
    for d, src, ff in groups:
        figs = {f['id']: f for f in json.load(io.open(ff, encoding='utf-8'))}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('_meaning.json'):
                continue
            i = fn[:-len('_meaning.json')]; m = json.load(io.open(os.path.join(d, fn), encoding='utf-8')); fi = figs[i]
            pages.setdefault((fi['pdf'], fi['page']), []).append((d, src, i, m['kind'], fi['rect']))
    slides = []
    for (pdf, pn), items in sorted(pages.items()):
        doc = pymupdf.open(pdf_path(pdf)); page = doc[pn - 1]
        pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
        Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=62, method=6)
        figs = [curve_fig(d, i, rect) if kind == 'curve' else stem_fig(d, src, i, rect) for d, src, i, kind, rect in items]
        title = next((f['title'] for f in figs if f.get('title')), '') or re.sub(r'\.pdf$', '', pdf)
        slides.append({'n': pn, 'src': re.sub(r'\.pdf$', '', pdf), 'title': title, 'w': page.rect.width, 'h': page.rect.height, 'img': base64.b64encode(buf.getvalue()).decode(), 'figs': figs})
        log.append('%s p%d: %d figure(s), page image %d KB' % (pdf, pn, len(figs), len(buf.getvalue()) / 1024))
    tpl = io.open(os.path.join(HERE, 'share_template.html'), encoding='utf-8').read()
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    import ui
    io.open(out, 'w', encoding='utf-8').write(ui.inline(tpl, dark=False).replace('__DATA__', ui.data({'slides': slides})))
    log.append('written %s | %.0f KB | %d pages' % (os.path.basename(out), os.path.getsize(out) / 1024, len(slides)))
    io.open(os.path.splitext(out)[0] + '_build_log.txt', 'w', encoding='utf-8').write('\n'.join(log) + '\n')
    print('\n'.join(l.encode('ascii', 'replace').decode() for l in log[-3:]))


if __name__ == '__main__':
    main()
