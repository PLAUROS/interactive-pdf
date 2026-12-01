# Re-dress saved results in the current design (2026-11-29). A job's view.html carries its data as one JSON object ({"figs": ...} or
# {"slides": ...}); that object is lifted out and put into the current template, built the same way the route builds it. No model is
# called and nothing about the result changes but its look. The previous file is kept as view_prev.html in the job folder.
# Usage (from 19_상호작용PDF): python -X utf8 시연서비스/refresh_views.py [<data dir>]
import io, json, os, re, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(os.path.dirname(HERE), '코드')
sys.path.insert(0, CODE)
import ui

KINDS = [('원래 그림 위에서 회로 보기', 'circuit_template.html'), ('그림 짚어 보기', 'explain_template.html'),
         ('넓이와 영역을 움직여 보기', 'region_template.html'), ('부피 채워 보기', 'solid_overlay_template.html')]


def tpl(name):
    return io.open(os.path.join(CODE, name), encoding='utf-8').read()


def add_quote_html(data, jobdir):
    """(2026-11-29) quotes of a walk-through page set again from the PDF's own spans, with subscripts and italics"""
    try:
        J = json.load(io.open(os.path.join(jobdir, 'job.json'), encoding='utf-8'))
        import pymupdf, explain_route as XR
        page = pymupdf.open(os.path.join(os.path.dirname(os.path.dirname(jobdir)), 'docs', J['doc'], 'doc.pdf'))[J['page'] - 1]
    except Exception:
        return
    try:
        name = json.load(io.open(os.path.join(os.path.dirname(os.path.dirname(jobdir)), 'docs', J['doc'], 'meta.json'), encoding='utf-8'))['name']
    except Exception:
        name = None
    for F in data.get('figs') or []:
        if name and F.get('src') in ('doc.pdf', 'doc'):
            F['src'] = name                                                    # pages made before 2026-11-29 showed "doc"
        for e in F.get('elements') or []:
            if e.get('quote_rects'):
                e['quote_html'] = XR.quote_html(page, e['quote_rects'])


def rebuild(old, jobdir=None):
    m = re.search(r'\{"(figs|slides)":', old)
    if not m: return None, 'no data'
    data, _ = json.JSONDecoder().raw_decode(old, m.start())
    blob = ui.data(data)                                                       # written the way the routes write it (2026-12-01)
    if m.group(1) == 'slides':
        t = ui.inline(tpl('share_template.html'))
        i = t.rindex('</style></head>'); t = t[:i] + tpl('share_service.css') + t[i:]
        t = re.sub(r'<footer>.*?</footer>', '<footer>움직이는 PDF로 만든 화면이에요.</footer>', t, flags=re.S)
        t = re.sub(r'<header class="hero">.*?</header>', '', t, flags=re.S)
        t = t.replace("(si + 1) + '쪽, '", "D.slides[si].n + '쪽, '")
        return t.replace('__DATA__', blob), 'graph'
    if jobdir and '그림 짚어 보기' in old:
        add_quote_html(data, jobdir); blob = ui.data(data)
    for mark, name in KINDS:
        if mark in old:
            t = ui.inline(tpl(name))
            if name == 'solid_overlay_template.html':                         # the model part only, as solid_overlay.page_html cuts it (2026-12-01)
                m = tpl('solid_template.html'); t = t.replace('/*__MODEL__*/', m[m.index('const VARS = '):m.index('function surfaces(M)')])
            return t.replace('__DATA__', blob), name.split('_template')[0]
    return None, 'unknown page'


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'data')
    root = os.path.join(data, 'jobs'); n = 0
    for jid in sorted(os.listdir(root)):
        p = os.path.join(root, jid, 'view.html')
        if not os.path.exists(p): continue
        old = io.open(p, encoding='utf-8').read(); new, kind = rebuild(old, os.path.join(root, jid))
        if new is None: print(jid, 'skipped:', kind); continue
        if not os.path.exists(os.path.join(root, jid, 'view_prev.html')): shutil.copy(p, os.path.join(root, jid, 'view_prev.html'))
        io.open(p, 'w', encoding='utf-8').write(new); n += 1; print(jid, kind)
    print(n, 'pages re-dressed')


if __name__ == '__main__':
    main()
