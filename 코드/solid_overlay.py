# Route C in place (2026-11-28): the solids whose drawing projection solid_fit.py could fit, drawn over the slide in that one view
# (nothing rotates): the solid, cross-sections and Riemann boxes appear inside the textbook drawing.
# Usage: python -I solid_overlay.py <out html> <figures.json> <pictures dir> <pdf> <id> [<id> ...] [--specs <dir of model answers>]
import base64, io, json, os, re, sys
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pymupdf
from PIL import Image
import cvkit as K, solid_view as SV, solid_fit as SF


SYM = {v: sp.Symbol(v, real=True) for v in SV.VARS}


def pretty(e):
    """an expression string written the way a slide prints it: sqrt(1 - x**2) -> √(1 − x²), 2*pi -> 2π, cos(phi) -> cos φ"""
    s = str(e).replace(' ', '').replace('**', '^')
    s = re.sub(r'\bsqrt\(', '√(', s)
    for a, b in (('theta', 'θ'), ('phi', 'φ'), ('rho', 'ρ'), ('pi', 'π')):
        s = re.sub(r'\b%s\b' % a, b, s)
    s = s.replace('^2', '²').replace('^3', '³')
    s = re.sub(r'(?<=[0-9])\*(?=[0-9])', '·', s)
    s = re.sub(r'\*(?=(sin|cos|tan|exp|log|√))', ' ', s).replace('*', '')
    s = re.sub(r'(?<=[0-9π])(?=[a-zθφρ√(])', '', s)
    s = re.sub(r'(sin|cos|tan)\(([a-zθφρ])\)', r'\1 \2', s)
    s = re.sub(r'(?<=[^(^/])([+-])', r' \1 ', s).replace('-', '−')
    return s


def sym(e):
    return sp.sympify(str(e).replace('^', '**'), locals=dict(SV.RP.LOCALS, **SYM))


def integral_info(S):
    """the volume as the iterated integral a slide writes, in display strings, and for a cut x = c or y = c the same integral with
    the outer limit moving (only where that variable can be the outer one with these bounds); exact value when sympy finds it"""
    X, Y, R, T, PH, RH = SYM['x'], SYM['y'], SYM['r'], SYM['theta'], SYM['phi'], SYM['rho']
    lim = lambda v, lo, hi: {'v': v, 'lo': pretty(lo), 'hi': pretty(hi)}
    out = {'cut': {}}
    if S['type'] == 'spherical':
        out['full'] = [lim('θ', *S['theta']), lim('φ', *S['phi']), lim('ρ', *S['rho'])]; out['body'] = 'ρ² sin φ dρ dφ dθ'
        expr = (RH ** 2 * sp.sin(PH), (RH, sym(S['rho'][0]), sym(S['rho'][1])), (PH, sym(S['phi'][0]), sym(S['phi'][1])), (T, sym(S['theta'][0]), sym(S['theta'][1])))
    else:
        O = S['over']; zt, zf = S['z_to'], S['z_from']
        f = pretty(zt) if sym(zf) == 0 else pretty(zt) + ' − ' + ('(' + pretty(zf) + ')' if re.search(r' [+−] ', re.sub(r'\([^()]*\)', '', re.sub(r'\([^()]*\)', '', pretty(zf)))) else pretty(zf))
        g = sym(zt) - sym(zf); par = lambda t: '(' + t + ')' if re.search(r' [+−] ', re.sub(r'\([^()]*\)', '', t)) else t   # only a sum at the top level
        if O['type'] == 'polar':
            gp = sp.simplify(g.subs({X: R * sp.cos(T), Y: R * sp.sin(T)}).subs(sp.sqrt(R ** 2), R)); gp = sp.simplify(sp.refine(gp, sp.Q.positive(R)))
            out['full'] = [lim('θ', *O['theta']), lim('r', *O['r'])]; out['body'] = par(pretty(gp)) + ' r dr dθ'
            expr = (gp * R, (R, sym(O['r'][0]), sym(O['r'][1])), (T, sym(O['theta'][0]), sym(O['theta'][1])))
        elif O['type'] in ('rect', 'x_simple'):
            out['full'] = [lim('x', *O['x']), lim('y', *O['y'])]; out['body'] = par(f) + ' dy dx'; out['cut']['x'] = out['full']
            if O['type'] == 'rect':
                out['cut']['y'] = [lim('y', *O['y']), lim('x', *O['x'])]; out['cut_body'] = {'x': par(f) + ' dy dx', 'y': par(f) + ' dx dy'}
            else:
                out['cut_body'] = {'x': par(f) + ' dy dx'}
            expr = (g, (Y, sym(O['y'][0]), sym(O['y'][1])), (X, sym(O['x'][0]), sym(O['x'][1])))
        else:
            out['full'] = [lim('y', *O['y']), lim('x', *O['x'])]; out['body'] = par(f) + ' dx dy'; out['cut']['y'] = out['full']; out['cut_body'] = {'y': par(f) + ' dx dy'}
            expr = (g, (X, sym(O['x'][0]), sym(O['x'][1])), (Y, sym(O['y'][0]), sym(O['y'][1])))
        out['f'] = par(f)
    try:
        v = sp.nsimplify(sp.simplify(sp.integrate(*expr)), [sp.pi]); out['exact'] = pretty(sp.sstr(v)) if v.free_symbols == set() else None
    except Exception:
        out['exact'] = None
    return out


def show_title(t):
    """a title the model wrote in code style, shown the way a slide prints it"""
    for x, y in (('sqrt(', '√('), ('^2', '²'), ('^3', '³'), (']x[', ']×['), (' - ', ' − '), ('pi', 'π')):
        t = t.replace(x, y)
    return t


def make_item(fid, im, title, solid, rect, page, src):
    """the page data for one solid figure: im the picture as cut, rect its place on the PDF page (points), page the pymupdf page.
    None (and the reason) when the drawing's axes are not found (the demo service calls this)"""
    H, W = im.shape[:2]
    r = SF.fit_axes(im, solid)
    if r is None:
        return None, 'axes not found'
    p, on = r
    # (2026-11-28) a fit can collapse the solid onto an axis line (a textbook drew z = 12xy with z far shorter than y): its rims then
    # lie on the drawn axis and score high. A solid figure shows the solid at a visible size, so a tiny projected solid is a failed fit.
    _, area = SF.outline(p, SF.faces(solid), W, H)
    if area < 0.01 * W * H:                                                    # collapsed: 0.1% of the picture; the thinnest real one so far 4.4% (m220)
        return None, 'collapsed'
    wp, on0, on1 = SF.bend_fit(im, solid, p)
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=72, method=6)
    return {'id': fid, 'page': page.number + 1, 'src': src, 'title': title, 'rect': rect, 'W': W, 'H': H,
            'page_w': page.rect.width, 'page_h': page.rect.height, 'page_img': base64.b64encode(buf.getvalue()).decode(),
            'proj': p, 'bend': wp, 'on': on1, 'solid': SV.to_js(solid), 'integ': integral_info(solid)}, None   # on: rims on the drawn outline, zero-length edges left out


def page_html(items):
    tpl = io.open(os.path.join(HERE, 'solid_overlay_template.html'), encoding='utf-8').read()
    model = io.open(os.path.join(HERE, 'solid_template.html'), encoding='utf-8').read()
    model = model[model.index('const VARS = '):model.index('function surfaces(M)')]            # one copy of the solid model for both pages
    import ui
    return ui.inline(tpl).replace('/*__MODEL__*/', model).replace('__DATA__', ui.data({'figs': items}))


def main():
    args = sys.argv[1:]; specs = None
    if '--specs' in args:                                                      # the model's answers (C_입체명세시험.py) instead of the hand specs
        k = args.index('--specs'); specs = args[k + 1]; del args[k:k + 2]
    out, ff, pics, pdf = args[:4]; ids = args[4:]
    figs = {f['id']: f for f in json.load(io.open(ff, encoding='utf-8'))}; doc = pymupdf.open(pdf); items = []
    for i in ids:
        f = figs[i]; S = SV.SPECS[i]
        if specs:
            a = json.load(io.open(os.path.join(specs, i + '.json'), encoding='utf-8')).get('answer') or {}
            if not a.get('solid'):
                print(i, 'the model gave no solid: left out'); continue
            S = {'title': show_title(a.get('title_ko') or S['title']), 'solid': a['solid']}
        it, why = make_item(i, K.load(os.path.join(pics, i + '.png')), S['title'], S['solid'], f['rect'], doc[f['page'] - 1], os.path.basename(pdf))
        if it is None:
            print(i, why + ': left out'); continue
        items.append(it); print(i, 'on-outline %.2f' % it['on'])
    io.open(out, 'w', encoding='utf-8').write(page_html(items))
    print('written %s (%d KB, %d figures)' % (out, os.path.getsize(out) // 1024, len(items)))


if __name__ == '__main__':
    main()
