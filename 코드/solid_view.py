# Route C, solids (2026-11-28): a 3D figure of a multiple-integral lecture is drawn again from its mathematics as an interactive
# 3D view beside the original picture (a 2D drawing of a solid cannot be overlaid exactly; the view starts from a textbook-like
# angle and can be turned back to it). The spec says what the solid is; the page computes the volume, cross-sections and Riemann
# boxes from it. No model call: the specs below are written by hand for now (to test the viewer), later the model writes them.
#
# solid spec
#   {"type": "z_between", "over": DOMAIN, "z_from": "0", "z_to": "16 - x**2 - 2*y**2"}         E = {(x,y) in D, z_from <= z <= z_to}
#   {"type": "spherical", "rho": ["0", "cos(phi)"], "phi": ["0", "pi/4"], "theta": ["0", "2*pi"]}
#   DOMAIN: {"type": "rect", "x": [a, b], "y": [c, d]} | {"type": "x_simple", "x": [a, b], "y": [g1(x), g2(x)]}
#         | {"type": "y_simple", "y": [c, d], "x": [h1(y), h2(y)]} | {"type": "polar", "theta": [a, b], "r": [h1(theta), h2(theta)]}
# Usage: python -I solid_view.py <out html> <figures.json> <pictures dir> <pdf>
import base64, io, json, os, re, sys
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import replot as RP, ui

VARS = ['x', 'y', 'z', 'r', 'theta', 'phi', 'rho']
FUNCS = RP.FUNCS


def js(e):
    """an expression string (validated as in replot) as JavaScript"""
    s = str(e).replace('^', '**')
    if not RP.SAFE.match(s):
        raise ValueError(s)
    for w in re.findall(r'[A-Za-z_][A-Za-z_0-9]*', s):                        # a name may carry digits: V_0, R_1 (2026-11-29)
        if w not in FUNCS and w not in VARS:
            raise ValueError('unknown name %r in %r' % (w, s))
    return sp.jscode(sp.sympify(s, locals=dict(RP.LOCALS, **{v: sp.Symbol(v) for v in VARS})))


def to_js(o):
    """every expression in a spec (strings in known places) turned into JavaScript; numbers stay numbers"""
    if isinstance(o, dict):
        return {k: (to_js(v) if k not in ('type', 'label', 'title', 'note', 'role', 'source') else v) for k, v in o.items()}
    if isinstance(o, list):
        return [to_js(v) for v in o]
    if isinstance(o, str):
        return js(o)
    return o


SPECS = {
    'm056': {'title': '포물면 z = 16 − x² − 2y² 아래, 정사각형 [0,2]×[0,2] 위의 입체', 'printed': 'x² + 2y² + z = 16',
             'solid': {'type': 'z_between', 'over': {'type': 'rect', 'x': ['0', '2'], 'y': ['0', '2']}, 'z_from': '0', 'z_to': '16 - x**2 - 2*y**2'}},
    'm051': {'title': '곡면 z = x − 3y², 직사각형 [0,2]×[1,2] 위', 'printed': 'z = x − 3y²',
             'solid': {'type': 'z_between', 'over': {'type': 'rect', 'x': ['0', '2'], 'y': ['1', '2']}, 'z_from': '0', 'z_to': 'x - 3*y**2'}},
    'm054': {'title': '곡면 z = y sin(xy), 직사각형 [1,2]×[0,π] 위', 'printed': 'z = y sin(xy)',
             'solid': {'type': 'z_between', 'over': {'type': 'rect', 'x': ['1', '2'], 'y': ['0', 'pi']}, 'z_from': '0', 'z_to': 'y*sin(x*y)'}},
    'm032': {'title': '반원기둥 z = √(1 − x²), 직사각형 [−1,1]×[−2,2] 위', 'printed': '(0,0,1), (1,0,0), (0,2,0)',
             'solid': {'type': 'z_between', 'over': {'type': 'rect', 'x': ['-1', '1'], 'y': ['-2', '2']}, 'z_from': '0', 'z_to': 'sqrt(1 - x**2)'}},
    'm168': {'title': '곡면 z = x² + 2y, 삼각형 (0,0), (1,0), (1,1) 위', 'printed': 'z = x² + 2y',
             'solid': {'type': 'z_between', 'over': {'type': 'x_simple', 'x': ['0', '1'], 'y': ['0', 'x']}, 'z_from': '0', 'z_to': 'x**2 + 2*y'}},
    'm220': {'title': '평면 x + 2y + z = 2, x = 2y, x = 0, z = 0으로 둘러싸인 사면체', 'printed': 'x + 2y + z = 2, x = 2y',
             'solid': {'type': 'z_between', 'over': {'type': 'x_simple', 'x': ['0', '1'], 'y': ['x/2', '1 - x/2']}, 'z_from': '0', 'z_to': '2 - x - 2*y'}},
    'm242': {'title': '원뿔 z = √(x² + y²)와 평면 z = 2 사이', 'printed': 'z = √(x² + y²), z = 2',
             'solid': {'type': 'z_between', 'over': {'type': 'polar', 'theta': ['0', '2*pi'], 'r': ['0', '2']}, 'z_from': 'sqrt(x**2 + y**2)', 'z_to': '2'}},
    'm276': {'title': '원뿔 z = √(x² + y²) 위, 구 x² + y² + z² = z 아래', 'printed': 'x² + y² + z² = z, z = √(x² + y²)',
             'solid': {'type': 'spherical', 'rho': ['0', 'cos(phi)'], 'phi': ['0', 'pi/4'], 'theta': ['0', '2*pi']}},
}


def main():
    out, ff, pics, pdf = sys.argv[1:5]
    import pymupdf
    figs = {f['id']: f for f in json.load(io.open(ff, encoding='utf-8'))}; doc = pymupdf.open(pdf); items = []
    for i, S in SPECS.items():
        f = figs[i]; png = os.path.join(pics, i + '.png')
        items.append({'id': i, 'page': f['page'], 'src': os.path.basename(pdf), 'title': S['title'], 'printed': S.get('printed', ''),
                      'img': base64.b64encode(open(png, 'rb').read()).decode(), 'solid': to_js(S['solid'])})
    tpl = io.open(os.path.join(HERE, 'solid_template.html'), encoding='utf-8').read()
    io.open(out, 'w', encoding='utf-8').write(tpl.replace('__DATA__', ui.data({'figs': items})))
    print('written %s (%d KB, %d figures)' % (out, os.path.getsize(out) // 1024, len(items)))


if __name__ == '__main__':
    main()
