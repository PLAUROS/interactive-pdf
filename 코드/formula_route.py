# The formula routes for the demo service (2026-11-28): a figure first goes to the spec call (figspec.SPEC_PROMPT), which says what
# kind of figure it is and writes the equations the figure or its page gives. Then
#   solid_3d                      -> the solid call (figspec.SOLID_PROMPT) -> solid_fit (projection + display-only bend) -> solid_overlay page
#   function_plot or region_2d,   -> replot (the equations placed on the drawn axes, constants and scales fitted to the ink)
#   with equations and both axes     -> the verification call on the redrawn curves (pipeline2.JUDGE_CURVE) -> region_view page
#   anything else                 -> the tracing pipeline as before (the server's old route)
# Tested before as separate experiments: A_명세시험.py (13 calculus figures, 11/12 verified), region_view.py, C_입체명세시험.py (10/10).
import io, json, os
import numpy as np
import cv2
import pymupdf
import cvkit as K, gencv as GV, candidates as C, replot as RP, figspec as FS, pipeline2 as P2
import region_view as RV, solid_overlay as SO, solid_view as SV

KIND_KO = {'function_plot': '함수 그래프', 'region_2d': '넓이·영역 그림', 'solid_3d': '입체 그림', 'signal_or_measured': '신호·측정 그래프', 'circuit': '회로도', 'other': '기타'}
ROLE_KO = {'main': '주 곡선', 'asymptote': '점근선', 'guide': '보조선', 'boundary': '경계선'}


def prepare(src):
    """the picture as the spec call sees it (normalised) and its candidate lines"""
    im, _ = GV.normalise(K.load(src)); return im, C.find(im)


def page_image(page, out, name, long_side=1500):
    """the whole page as one picture for the model (the body text around the figure, readable even where the text layer is not)"""
    s = min(2.0, long_side / max(page.rect.width, page.rect.height)); p = os.path.join(out, name + '_page.png')
    page.get_pixmap(matrix=pymupdf.Matrix(s, s)).save(p); return p


def spec_call(key, im, cand, text, out, name, page_png=None):
    clean, tags = os.path.join(out, name + '_spec_clean.png'), os.path.join(out, name + '_spec_tags.png')
    P2.save_png(clean, im, cand['view_scale']); C.draw(im, cand, tags)
    table = '(too many straight lines to tag them: none can be an axis here)' if cand.get('too_many') else (C.table(cand) or '(no straight line found)')
    prompt = FS.SPEC_PROMPT % (table, (text or '').strip()[:3000]) + (FS.PAGE_NOTE if page_png else '')
    a = P2.call(key, [clean, tags] + ([page_png] if page_png else []), prompt, 'medium', 3000)
    a['images'] = [clean, tags]; return a


def _pretty(e):
    try:
        return SO.pretty(e)
    except Exception:
        return str(e)


def solid_ko(S):
    """a solid spec in one Korean line, the way a slide writes it"""
    if not isinstance(S, dict):
        return '입체 식 없음 (식이 없는 일반 그림)'
    P = _pretty
    if S.get('type') == 'spherical':
        return '구면좌표: %s ≤ ρ ≤ %s, %s ≤ φ ≤ %s, %s ≤ θ ≤ %s' % tuple(P(v) for k in ('rho', 'phi', 'theta') for v in S[k])
    O = S.get('over') or {}; t = O.get('type')
    dom = {'rect': lambda: '%s ≤ x ≤ %s, %s ≤ y ≤ %s' % tuple(P(v) for v in O['x'] + O['y']),
           'x_simple': lambda: '%s ≤ x ≤ %s, %s ≤ y ≤ %s' % tuple(P(v) for v in O['x'] + O['y']),
           'y_simple': lambda: '%s ≤ y ≤ %s, %s ≤ x ≤ %s' % tuple(P(v) for v in O['y'] + O['x']),
           'polar': lambda: '%s ≤ θ ≤ %s, %s ≤ r ≤ %s' % tuple(P(v) for v in O['theta'] + O['r'])}.get(t, lambda: str(O))()
    return '%s ≤ z ≤ %s, 바닥 영역 %s' % (P(S.get('z_from')), P(S.get('z_to')), dom)


def spec_ko(A):
    """the spec answer in Korean lines for the step list"""
    if not isinstance(A, dict):
        return ['답을 읽지 못했습니다.']
    out = ['종류: %s, 가로축 후보 %s, 세로축 후보 %s' % (KIND_KO.get(A.get('kind'), A.get('kind')), A.get('x_axis'), A.get('y_axis'))]
    for c in A.get('curves') or []:
        if not isinstance(c, dict):
            continue
        e = c.get('expr'); f = c.get('form'); pe = _pretty(e)
        eq = ('%s = 0' % pe if f == 'implicit' else '%s = %s' % (f, pe)) if e else '식 없음'
        out.append('%s (%s): %s%s' % (c.get('id'), ROLE_KO.get(c.get('role'), c.get('role') or '-'), eq, ', 그린 구간 ' + str(c['x_range']) if c.get('x_range') else ''))
    if A.get('params'):
        out.append('모르는 상수: %s' % ', '.join(str(p.get('name')) for p in A['params'] if isinstance(p, dict)))
    for r in A.get('regions') or []:
        if isinstance(r, dict):
            out.append('영역 %s: %s 사이, x %s ~ %s%s' % (r.get('id'), ' / '.join(map(str, r.get('between') or [])), r.get('x_from'), r.get('x_to'),
                                                       ', ' + r['printed_label'] if r.get('printed_label') else ''))
    return out


def route_of(A, cand):
    """which route the spec sends the figure to: ('solid' | 'formula' | 'trace', reason in Korean)"""
    if not isinstance(A, dict):
        return 'trace', '식 읽기 답을 읽지 못해 곡선 따기로 갑니다.'
    k = A.get('kind')
    if k == 'solid_3d':
        return 'solid', '입체 그림입니다. 입체 식을 읽어 원래 그림 위에 겹칩니다.'
    if k == 'circuit':
        return 'circuit', '회로도입니다. 소자와 연결을 읽어 회로를 풀고, 다시 그린 회로를 검증합니다.'
    if k not in ('function_plot', 'region_2d'):
        return 'trace', '%s이라 식으로 다시 그리지 않고 곡선 따기로 갑니다.' % KIND_KO.get(k, '기타 그림')
    eqs = [c for c in A.get('curves') or [] if isinstance(c, dict) and c.get('expr') and c.get('form') in ('y', 'x', 'implicit')]
    if not RV.drawn_ids(A):
        return 'trace', '그림이나 쪽에 주 곡선이나 영역 경계의 식이 없어 곡선 따기로 갑니다.'
    L = {l['id'] for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}
    if cand.get('too_many'):
        return 'trace', '직선이 너무 많아 축을 고를 수 없습니다. 곡선 따기로 갑니다.'
    if str(A.get('x_axis')) not in L or str(A.get('y_axis')) not in L:
        return 'trace', '식은 있지만 축을 직선 후보에서 찾지 못해(%s, %s) 곡선 따기로 갑니다.' % (A.get('x_axis'), A.get('y_axis'))
    return 'formula', '식이 있는 %s입니다. 식을 그림에 맞춰 다시 그립니다.' % KIND_KO.get(k)


def spec_of(A):
    cs = [c for c in A.get('curves') or [] if isinstance(c, dict) and c.get('expr') and c.get('form') in ('y', 'x', 'implicit')]
    return {'curves': [{'id': c.get('id') or 'C%d' % k, 'form': c['form'], 'expr': c['expr'], 'label': c.get('printed_label') or '',
                        'x_range': c.get('x_range') if isinstance(c.get('x_range'), list) and len(c['x_range']) == 2 else None} for k, c in enumerate(cs, 1)],
            'params': [p['name'] for p in A.get('params') or [] if isinstance(p, dict) and p.get('name')],
            'typical': {p['name']: float(p['typical']) for p in A.get('params') or [] if isinstance(p, dict) and p.get('name')
                        and isinstance(p.get('typical'), (int, float)) and not isinstance(p.get('typical'), bool) and p['typical'] != 0}}


def fit_and_check(key, im, cand, A, out, name):
    """the equations placed on the drawn axes and fitted, each main curve drawn over the picture as one path, and the verification
    call on that overlay in a fresh conversation (as A_명세시험.rejudge). Returns a record; 'ok' says whether it passed."""
    import gates as G
    L = {l['id']: l for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}; hx, vy = L[str(A['x_axis'])], L[str(A['y_axis'])]
    H, W = im.shape[:2]; ox, oy = float(vy['pos']), float(hx['pos']); spec = spec_of(A)
    ticks = axis_ticks(im, hx, vy, A)                                          # (2026-11-29) scales and origin from the printed numbers
    if ticks:
        ox, oy = ticks['ox'], ticks['oy']
    P = RP.Placed(spec, W, H, ox, oy); ink, D = RP.ink_field(im, hx, vy)
    if ticks:
        th, s = fit_lead_first(spec, A, P, D, W, H, ox, oy, scales=(ticks['sx'], ticks['sy']))
    else:
        th, s = fit_lead_first(spec, A, P, D, W, H, ox, oy)
    pinned, _ = RP.identifiable(P, D, th)
    mains = RV.drawn_ids(A)
    paths = RP.whole_paths(P, D, th, ids=mains)
    paths = RV.on_shading(im, A, paths)
    g = {'axes': {'yaxis_x': ox, 'y_top': int(vy['a']), 'y_bottom': int(vy['b']), 'xaxis_y': oy, 'x_start': int(hx['a']), 'x_end': int(hx['b'])},
         'curves': [{'id': '%s.%d' % (cid, k), 'path': p} for cid, ps in paths.items() for k, p in enumerate(ps)]}
    ov = os.path.join(out, name + '_redrawn.png'); G.overlay(im, g, ov)
    s3 = P2.view(W, H); clean = os.path.join(out, name + '_check_clean.png'); P2.save_png(clean, im, s3)
    o = cv2.imdecode(np.fromfile(ov, np.uint8), cv2.IMREAD_COLOR); P2.save_png(ov, o[..., ::-1].copy(), s3)
    R = {'sx': float(np.exp(th[0])), 'sy': float(np.exp(th[1])), 'params': dict(zip(spec['params'], [round(float(v), 4) for v in th[2:]])),
         'pinned': bool(pinned), 'overlay': ov, 'curves_drawn': sum(len(v) for v in paths.values()), 'ticks': ticks,
         'fitted': {'theta': [float(v) for v in th], 'ox': ox, 'oy': oy, 'D': D}}             # for the page (not saved: D is a picture)
    if not g['curves']:
        R.update(ok=False, usd=0.0, seconds=0.0, answer=None, why='다시 그린 주 곡선이 그림 안에 없습니다.'); return R
    jg = P2.call(key, [clean, ov], P2.JUDGE_CURVE, 'medium', 3000)
    R.update(ok=check_ok(jg['answer']), usd=jg['usd'], seconds=jg['seconds'], answer=jg['answer'])
    if not R['ok']:
        R['dropped'] = droppable(jg['answer'], [c['id'].split('.')[0] for c in g['curves']], A)
        R['ok'] = bool(R['dropped'])
    if not R['ok'] and PIECES_RETRY:
        try:
            _retry_on_pieces(key, im, A, spec, P, D, hx, vy, ticks, ox, oy, W, H, mains, clean, s3, out, name, R)
        except Exception as e:                                                  # the retry must never stop the run: tracing follows
            R['pieces_try'] = {'error': repr(e)[:300]}
    return R


PIECES_RETRY = True


def _retry_on_pieces(key, im, A, spec, P, D, hx, vy, ticks, ox, oy, W, H, mains, clean, s3, out, name, R):
    """(2026-11-29) when the fitted formulas did not pass: the ink cut into numbered pieces (ink_pieces), the model says which pieces
    each spec curve lies on (numbers only), and each formula is fitted again against its own pieces' ink (replot.Fields), then
    verified again. Two formulas can then no longer settle on one printed line, and a curve is not pulled onto a label or a guide
    (four Lineweaver-Burk lines, 2026-11-29). R is updated in place; R['pieces_try'] keeps the record."""
    import gates as G, ink_pieces as IP
    ps = IP.pieces(im, [hx, vy])
    if not ps:
        return
    mk = IP.draw(im, ps, os.path.join(out, name + '_fmarks.png'))
    listing = chr(10).join('%s (%s): %s' % (c['id'], c.get('role') or 'main', c.get('expr') or 'no equation')
                         for c in A.get('curves') or [] if isinstance(c, dict) and c.get('id'))
    a = P2.call(key, [clean, mk], IP.FORMULA_CHOOSE_PROMPT % listing, 'medium', 6000)
    T = {'pieces': len(ps), 'answer': a['answer'], 'usd': a['usd'], 'marks': mk}; R['pieces_try'] = T; R['usd'] += a['usd']
    per = IP.curve_fields(ps, a['answer'], IP.fill_pinholes(IP.ink_of(im, [hx, vy])))
    T['curves_with_ink'] = sorted(per)
    if not per:
        return
    D2 = RP.Fields(D, per)
    th, s = fit_lead_first(spec, A, P, D2, W, H, ox, oy, scales=(ticks['sx'], ticks['sy']) if ticks else None)
    th, s = RP.refine_params(P, D2, th)                                        # one constant per curve now: scan each on its own
    paths = RV.on_shading(im, A, RP.whole_paths(P, D2, th, ids=mains))
    g = {'axes': {'yaxis_x': ox, 'y_top': int(vy['a']), 'y_bottom': int(vy['b']), 'xaxis_y': oy, 'x_start': int(hx['a']), 'x_end': int(hx['b'])},
         'curves': [{'id': '%s.%d' % (cid, k), 'path': p} for cid, ps_ in paths.items() for k, p in enumerate(ps_)]}
    if not g['curves']:
        return
    ov = os.path.join(out, name + '_redrawn2.png'); G.overlay(im, g, ov)
    o = cv2.imdecode(np.fromfile(ov, np.uint8), cv2.IMREAD_COLOR); P2.save_png(ov, o[..., ::-1].copy(), s3)
    jg = P2.call(key, [clean, ov], P2.JUDGE_CURVE, 'medium', 3000); R['usd'] += jg['usd']
    ok = check_ok(jg['answer']); dropped = None
    if not ok:
        dropped = droppable(jg['answer'], [c['id'].split('.')[0] for c in g['curves']], A); ok = bool(dropped)
    T.update(ok=ok, answer_check=jg['answer'], overlay=ov, params=dict(zip(spec['params'], [round(float(v), 4) for v in th[2:]])))
    if ok:
        pinned, _ = RP.identifiable(P, D2, th)
        R.update(ok=True, sx=float(np.exp(th[0])), sy=float(np.exp(th[1])), params=T['params'], pinned=bool(pinned), overlay=ov,
                 curves_drawn=sum(len(v) for v in paths.values()), answer=jg['answer'], dropped=dropped,
                 fitted={'theta': [float(v) for v in th], 'ox': ox, 'oy': oy, 'D': D2})


def axis_ticks(im, hx, vy, A):
    """(2026-11-29) both axes' scales and the pixel of 0 on each, from the tick labels a learned OCR reads (ocr_text). None unless both
    axes have at least two labels that agree. Where the spec says the axes cross at the origin and the labels put 0 within half a
    label's height of the axis line, the line is the origin (a label's box sits a few pixels off its tick); otherwise (a framed
    plot whose corner is not 0) the labels' 0 is."""
    try:
        import ocr_text as OT
        H, W = im.shape[:2]; words = OT.words_of(im)
        tx = OT.axis_scale(words, 'x', hx, vy, W, H); ty = OT.axis_scale(words, 'y', vy, hx, W, H)
    except Exception:
        return None
    if not tx or not ty:
        return None
    # the origin moves off the axis lines only when the labels put 0 clearly elsewhere (a framed plot whose corner is x = -3.3): a
    # label's box can sit a few pixels off its tick, never several label heights
    ox, oy = float(vy['pos']), float(hx['pos'])
    if abs(tx['zero'] - ox) > 2.0 * tx['h']:
        ox = tx['zero']
    if abs(ty['zero'] - oy) > 2.0 * ty['h']:
        oy = ty['zero']
    return {'sx': tx['scale'], 'sy': ty['scale'], 'ox': ox, 'oy': oy, 'n': (tx['n'], ty['n'])}


def fit_lead_first(spec, A, P, D, W, H, ox, oy, scales=None):
    """(2026-11-29) the main curves (and the edges of a region) set the scales and the constants; guides, asymptotes and envelopes are
    then drawn with those. Fitted together, a long dashed envelope drawn only roughly by the author pulled a damped response's
    constants until the response lost its oscillation (분야확장시험/식검증분석). When a constant appears only in a guide, everything is
    fitted together as before. Returns (theta, score of the whole spec at theta)."""
    import re as _re
    role = {c.get('id'): c.get('role') for c in A.get('curves') or [] if isinstance(c, dict)}
    lead = [c for c in spec['curves'] if role.get(c['id']) in ('main', 'boundary', None)]
    def fit(PP):
        # the scales the labels give are a start, not a fixed value (a label's box is a few pixels off its tick): the usual search and
        # the one from the labels' scales both run, and the better placement is kept, so the labels can only add a start
        a = RP.fit(PP, D)
        if not scales:
            return a
        b = RP.fit_scaled(PP, D, *scales)
        return b if b[1] > a[1] else a
    if not lead or len(lead) == len(spec['curves']):
        return fit(P)
    used = {w for c in lead for w in _re.findall(r'[A-Za-z_][A-Za-z_0-9]*', str(c['expr']))}
    if not set(spec['params']) <= used:
        return fit(P)
    PL = RP.Placed(dict(spec, curves=lead), W, H, ox, oy)
    th, _ = fit(PL)
    return th, RP.score(P, D, th)


def droppable(a, ids, A):
    """(2026-11-29) the verification judges each drawn line. When every main curve is whole and on its stroke and only extra lines
    the spec added are wrong (Cp = 1: the bell curve exact, the spec's x = -3 and x = 3 lying on the tolerance brackets below the
    axis), those lines are left out and the figure opens with the rest; a wrong line that bounds a region, or any doubt about the
    main curves, the axes or a missed curve, still locks it. Returns the ids to leave out, or [] for no."""
    if not isinstance(a, dict) or not isinstance(a.get('curves'), list) or len(a['curves']) != len(ids):
        return []
    if a.get('untraced_curves') != 0 or a.get('x_axis_ok') is not True or a.get('y_axis_ok') not in (True, 'none'):
        return []
    role = {c.get('id'): c.get('role') for c in A.get('curves') or [] if isinstance(c, dict)}
    bound = {str(b) for r in A.get('regions') or [] if isinstance(r, dict) for b in r.get('between') or []}
    good = lambda c: isinstance(c, dict) and c.get('covers') == 'whole' and c.get('strays') is False
    bad = {i for c, i in zip(a['curves'], ids) if not good(c)}
    mains = {i for i in ids if role.get(i) == 'main'}
    if not mains or bad & mains or bad & bound or any(not good(c) for c, i in zip(a['curves'], ids) if i in mains):
        return []
    return sorted(bad)


def check_ok(a):
    """the verification answer for a redrawn figure: every drawn line whole and on its stroke, none missed, axes right. The 'kind' the
    call names is not asked here (2026-11-28): the spec call already decided the kind, and for a region with straight edges the call
    said 'other' while finding both edges exact"""
    return isinstance(a, dict) and bool(P2.curve_ok(dict(a, kind='curve')))


def region_page(A, im, cand, rect, page, src, page_no, fid, fitted=None):
    fig = RV.make(A, im, cand, rect, page, src, page_no, fid, fitted=fitted)
    return RV.page_html([fig]), fig


def solid_call(key, src, text, page_png=None):
    return P2.call(key, [src] + ([page_png] if page_png else []), FS.SOLID_PROMPT % (text or '').strip()[:3000] + (FS.PAGE_NOTE if page_png else ''), 'medium', 2500)


def solid_page(src, a, rect, page, name, fid):
    """the solid the model wrote, fitted to the drawing and drawn over the page. Returns (html, item, reason when it cannot)"""
    S = (a or {}).get('solid')
    if not S:
        return None, None, '입체 그림이지만 그림이나 쪽에 입체의 식이 없습니다(일반 그림).'
    try:
        SV.to_js(S)
    except Exception as e:
        return None, None, '입체 식을 쓸 수 없습니다(%s).' % str(e)[:120]
    it, why = SO.make_item(fid, K.load(src), SO.show_title(a.get('title_ko') or ''), S, rect, page, name)
    if it is None:
        return None, None, ('입체 식은 읽었지만, 맞춘 입체가 그림에 비해 너무 작게 찌그러졌습니다(그림이 실제 비율로 그려지지 않았을 수 있음). 원래 그림 위에 겹치지 않았습니다.'
                            if why == 'collapsed' else '입체 식은 읽었지만 그림에서 x, y, z 축을 찾지 못해 원래 그림 위에 겹치지 못했습니다.')
    return SO.page_html([it]), it, None
