# The new pipeline in one place, geometry only (설계/통합설계/LLM_CV_통합설계_2판.md): for one picture
#   1. candidates.py        line candidates, tag picture                                   (free)
#   2. call 1               what the picture is, which candidates are the axes, a few facts (Opus 5.5, effort low)
#   3. gate                 outside the first scope -> refused, with the reason             (free)
#   4. trace                curves: frame_trace.py inside the chosen axes; stems: stem_trace.py   (free)
#   5. call 3               a fresh call looks at the overlay and says whether it is right  (Opus 5.5, effort medium)
#                           curves: new tracer first; when it fails, numbered pieces chosen by the model, then chosen once
#                           more with the verification's notes (2026-11-29). The old tracer (analyze_general.py) is not run
#                           since 2026-11-30.
#   6. result               opened (which tracer) or refused (reason)
# 7. call 2 (meaning) for an opened picture when the figures.json of the pictures is given: meaning_run.do_one (2026-11-28).
# The prompts of calls 1 and 3 are the
# ones tested on 2026-11-28 (T1, TA, TJ, the stem judge), joined; call 1 also asks whether a curve runs along an axis.
# Usage: python -I pipeline2.py dry <dir with pictures>
#        python -I pipeline2.py run <keyfile> <usd cap> <dir with pictures> <out dir> [figures.json]   (resumable; one record per picture;
#        with figures.json the opened pictures also get call 2 and their menus)
import base64, io, json, math, os, subprocess, sys, time
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cvkit as K, gencv as GV, candidates as C, frame_trace as FT, stem_trace as ST
import ink_pieces as IP

MODEL, IU, OU = 'claude-opus-5-5', 4.0, 20.0
CACHE_IMAGES = True                                # the first picture of every call is a cache point (call(), 2026-12-01). Checked with two
#                                                    paid calls on one figure: the first wrote 2658 tokens, the second read them
#                                                    ($0.0154 then $0.0026; 분야확장시험/비용절감/cache_check.json)
CALL1 = '''The first image is a picture cut from lecture notes, as printed. The second image is the same picture (same size) with the straight lines found by image processing marked: each is redrawn in colour and carries a numbered tag joined to it by a thin leader. Magenta lines are horizontal, green lines are vertical.

The candidate lines:
%s

Say what the picture shows and, if it has a graph, which candidates are its axes. If it has several graph panels, answer for the largest one. Return only this JSON.

{
 "class": "curve_graph, stem_plot, impulse_plot, pole_zero_plot, phasor_diagram, constellation, band_diagram, circuit, block_diagram, equation_or_text, photo_or_illustration, table or other",
 "graph_panels": 0,
 "kind": "curve, stem, impulse or none",
 "x_axis": "a tag such as L3, or none, or missing",
 "y_axis": "a tag such as L5, or none, or missing",
 "main_curves": 0,
 "main_line_style": "solid, dashed or markers",
 "curve_on_axis": false,
 "end_marks": "filled, hollow, none or not_stem"
}

- "class": the main content. curve_graph = continuous curves or waveforms plotted against an axis (steps and square waves included). stem_plot = discrete samples drawn as vertical bars standing on an axis, usually with a dot on top. impulse_plot = vertical arrows standing on an axis. pole_zero_plot = poles, zeros or a region of convergence in the complex plane. phasor_diagram = vectors or phasors drawn from an origin. band_diagram = frequency bands shown as blocks along a frequency line.
- "graph_panels": the number of panels that plot a quantity against a horizontal axis as curves, stems or impulse arrows. A pole-zero plot, a phasor or vector diagram, a constellation, a band diagram, a circuit and a block diagram are not such panels: they count as 0.
- "kind": for the largest such panel; "none" when graph_panels is 0.
- "x_axis": the candidate that lies on the printed horizontal axis of that panel, the line along which the horizontal quantity is laid out (for a plot drawn inside a box, the bottom edge of the box). "none" if the panel has no printed horizontal axis, "missing" if it has one but no candidate lies on it.
- "y_axis": the same for the vertical axis (for a boxed plot, the left edge of the box). Many figures have no vertical axis: then "none".
- A candidate is a line of the drawing: a flat part of a waveform, the edge of a pulse or a text underline can be among them. Choose only lines that are axes.
- "main_curves": the number of curves the panel is about (not axes, dashed guide lines, tangent lines or annotation arrows); 0 for a stem or impulse panel.
- "main_line_style": how the main curves are drawn; "dashed" or "markers" only if the main curves themselves are dashed or made of separate markers.
- "curve_on_axis": true if a main curve runs along an axis for a stretch, where its ink cannot be told from the axis: a signal that is zero before it steps up, or between pulses.
- "end_marks": for a stem panel, how the bars end: filled dots, hollow circles, or no mark; "not_stem" otherwise.'''
JUDGE_CURVE = '''The first image is a figure from lecture notes, as printed. The second image is the same figure with the result of an automatic tracing program drawn over it: each traced curve is a black line inside a yellow band with a magenta ring at each of its two ends, and the axes the program found are drawn as light-blue lines.

The figure may contain several panels, text or a circuit. Judge only the panel where the overlay is drawn. Compare the overlay with what is printed and fill in this JSON. Return only the JSON.

{
 "kind": "curve, impulse_arrows, stem_plot or other",
 "curves": [{"covers": "whole, most or part", "strays": true or false, "note": "one short phrase"}],
 "untraced_curves": 0,
 "x_axis_ok": true or false,
 "y_axis_ok": true, false or "none"
}

- "kind": what the panel with the overlay shows. curve = one or more continuous curves or waveforms (steps and square waves included). impulse_arrows = vertical arrows standing on an axis. stem_plot = discrete samples drawn as vertical bars with dots.
- "curves": one entry for each traced line (each yellow band), from left to right.
  "covers": how much of the printed curve this traced line follows. whole = from one end of the printed curve to the other, at least about nine tenths of it. most = clearly more than half, but a visible piece of the printed curve is not covered. part = half or less.
  "strays": true if any stretch of the traced line follows something that is not that curve: an axis, a leader line from a label, an arrow, another curve, a frame or text.
- "untraced_curves": the number of printed main curves in that panel that have no traced line at all. Do not count axes, dashed guide lines or annotation arrows.
- "x_axis_ok": true if the horizontal light-blue line lies on the printed horizontal axis of that panel.
- "y_axis_ok": true if the vertical light-blue line lies on the printed vertical axis of that panel; "none" if that panel has no printed vertical axis.'''
JUDGE_STEM = '''The first image is a figure from lecture notes: a stem plot. In a stem plot each sample is a vertical bar standing on a horizontal axis, usually with a dot at its end; a sample whose value is zero is drawn as a dot lying on the axis.

The second image is the same figure with the result of an automatic program drawn over it: the baseline it used is a light-blue line; every sample it found carries a magenta ring (at the end of the bar, or on the axis for a zero sample); every bar it found is redrawn as a black line inside a yellow band.

The figure may contain several panels. Judge only the panel where the overlay is drawn. Return only this JSON.

{
 "kind": "stem_plot, impulse_arrows, curve or other",
 "baseline_ok": true or false,
 "missed_bars": 0,
 "missed_zero_dots": 0,
 "extra_rings": 0,
 "misplaced_rings": 0,
 "note": "one short phrase"
}

- "kind": what that panel shows.
- "baseline_ok": true if the light-blue line lies on the printed horizontal axis of that panel.
- "missed_bars": how many printed bars (samples that are not zero) of that panel carry no ring.
- "missed_zero_dots": how many printed dots lying on the axis of that panel carry no ring.
- "extra_rings": how many rings sit where no sample is printed, for example on an axis line, a label, a guide line or the dots of an ellipsis.
- "misplaced_rings": how many rings belong to a real bar but do not sit on its sample dot, for example at the far end of an axis line that passes through the dot.'''


# the stricter stem verification of 2026-11-28 (설계/통합설계/실험/S3_줄기심판2.py): every ring exact, no unsure ring.
# The prompt is taken from that script so that the pipeline asks exactly what was tested.
def _strict_stem_prompt():
    import importlib.util
    exp = os.path.join(os.path.dirname(HERE), '설계', '통합설계', '실험')
    sys.path.insert(0, exp)
    spec = importlib.util.spec_from_file_location('S3_judge2', os.path.join(exp, 'S3_줄기심판2.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.PROMPT


JUDGE_STEM = _strict_stem_prompt() + ('\n\nA sample\'s dot may be drawn filled or as a hollow circle (many signals texts draw every sample as a hollow '
                                      'circle); a hollow circle is that sample\'s dot, and a ring on it is exact when it is centred on the circle.')   # (2026-11-29)


def curve_ok(a):
    return isinstance(a, dict) and a.get('kind') == 'curve' and isinstance(a.get('curves'), list) and len(a['curves']) > 0 \
        and all(c.get('covers') == 'whole' and c.get('strays') is False for c in a['curves']) and a.get('untraced_curves') == 0 \
        and a.get('x_axis_ok') is True and a.get('y_axis_ok') in (True, 'none')


def stem_ok(a):
    keys = ('missed_bars', 'missed_zero_dots', 'extra_rings', 'misplaced_rings', 'unsure_rings')
    return isinstance(a, dict) and a.get('kind') == 'stem_plot' and a.get('baseline_ok') is True and all(a.get(k) == 0 for k in keys) and a.get('every_ring_exact') is True


def keep_main(g, c1):
    """2026-11-28: call 1 says how many main curves the panel has. A tracer that found more keeps that many, the ones that cover
    most of the x axis; the rest are other strokes (a square-root sign in a label, an asymptote, a leader line). If call 1
    counted too few, a real curve is dropped and the verification call reports it untraced: the picture is refused, not opened wrong."""
    n = c1.get('main_curves')
    cs = g.get('curves') or []
    if isinstance(n, int) and not isinstance(n, bool) and n >= 1 and len(cs) > n:
        reach = lambda c: float(c['covers']) if c.get('covers') is not None else max(q[0] for q in c['path']) - min(q[0] for q in c['path'])
        keep = sorted(cs, key=lambda c: -reach(c))[:n]                      # the old tracer gives no "covers": its x extent in pixels
        g['curves'] = [c for c in cs if any(c is k for k in keep)]
        g.setdefault('notes', []).append('%d traced lines, call 1 says %d main curve(s): the %d longest kept' % (len(cs), n, n))
    return g


def save_png(path, rgb_float_or_uint8, scale=1.0):
    a = rgb_float_or_uint8 if rgb_float_or_uint8.dtype == np.uint8 else (rgb_float_or_uint8 * 255).astype(np.uint8)
    if scale != 1.0:
        a = cv2.resize(a, (int(round(a.shape[1] * scale)), int(round(a.shape[0] * scale))), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    cv2.imencode('.png', a[..., ::-1])[1].tofile(path)


def view(W, H):
    m = max(W, H); return 900.0 / m if m < 900 else (2400.0 / m if m > 2400 else 1.0)


def call(key, images, prompt, effort, max_tokens):
    import requests
    content = [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(open(p, 'rb').read()).decode()}} for p in images] + [{'type': 'text', 'text': prompt}]
    # (2026-12-01) the first picture of a call is the figure itself, and the calls of one run send the same file again (stroke
    # choice, reading and check of a circuit; spec, call 1 and the judge of a graph): it is marked as a cache point, so the later
    # calls within 5 minutes read it at 5 % of the input price (the first pays 25 % more for it). The answers do not change. A
    # picture under the model's smallest cacheable size (512 tokens) is simply not cached. CACHE_IMAGES = False turns it off.
    if CACHE_IMAGES and images:
        content[0]['cache_control'] = {'type': 'ephemeral'}
    t0 = time.time()
    r = requests.post('https://api.anthropic.com/v1/messages', timeout=600, headers={'x-api-key': key, 'anthropic-version': '2026-10-21', 'content-type': 'application/json'},
                      json={'model': MODEL, 'max_tokens': max_tokens, 'output_config': {'effort': effort}, 'messages': [{'role': 'user', 'content': content}]})
    if r.status_code != 200:                                                   # no retry
        sys.exit('HTTP %d %s' % (r.status_code, r.text[:200].replace(key, '<key>')))
    j = r.json(); u = j.get('usage', {})
    text = ''.join(b.get('text', '') for b in j.get('content', []) if b.get('type') == 'text')
    cw, cr = u.get('cache_creation_input_tokens') or 0, u.get('cache_read_input_tokens') or 0   # billed apart from input_tokens
    out = {'usd': round(((u.get('input_tokens') or 0) + 1.25 * cw + 0.05 * cr) * IU / 1e6 + (u.get('output_tokens') or 0) * OU / 1e6, 6),
           'seconds': round(time.time() - t0, 1), 'raw': text, 'stop_reason': j.get('stop_reason'), 'output_tokens': u.get('output_tokens'),
           'input_tokens': u.get('input_tokens'), 'cache_write': cw, 'cache_read': cr}
    out['answer'], err = parse_json(text)
    if err:
        out['parse_error'] = err
    return out


def parse_json(text):
    """the JSON object in a model's answer, or (None, why). (2026-11-30) Four circuit checks were paid for and came back empty
    (700 to 1100 output tokens, far below the limit): the text was not strict JSON. A note written with a backslash (r_\\pi,
    \\Omega) is an invalid escape in JSON; such a backslash is read as a literal one, and a line break inside a string is
    allowed. Nothing else is changed.
    (2026-11-30, the cause seen with the raw text kept) The model may write the object twice: a first answer, then "the JSON above
    is missing a field, here is the full answer" and the whole object again, or only the missing field as a second object. Each
    object is then read on its own and they are joined, a later one overriding an earlier one."""
    import re as _re
    s = text[text.find('{'):text.rfind('}') + 1]
    try:
        return json.loads(s), None
    except Exception as e:
        first = str(e)[:200]
    fix = lambda t: _re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', t)
    try:
        return json.loads(fix(s), strict=False), None
    except Exception:
        pass
    objs, i = [], text.find('{')
    while i >= 0:
        end = _close(text, i)
        if end is None:
            break
        for t in (text[i:end], fix(text[i:end])):
            try:
                o = json.loads(t, strict=False)
                if isinstance(o, dict):
                    objs.append(o)
                break
            except Exception:
                continue
        i = text.find('{', end)
    if not objs:
        return None, first
    out = {}                                                                    # (2026-12-01) also seen: the answer, then a second object
    for o in objs:                                                              # holding only the field left out ({"statements": ...}):
        out.update(o)                                                           # the objects are joined, a later one overriding
    return out, None


def _close(text, i):
    """the index just past the balanced {...} that starts at text[i], strings and their escapes taken into account; None if open"""
    depth, ins, esc = 0, False, False
    for k in range(i, len(text)):
        ch = text[k]
        if ins:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                ins = False
        elif ch == '"':
            ins = True
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return k + 1
    return None


def one(key, src, out, i, progress=None):
    """runs one picture through the pipeline; returns its record (also saved as <out>/<i>.json).
    progress(step, **info), if given, is told each step as it ends (the demo service shows them); it changes nothing else."""
    import gates as G                                                          # the two-tone overlay (설계/통합설계/실험/gates.py)
    tell = progress or (lambda step, **info: None)
    recf = os.path.join(out, i + '.json')
    if os.path.exists(recf):
        return json.load(io.open(recf, encoding='utf-8'))
    R = {'id': i, 'usd': 0.0, 'steps': []}
    im, f = GV.normalise(K.load(src)); cand = C.find(im); H, W = im.shape[:2]
    R['tagged'] = cand['tagged']; tell('candidates', tagged=cand['tagged'], too_many=bool(cand['too_many']))
    if cand['too_many']:
        R.update(status='refused', reason='too many straight lines to tag (%d): pick a smaller region' % cand['tagged'])
    else:
        s1 = cand['view_scale']; clean1, tags1 = os.path.join(out, i + '_clean.png'), os.path.join(out, i + '_tags.png')
        save_png(clean1, im, s1); C.draw(im, cand, tags1)
        a = call(key, [clean1, tags1], CALL1 % (C.table(cand) or '(no straight line found)'), 'low', 2000); R['steps'].append('call1')
        R['usd'] += a['usd']; R['call1'] = a['answer']
        c1 = a['answer'] or {}; tell('call1', answer=c1, usd=a['usd'], seconds=a['seconds'], images=[clean1, tags1])
        ids = {l['id'] for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}
        x_id, y_id = str(c1.get('x_axis')), str(c1.get('y_axis')); kind = c1.get('kind')
        if not isinstance(c1.get('graph_panels'), int) or c1.get('graph_panels', 0) < 1 or kind in (None, 'none'):
            R.update(status='refused', reason='not a graph (%s)' % c1.get('class'))
        elif kind == 'impulse':
            R.update(status='refused', reason='impulse plot: not handled yet')
        elif x_id not in ids and not (kind == 'stem' and c1.get('end_marks') == 'hollow'):
            R.update(status='refused', reason='horizontal axis not among the candidates (%s)' % x_id)
        elif kind == 'curve' and c1.get('main_line_style') == 'markers':          # (2026-11-29) dashed main curves go to piece choice below
            R.update(status='refused', reason='main curve drawn %s: not handled yet' % c1.get('main_line_style'))
        elif kind == 'stem' and c1.get('end_marks') not in ('filled', 'hollow'):
            R.update(status='refused', reason='stem plot without filled end marks: not handled yet')
        else:
            s3 = view(W, H); clean3 = os.path.join(out, i + '_norm.png'); save_png(clean3, im, s3)
            tries = []; later = None
            if kind == 'stem':
                # (2026-11-29) hollow rings at the ends of the bars: measured as rings (stem_trace.trace_rings); the axis may then come
                # from the rings on it when the rings cut it too short to be a line candidate
                g = ST.trace_rings(im, cand, x_id if x_id in ids else None) if c1.get('end_marks') == 'hollow' else ST.trace(im, cand, x_id)
                p = os.path.join(out, i + '_stem.png'); ST.overlay(im, g, p) if g.get('axes') else None
                tries.append(('stem tracer', g, p, JUDGE_STEM, stem_ok, len(g['samples']) > 0))
            else:
                g = keep_main(FT.join_pieces(FT.trace(im, cand, x_id, y_id if y_id in ids else None, on_axis=bool(c1.get('curve_on_axis'))), im), c1); p = os.path.join(out, i + '_new.png'); G.overlay(im, g, p)
                dashed = c1.get('main_line_style') == 'dashed'
                if not dashed:                                                  # the new tracer follows solid strokes only; for a dashed main
                    tries.append(('new tracer', g, p, JUDGE_CURVE, curve_ok, len(g['curves']) > 0))   # curve its run gives the axes alone

                # (2026-11-30) the old tracer (analyze_general.py with gencv.py, a separate program of up to 400 s) is no longer tried.
                # The four figures only it had opened came out the same from the numbered pieces, chosen by the model (Opus 5.5 and
                # Sonnet 5.5 both at the best possible score; 분야확장시험/곡선분할비교 old_tracer_four.py, choose_old4.py). Its 179 rules
                # (178 in gencv.py, 1 in analyze_general.py) are thereby out of the service.
                g_new = g

                def piece_choice():
                    # (2026-11-29) the ink cut into numbered pieces at every fork and crossing (ink_pieces); the model answers which
                    # pieces make each curve, with numbers only, and code joins them. Run when the new tracer's drawing did not pass
                    # (crossings of one ink, labels on curves, shaded edges); measured on 21 figures in 분야확장시험/곡선분할비교.
                    L = {l['id']: l for l in cand['h_lines'] + cand['v_lines'] if 'id' in l}
                    ax = [L.get(x_id), L.get(y_id) if y_id in ids else None]; ps = IP.pieces(im, ax)
                    if not ps:
                        return None
                    mk = IP.draw(im, ps, os.path.join(out, i + '_marks.png'))
                    a = call(key, [clean3, mk], IP.CHOOSE_PROMPT, 'medium', 6000); R['usd'] += a['usd']; R['steps'].append('call:pieces')
                    R['piece_choice'] = {'pieces': len(ps), 'answer': a['answer'], 'usd': a['usd'], 'marks': mk}
                    # the model names the main curves itself; a curve cut into two paths is still one curve (no keep_main count)
                    gp = IP.to_graph(ps, a['answer'], g_new, H, W, IP.ink_of(im, ax)); p3 = os.path.join(out, i + '_pieces.png'); G.overlay(im, gp, p3)
                    pc.update(ps=ps, ax=ax, marks=mk, answer=a['answer'], overlay=p3)
                    return ('piece choice', gp, p3, JUDGE_CURVE, curve_ok, len(gp['curves']) > 0), a

                pc = {}

                def piece_rechoice():
                    # (2026-11-29) once, when the drawing from the piece choice did not pass: the verification's notes (which curve was
                    # short, missed its start, ran onto a boundary) go back to the model with its choice and the drawing, and it
                    # chooses again with the same numbers. The judgement stays with the models; no rule is added for a kind of miss.
                    last = next((t for t in reversed(R.get('tries') or []) if t.get('tracer') == 'piece choice'), None)
                    if not pc or not last or last.get('verdict') != 'wrong' or not isinstance(last.get('judge'), dict):
                        return None
                    prompt = IP.RECHOOSE_PROMPT % (json.dumps(pc['answer'], ensure_ascii=False), json.dumps(last['judge'], ensure_ascii=False))
                    a = call(key, [clean3, pc['marks'], pc['overlay']], prompt, 'medium', 6000); R['usd'] += a['usd']; R['steps'].append('call:pieces again')
                    R['piece_choice_2'] = {'answer': a['answer'], 'usd': a['usd']}
                    gp = IP.to_graph(pc['ps'], a['answer'], g_new, H, W, IP.ink_of(im, pc['ax'])); p4 = os.path.join(out, i + '_pieces2.png'); G.overlay(im, gp, p4)
                    return ('piece choice again', gp, p4, JUDGE_CURVE, curve_ok, len(gp['curves']) > 0), a
                later = [piece_choice, piece_rechoice]
            tell('trace', tries=[{'tracer': t[0], 'overlay': t[2], 'has': bool(t[5])} for t in tries])
            R['tries'] = []

            def judge(t):
                name, g, p, prompt, ok, has = t
                if not has:
                    R['tries'].append({'tracer': name, 'verdict': 'nothing traced'}); return False
                if s3 != 1.0:
                    ov = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR); save_png(p, ov[..., ::-1].copy(), s3)
                j = call(key, [clean3, p], prompt, 'medium', 3000); R['usd'] += j['usd']; R['steps'].append('call3:' + name)
                good = bool(ok(j['answer'])); R['tries'].append({'tracer': name, 'verdict': 'right' if good else 'wrong', 'judge': j['answer']})
                tell('judge', tracer=name, verdict='right' if good else 'wrong', answer=j['answer'], usd=j['usd'], seconds=j['seconds'], overlay=p)
                if good:
                    R.update(status='opened', kind=kind, tracer=name, graph={k: g[k] for k in g if k in ('axes', 'box', 'curves', 'samples', 'pitch', 'notes')})
                return good
            for t in tries:
                if judge(t):
                    break
            for more in later or []:                                            # tried one at a time, only while nothing has passed
                if R.get('status') == 'opened':
                    break
                t = more(); info = {}
                if isinstance(t, tuple) and len(t) == 2:                       # a try that made a model call of its own (piece choice)
                    t, a = t; info = {'usd': a['usd'], 'seconds': a['seconds'], 'what': t[0] if t else None,
                                      'marks': R.get('piece_choice', {}).get('marks') if t and t[0] == 'piece choice' else None}
                if t:
                    tell('trace_more', tries=[{'tracer': t[0], 'overlay': t[2], 'has': bool(t[5])}], **info)
                    judge(t)
            if R.get('status') != 'opened':
                R.update(status='refused', kind=kind, reason='no trace passed the verification')
    R['usd'] = round(R['usd'], 6)
    io.open(recf, 'w', encoding='utf-8').write(json.dumps(R, ensure_ascii=False))
    return R


def main():
    mode = sys.argv[1]
    if mode == 'dry':
        d = sys.argv[2]; names = sorted(n for n in os.listdir(d) if n.lower().endswith('.png') and '_' not in n)
        tok = 0
        for n in names:
            from PIL import Image
            with Image.open(os.path.join(d, n)) as im:
                w, h = im.size
            tok += 2 * math.ceil(w / 28) * math.ceil(h / 28) + len(CALL1) / 3.2 + 300
        print('%d pictures; call 1 for each: about %d input tokens ($%.2f) plus output $%.2f-$%.2f; each graph adds one or two verification calls of about $0.02' % (
            len(names), tok, tok * IU / 1e6, len(names) * 250 * OU / 1e6, len(names) * 600 * OU / 1e6))
        return
    key = io.open(sys.argv[2], encoding='utf-8').read().strip(); cap = float(sys.argv[3]); d, out = sys.argv[4], sys.argv[5]
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), '설계', '통합설계', '실험'))
    os.makedirs(out, exist_ok=True); spent = 0.0
    for n in sorted(n for n in os.listdir(d) if n.lower().endswith('.png') and '_' not in n):
        i = n[:-4]
        if os.path.exists(os.path.join(out, i + '.json')):
            spent += json.load(io.open(os.path.join(out, i + '.json'), encoding='utf-8')).get('usd', 0); continue
        if spent + 0.15 > cap:
            sys.exit('cap: spent $%.4f, stopped before %s' % (spent, i))
        R = one(key, os.path.join(d, n), out, i); spent += R['usd']
        if R['status'] == 'opened' and len(sys.argv) > 6:
            import meaning_run as MR
            figs = {f['id']: f for f in json.load(io.open(sys.argv[6], encoding='utf-8'))}
            m = MR.do_one(key, R, d, figs, out); spent += m.get('usd', 0); R['menus'] = m.get('menus')
        print('%s | %s | %s | menus %s | $%.4f' % (i, R['status'], (R.get('tracer') or R.get('reason') or '')[:70], ''.join(R.get('menus') or []) or '-', R['usd']), flush=True)
    print('spent $%.4f' % spent)


if __name__ == '__main__':
    main()
