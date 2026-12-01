# Meaning of one lecture figure, read by the model (one call per figure). Positions never come from the model: it sees the
# figure as printed and the same figure with every element found by analyze_figure.py lettered, and only says what each
# lettered element is, which numbers are printed at the ticks, how the picture divides into regions, which wire carries which
# current and how the quantities depend on each other. The answer is checked: unknown letters, bad numbers and formulas that
# use anything but the allowed names are dropped and logged.
# Usage: python -I read_figure.py dry|run <keyfile> <figure png> <prefix (the _cv.json and _check.png of the figure)> <slide text file> <usd cap>
import json, sys, io, os, re, base64

MODEL, IN_USD, OUT_USD, MAX_TOKENS = 'claude-haiku-5-5', 0.10, 0.50, 8000
SCHEMA = '''{
 "title_ko": "그림이 보여 주는 것 (짧은 명사구)",
 "summary_ko": "이 그림이 무엇을 설명하는지 두 문장",
 "graph": null or {
  "x": {"symbol": "v_BE", "ko": "가로축이 나타내는 양", "unit": "V or empty"},
  "y": {"symbol": "i_C", "ko": "세로축이 나타내는 양", "unit": ""},
  "ticks": {"t1": 0.5},            // for every listed place on the x axis: the number printed right below it, or null if no number is printed there
  "curves": {"C1": {"name": "label printed next to this curve, or a short name", "ko": "이 곡선이 무엇인지 한 문장"}},
  "family_ko": "곡선이 여러 개일 때 곡선마다 무엇이 다른지 (하나면 null)",
  "regions": [{"left": "axis or a V id", "right": "a V id or end", "name": "name printed in the figure", "name_ko": "우리말 이름", "ko": "이 구간에서 일어나는 일 한두 문장"}],
  "points": {"P1": {"name": "letter printed next to the point", "ko": "이 점의 의미 한 문장"}},
  "h_lines": {"H1": {"name": "label printed at this line", "ko": "이 선의 의미 한 문장"}},
  "signal": {"applies": true, "ko": "동작점 둘레로 작은 입력 신호를 넣으면 출력이 어떻게 되는지 한두 문장"}
 },
 "circuit": null or {
  "flows": [{"from": "place where this current enters the path", "to": "place where it leaves", "via": [], "name": "i_C", "size": "large or small",
             "level": "formula", "ko": "이 전류가 어디서 어디로, 어떤 소자를 지나 흐르는지 한 문장"}],
  "no_flow": [{"from": "place", "to": "place", "ko": "이 길로 전류가 흐르지 않는 이유 한 문장"}],
  "controls": [{"var": "a", "symbol": "v_I", "ko": "사용자가 바꿀 수 있는 양", "min": -1, "max": 1, "default": 0.5, "unit": "V"}],
  "outputs": [{"symbol": "v_O", "formula": "formula", "unit": "V", "ko": "이 값이 무엇인지 한 문장"}],
  "output_ko": "출력 전압이 회로의 어디에서 측정되는지 한 문장"
 }
}'''
RULES = '''Rules.
- Use only the letters listed above. Never invent a letter and never give pixel positions.
- "ticks": each blue tag t1, t2, ... sits just above the x axis. Look straight down from the tag, below the axis line, in the first image: if a number is printed there (the 0 at the origin counts), give it as a number without its unit; if a symbol or nothing is printed there, give null.
- "regions": only when vertical dashed lines divide the graph into regions that the figure names (for example Cutoff / Active / Saturation). List them left to right, each bounded by "axis", a V id, or "end". Otherwise [].
- "signal.applies": true when the figure or the slide is about biasing, amplification or a small signal around an operating point on this curve; false for plain characteristic curves.
- "flows": every current that really flows along the drawn wires, the small ones (such as a base current) included. "from" and "to" are the two ends of the whole path of that current, for example from a supply terminal to a ground symbol, in the direction of conventional current when the level is positive. The path follows the shortest way along the wires between the two places; leave "via" empty unless that shortest way would be the wrong one. If the figure contains two separate circuits, give the flows of each.
- "level" and "formula" are arithmetic over the allowed names only, with + - * / ( ) and numbers, and the functions abs, min, max.
  * If there is a GRAPH in the same figure, do not define controls. The allowed names are x and y: the position of the operating point on the curve, x from 0 (left end of the curve) to 1 (right end), y from 0 (lowest point of the curve) to 1 (highest point). "level" is the size of the current relative to its largest value (0 to 1). Work out from the two axis quantities how each current changes as the point moves: a current that is zero while the y quantity is at its highest and largest when it is at its lowest is "1 - y"; one that grows with the x quantity is "x". Before answering, check each level against your own region descriptions: where you say a current does not flow, its level must be 0 there.
  * If there is no graph, define one to three controls (short names a, b, c) that a student would vary, with sensible ranges; the allowed names are those. "level" is the current relative to a typical value, signed. "outputs" are quantities worth showing, each as a formula of the controls.
- Korean sentences: plain polite Korean in your own words, no English sentences. Keep symbols such as v_BE as they are. The letter tags (C1, V1, P1, G2, N1 ...) are for the JSON fields only: never write a tag inside a Korean sentence; say what the thing is instead (for example the collector node, the ground, the middle curve).
- A "name" is what is printed in the figure next to that element. If nothing is printed there, give "".
Return only the JSON object, with no other text.'''

def build_prompt(pref, textf):
    """The CV result of the figure and the prompt the model reads (also used by model_compare.py)."""
    cv = json.load(io.open(pref + '_cv.json', encoding='utf-8'))
    g, c = cv.get('graph'), cv.get('circuit')
    slide = io.open(textf, encoding='utf-8').read().strip()
    found = []
    if g:
        found.append('GRAPH. curves: %s. vertical dashed lines: %s. horizontal dashed lines: %s. marked points: %s. places on the x axis that may carry a printed number: %s.' % (
            ', '.join(k['id'] for k in g['curves']), ', '.join(v['id'] for v in g['v_dashed']) or 'none', ', '.join(h['id'] for h in g['h_dashed']) or 'none',
            ', '.join(p['id'] for p in g['points']) or 'none', ', '.join(t['id'] for t in g['ticks']) or 'none'))
    if c:
        found.append('CIRCUIT. lettered places on the wires: %s (G = ground symbol, S = the middle of a source symbol, O = open terminal, N = junction dot, F = free end of a wire, for example a supply arrow or the pin of a device).' % ', '.join(c['places']))
    prompt = ('The first image is a figure from an electronics lecture slide, as printed. The second image is the same figure with the elements found by '
              'image processing marked with small coloured letter tags.\n\nFound elements.\n%s\n\nWords on the slide (context only):\n"""\n%s\n"""\n\n'
              'Describe the figure by filling in this JSON.\n%s\n\n%s' % ('\n'.join(found), slide[:1500], SCHEMA, RULES))
    return cv, prompt


# ---- prompt version 2 (2026-11-28, 설계/그래프_규격.md): new graph fields (curve role and family parameter, printed units and
# scale factors only, names of the vertical dashed lines, named slopes, printed formulas, source sentences), no subject in the
# wording, and the whole slide text up to 4000 characters. Version 1 above stays as it was: the model comparison used it.
SCHEMA2 = SCHEMA.replace(
    '"x": {"symbol": "v_BE", "ko": "가로축이 나타내는 양", "unit": "V or empty"},',
    '"x": {"symbol": "v_BE", "ko": "가로축이 나타내는 양", "unit": "unit printed on the axis, else empty", "scale": "linear or log", "factor": "scale factor printed at the axis such as x10^3, else empty"},'
).replace(
    '"y": {"symbol": "i_C", "ko": "세로축이 나타내는 양", "unit": ""},',
    '"y": {"symbol": "i_C", "ko": "세로축이 나타내는 양", "unit": "unit printed on the axis, else empty", "factor": "printed scale factor, else empty"},'
).replace(
    '"curves": {"C1": {"name": "label printed next to this curve, or a short name", "ko": "이 곡선이 무엇인지 한 문장"}},',
    '"curves": {"C1": {"name": "label printed next to this curve, else empty", "role": "main, annotation, tangent or asymptote", "param": "value or rank of the quantity that tells the curves of a family apart, else null", "ko": "이 곡선이 무엇인지 한 문장"}},'
).replace(
    '"h_lines": {"H1": {"name": "label printed at this line", "ko": "이 선의 의미 한 문장"}},',
    '"h_lines": {"H1": {"name": "label printed at this line", "ko": "이 선의 의미 한 문장"}},\n'
    '  "v_lines": {"V1": {"name": "label printed at this line", "ko": "이 선의 의미 한 문장"}},\n'
    '  "slopes": [{"at": "a P id", "symbol": "printed name of the slope, such as g_m", "ko": "이 기울기의 뜻 한 문장"}],\n'
    '  "relations": [{"text": "a formula for a curve of this graph exactly as printed", "curve": "a C id", "evidence": "the sentence of the slide text that holds it, copied word for word, or empty"}],\n'
    '  "evidence": {"regions": "a sentence of the slide text, copied word for word, that names or explains the regions, or empty", "family": "the same for what tells the curves apart, or empty"},'
).replace(
    '"signal": {"applies": true, "ko": "동작점 둘레로 작은 입력 신호를 넣으면 출력이 어떻게 되는지 한두 문장"}',
    '"signal": {"applies": true, "input": "x or y", "output": "x or y", "ko": "입력 신호를 넣으면 출력이 어떻게 되는지 한두 문장"}'
)
RULES2 = RULES.replace(
    '- "signal.applies": true when the figure or the slide is about biasing, amplification or a small signal around an operating point on this curve; false for plain characteristic curves.',
    '- "signal.applies": true when the figure shows (or the slide describes) an input signal applied along one axis and the resulting output signal read on the other axis through this curve, for example a small signal around an operating point or clipping; false for plain curves. "input" and "output" name the axes.'
).replace(
    '- A "name" is what is printed in the figure next to that element. If nothing is printed there, give "".',
    '- A "name" is what is printed in the figure next to that element. If nothing is printed there, give "". The same for units, scale factors and formulas: give only what is printed, never what you know it should be.\n'
    '- "role": main for a curve the graph is about; annotation for an arrow, a leader line from a label, a brace, a dimension line or handwriting; tangent or asymptote for a straight guide line drawn along a curve.\n'
    '- "param": for a family of curves, the printed value of the quantity that differs between them (for example 25 for T = 25 C), or, when the figure only orders them, their rank 1, 2, 3 from the curve with the smallest value of that quantity. null for a single curve.\n'
    '- "scale": log when the printed numbers grow by a constant ratio (1, 10, 100); else linear.\n'
    '- "slopes": only where the figure prints a named slope (such as "Slope = g_m"); "at" is the P id of the point where that slope is taken. Otherwise [].\n'
    '- "relations": only formulas that are printed in the figure or in the slide text; never derive one. "evidence" fields: copy the sentence word for word from the slide text above; if there is no such sentence there, give "".'
)


def build_prompt2(pref, textf):
    """Version 2 of the prompt (used for the evaluation set)."""
    cv, p1 = build_prompt(pref, textf)
    slide = io.open(textf, encoding='utf-8').read().strip()
    p2 = p1.replace('a figure from an electronics lecture slide', 'a figure from a lecture slide', 1)
    p2 = p2.replace('"""\n%s\n"""' % slide[:1500], '"""\n%s\n"""' % slide[:4000], 1).replace(SCHEMA, SCHEMA2, 1).replace(RULES, RULES2, 1)
    return cv, p2


OKF = re.compile(r'^[0-9a-z_+\-*/()., ]+$')


def formula_ok(s, names):
    if not isinstance(s, str) or not OKF.match(s):
        return False
    return all(w in names or w in ('abs', 'min', 'max') for w in re.findall(r'[a-z_]+', s))


def check(M, cv):
    """Drop unknown letters, bad numbers and formulas over names that are not allowed. Changes M in place, returns the notes."""
    g, c = cv.get('graph'), cv.get('circuit')
    notes = []
    if g and isinstance(M.get('graph'), dict):
        G = M['graph']
        ids = lambda key: {k['id'] for k in g[key]}
        for field, key in (('ticks', 'ticks'), ('curves', 'curves'), ('points', 'points'), ('h_lines', 'h_dashed'), ('v_lines', 'v_dashed')):
            d = G.get(field) or {}
            for k in [k for k in d if k not in ids(key)]:
                notes.append('%s: unknown id %s dropped' % (field, k)); d.pop(k)
            G[field] = d
        for k, v in list(G['ticks'].items()):
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                G['ticks'][k] = None
        vs = ids('v_dashed'); regs = []
        for rg in G.get('regions') or []:
            if rg.get('left') in vs | {'axis'} and rg.get('right') in vs | {'end'}:
                regs.append(rg)
            else:
                notes.append('region %s: unknown bound, dropped' % rg.get('name'))
        G['regions'] = regs
        pts = ids('points'); sl = []
        for x in G.get('slopes') or []:                                       # version 2: a named slope must sit at a known point
            if isinstance(x, dict) and x.get('at') in pts and x.get('symbol'):
                sl.append(x)
            else:
                notes.append('slope %r at %r: unknown point or no symbol, dropped' % ((x or {}).get('symbol') if isinstance(x, dict) else x, (x or {}).get('at') if isinstance(x, dict) else None))
        if 'slopes' in G:
            G['slopes'] = sl
        for cid, cc in (G.get('curves') or {}).items():
            if isinstance(cc, dict) and 'role' in cc and cc['role'] not in ('main', 'annotation', 'tangent', 'asymptote'):
                notes.append('curve %s: role %r unknown, set to main' % (cid, cc['role'])); cc['role'] = 'main'
    else:
        M['graph'] = None
    if c and isinstance(M.get('circuit'), dict):
        C = M['circuit']; places = set(c['places'])
        ctr = [k for k in (C.get('controls') or []) if isinstance(k.get('var'), str) and re.match(r'^[a-z]$', k['var']) and all(isinstance(k.get(f), (int, float)) for f in ('min', 'max', 'default'))]
        names = {'x', 'y'} if g else {k['var'] for k in ctr}
        C['controls'] = [] if g else ctr
        fl = []
        for f in C.get('flows') or []:
            if f.get('from') in places and f.get('to') in places and all(v in places for v in f.get('via') or []) and formula_ok(f.get('level'), names):
                fl.append(f)
            else:
                notes.append('flow %s (%s to %s, level %r): dropped' % (f.get('name'), f.get('from'), f.get('to'), f.get('level')))
        C['flows'] = fl
        C['no_flow'] = [f for f in C.get('no_flow') or [] if f.get('from') in places and f.get('to') in places]
        outs = []
        for o in C.get('outputs') or []:
            if formula_ok(o.get('formula'), names):
                outs.append(o)
            else:
                notes.append('output %s (formula %r): dropped' % (o.get('symbol'), o.get('formula')))
        C['outputs'] = outs
    else:
        M['circuit'] = None
    M['_notes'] = notes
    return notes


def b64(p):
    return base64.b64encode(open(p, 'rb').read()).decode()


def main():
    mode, keyf, figf, pref, textf, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6])
    outf = pref + '_meaning.json'
    cv, PROMPT = build_prompt(pref, textf)
    est_in = len(PROMPT) / 3.2 + 2 * (cv['w'] * cv['h'] / 750)
    est = est_in * IN_USD / 1e6 + 6000 * OUT_USD / 1e6
    if mode == 'dry':
        print('%s | prompt %d chars | about %d input tokens | at most %d output tokens | upper estimate $%.4f | %s' % (
            os.path.basename(pref), len(PROMPT), est_in, MAX_TOKENS, est_in * IN_USD / 1e6 + MAX_TOKENS * OUT_USD / 1e6, 'already done' if os.path.exists(outf) else 'to do'))
        sys.exit(0)
    if os.path.exists(outf):
        print('%s: already done, skipped' % os.path.basename(pref)); sys.exit(0)
    if est_in * IN_USD / 1e6 + MAX_TOKENS * OUT_USD / 1e6 > cap:
        sys.exit('over the cap, not sent')
    import requests
    key = io.open(keyf, encoding='utf-8').read().strip()
    r = requests.post('https://api.anthropic.com/v1/messages', headers={'x-api-key': key, 'anthropic-version': '2026-10-21', 'content-type': 'application/json'},
                      json={'model': MODEL, 'max_tokens': MAX_TOKENS, 'messages': [{'role': 'user', 'content': [
                          {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64(figf)}},
                          {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64(pref + '_check.png')}},
                          {'type': 'text', 'text': PROMPT}]}]}, timeout=300)
    if r.status_code != 200:                                                   # no retry, in particular not on 401 / 402 / 403
        sys.exit('HTTP %d %s' % (r.status_code, r.text[:200].replace(key, '<key>')))
    j = r.json(); u = j.get('usage', {})
    usd = (u.get('input_tokens') or 0) * IN_USD / 1e6 + (u.get('output_tokens') or 0) * OUT_USD / 1e6
    t = ''.join(b.get('text', '') for b in j.get('content', []) if b.get('type') == 'text')
    io.open(pref + '_meaning_raw.txt', 'w', encoding='utf-8').write(t)
    try:
        M = json.loads(t[t.find('{'):t.rfind('}') + 1])
    except Exception as e:
        sys.exit('answer is not JSON (%s) | $%.4f | raw text saved' % (e, usd))
    notes = check(M, cv)
    M['_usd'] = round(usd, 5)
    io.open(outf, 'w', encoding='utf-8').write(json.dumps(M, ensure_ascii=False, indent=1))
    print('%s | tokens in %s out %s | $%.4f | dropped by checks: %d' % (os.path.basename(pref), u.get('input_tokens'), u.get('output_tokens'), usd, len(notes)))


if __name__ == '__main__':
    main()
