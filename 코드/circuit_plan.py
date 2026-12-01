# The interaction plan of a circuit figure (2026-12-01).
# Until now the page gave every circuit the same interaction, decided by code: a slider on every R, C, L and source at seven fixed
# multiples of its value. What a figure is there to teach (a transfer curve, a frequency response, the regions of a transistor)
# was not asked, and each new kind of circuit would have needed its own rule for how to show it.
# Here the model that reads the figure also says what to move and what to watch; the code knows nothing about kinds of circuits.
#   the model judges   plan = {"point_ko": what the figure teaches,
#                              "controls": [{"id", "element" (for a value), "what": "value" or "frequency", "min", "max",
#                                            "scale": "linear" or "log", "label_ko"}],
#                              "watch":    [{"symbol", "expr"}]                      values to keep in view
#                              "plots":    [{"control": id, "title_ko", "y": [{"symbol", "expr"}]}]
#                              "regions":  [{"label_ko", "when": "v(n5) < 0.3"}]}    named states, as a condition on measured values
#   the code measures  prepare(): the plan against the netlist (the element exists, the range is a range, expressions are plain)
#                      finish():  the plan against ngspice's results: steps that do not solve are cut off, a control that changes
#                                 nothing it is meant to show is dropped, a curve that does not move is dropped, a region that is
#                                 never or always true is dropped. Every number on the page is ngspice's; the plan carries none.
# circuit_flow.circuit_view runs the controls (one at a time, the others at the book's values) and hands the states to the page,
# which draws them with general parts only: a slider, a curve with a marker, a region name, value chips.
import math, re
import circuit_spice as S

N_LIN = 32                    # steps of a linear range, before the bends are filled in
PER_DECADE = 12               # steps per decade of a logarithmic range, before the bends are filled in
MAX_STEPS = 129               # a control's steps at most, the filled-in ones included
MAX_CONTROLS, MAX_Y = 4, 3
MAX_CHOICES, MAX_COMBOS = 4, 16      # switches (or two-level inputs) of one circuit, and their positions taken together
EXPR_OK = re.compile(r'^[A-Za-z0-9_@\[\]().,+\-*/ #]{1,80}$')
WHEN = re.compile(r'^\s*(.+?)\s*(<=|>=|<|>)\s*' + S.NUMRE + r'\s*([a-zA-Zµμ]*)\s*$')


def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    return S.num(x) if isinstance(x, str) else None


def grid(lo, hi, log, base=None):
    """the values of a range and the index of the book's value among them (the nearest step is moved onto it; None when the book's
    value lies outside the range)"""
    if log:
        n = max(12, min(60, int(round(PER_DECADE * math.log10(hi / lo))))); vs = [lo * (hi / lo) ** (k / n) for k in range(n + 1)]
    else:
        vs = [lo + (hi - lo) * k / N_LIN for k in range(N_LIN + 1)]
    mid = None
    if base is not None and lo <= base <= hi:
        mid = min(range(len(vs)), key=lambda k: abs(math.log(vs[k] / base)) if log else abs(vs[k] - base)); vs[mid] = base
    return [float('%.6g' % v) for v in vs], mid


def _sizes(st, ac, units):
    """every number of a state as the page shows it, in a fixed order: (group, size) with group 'v', 'q' or 'i'"""
    out = [('v', _mag(st['v'][n], ac)) for n in sorted(st.get('v') or {})]
    out += [('q', _mag(x, ac, units[j] if j < len(units) else '')) for j, x in enumerate(st.get('q') or [])]
    out += [('i', _mag(x, ac)) for el in sorted(st.get('pins') or {}) for x in st['pins'][el]]
    return out


def bends(values, runs, log, room, ac=False, units=(), tol=0.02, finest=1.0 / 1500):
    """(2026-12-01) The page joins neighbouring states with straight lines, so a slider moves through continuous values. That is only
    right where the states lie close to a line: here each state is compared with the line through its two neighbours, for every
    number the page shows, and where one is off by more than tol of that number's own range over the control, the two intervals
    beside it are halved. Returns the values to compute next (at most room; none when every state is close enough). A resonance
    peak, a diode turning on, a transistor entering saturation get the extra states; a straight stretch gets none. Nothing here
    knows what kind of circuit it is. finest: an interval is not halved below this share of the whole range (a true jump, such as a
    comparator switching, would otherwise take all the room)."""
    n = len(values)
    if room <= 0 or n < 3:
        return []
    xs = [math.log(abs(v)) if log else v for v in values]; whole = abs(xs[-1] - xs[0]) or 1.0
    solved = lambda r: not r.get('extreme') and any(v is not None for v in (r.get('v') or {}).values())
    Z = [_sizes(r, ac, units) if solved(r) else None for r in runs]
    m = min([len(z) for z in Z if z] or [0]); span = []; top = {}
    for j in range(m):
        ys = [z[j][1] for z in Z if z and z[j][1] is not None]
        sp = max(ys) - min(ys) if len(ys) > 1 else 0.0; big = max([abs(y) for y in ys] or [0.0])
        # a number that moves by less than a hundredth of its own size over the whole control is not judged: the states carry five
        # digits, and on such a number their rounding alone looks like a bend (10.998, 10.999, 10.998)
        span.append(sp if sp > 1e-2 * big and sp > 1e-15 else 0.0)
        g = next((z[j][0] for z in Z if z), 'q'); top[g] = max(top.get(g, 0.0), span[-1])
    need = {}
    for i in range(1, n - 1):
        a, b, c = Z[i - 1], Z[i], Z[i + 1]
        if not (a and b and c):
            continue
        t = (xs[i] - xs[i - 1]) / ((xs[i + 1] - xs[i - 1]) or 1.0); worst = 0.0
        for j in range(m):
            g, ya = a[j]; yb, yc = b[j][1], c[j][1]
            if not span[j] or ya is None or yb is None or yc is None:
                continue
            if g != 'q' and span[j] < 1e-3 * top[g]:                            # a leakage current that moves by its own size: not a bend of the circuit
                continue
            if g == 'q' and units and units[j - sum(1 for z in a if z[0] == 'v')] == '\u00b0' and abs(yc - ya) > 180:
                continue                                                        # a phase passing +-180 degrees wraps; it does not bend
            worst = max(worst, abs(yb - (ya + (yc - ya) * t)) / span[j])
        if worst > tol:
            for k in (i - 1, i):
                if abs(xs[k + 1] - xs[k]) > 2 * finest * whole:
                    need[k] = max(need.get(k, 0.0), worst)
    new = []
    for k in sorted(need, key=lambda k: -need[k])[:room]:
        v = float('%.6g' % (math.copysign(math.sqrt(abs(values[k] * values[k + 1])), values[k]) if log else (values[k] + values[k + 1]) / 2))
        if min(values[k], values[k + 1]) < v < max(values[k], values[k + 1]):
            new.append(v)
    return sorted(set(new))


def conditions(text):
    """'v(n5) < 0.3 and i(vcc) > 1m' -> [(expr, op, number)], or None when it is not such a condition"""
    out = []
    for part in re.split(r'\s+and\s+|&&', str(text or ''), flags=re.I):
        m = WHEN.match(part)
        if not m or not EXPR_OK.match(m.group(1)):
            return None
        v = S.num(m.group(3) + m.group(4))
        if v is None:
            return None
        out.append((m.group(1).strip(), m.group(2), v))
    return out or None


def ac_freq(ana):
    """the frequency of 'ac lin 1 1k 1k', or None"""
    t = str(ana or '').split()
    return S.num(t[3]) if len(t) >= 5 and t[0].lower() == 'ac' else None


def prepare(circ, ana):
    """the plan checked against the netlist: {'point', 'controls', 'watch', 'plots', 'regions', 'exprs', 'report'}, or None when the
    circuit has no plan. report: what was left out and why (text for the record and the developer view)."""
    plan = circ.get('plan')
    if not isinstance(plan, dict):
        return None
    rep = []; els = {e['name'].lower(): e for e in S.parse(circ.get('explore_netlist') or circ.get('netlist') or '')}
    f0 = ac_freq(ana); controls = []; seen = set()
    for c in (plan.get('controls') or [])[:MAX_CONTROLS] if isinstance(plan.get('controls'), list) else []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get('id') or c.get('element') or 'c%d' % len(controls)); what = str(c.get('what') or 'value').lower()
        lo, hi = _num(c.get('min')), _num(c.get('max')); log = str(c.get('scale') or '').lower().startswith('log')
        if cid in seen:
            rep.append('%s: named twice' % cid); continue
        if lo is None or hi is None or not lo < hi:
            rep.append('%s: no range (min %r, max %r)' % (cid, c.get('min'), c.get('max'))); continue
        if log and lo <= 0:
            rep.append('%s: a logarithmic range must start above 0' % cid); continue
        if what.startswith('freq'):
            if f0 is None:
                rep.append('%s: a frequency control needs an AC analysis (this circuit: %s)' % (cid, ana)); continue
            base, name, unit, el = f0, 'f', 'Hz', None
        else:
            el = els.get(str(c.get('element') or '').lower())
            if el is None or el['value'] is None or el['letter'] not in 'RCLVI':
                rep.append('%s: %r is not an element with a value to change' % (cid, c.get('element'))); continue
            base, name, unit = el['value'], el['name'], S.UNIT.get(el['letter'], '')
        if base is not None and not lo <= base <= hi:                            # the book's value is always one of the steps
            lo, hi = min(lo, base), max(hi, base)
            if log and lo <= 0:
                log = False
        vs, mid = grid(lo, hi, log, base); seen.add(cid)
        controls.append({'id': cid, 'what': 'frequency' if el is None else 'value', 'element': name, 'unit': unit, 'log': log, 'values': vs, 'mid': mid,
                         'label': str(c.get('label_ko') or '')[:40] or None})

    def pairs(items, n):
        out = []
        for x in (items or [])[:n] if isinstance(items, list) else []:
            if isinstance(x, dict) and isinstance(x.get('expr'), str) and EXPR_OK.match(x['expr']):
                out.append({'symbol': str(x.get('symbol') or x['expr'])[:24], 'expr': x['expr'].strip()})
            elif isinstance(x, dict):
                rep.append('expression left out: %r' % (x.get('expr'),))
        return out
    watch = pairs(plan.get('watch'), 6); plots = []
    for p in (plan.get('plots') or [])[:4] if isinstance(plan.get('plots'), list) else []:
        if isinstance(p, dict) and str(p.get('control')) in seen:
            ys = pairs(p.get('y'), MAX_Y)
            if ys:
                plots.append({'control': str(p['control']), 'title': str(p.get('title_ko') or '')[:40] or None, 'y': ys})
        elif isinstance(p, dict):
            rep.append('curve left out: its control %r is not in the plan' % (p.get('control'),))
    regions = []
    for r in (plan.get('regions') or [])[:6] if isinstance(plan.get('regions'), list) else []:
        cond = conditions(r.get('when')) if isinstance(r, dict) else None
        if cond and r.get('label_ko'):
            regions.append({'label': str(r['label_ko'])[:28], 'when': cond})
        elif isinstance(r, dict):
            rep.append('region left out: %r is not a condition on measured values' % (r.get('when'),))
    exprs = list(dict.fromkeys([w['expr'] for w in watch] + [y['expr'] for p in plots for y in p['y']] + [e for r in regions for e, _, _ in r['when']]))
    return {'point': str(plan.get('point_ko') or '')[:160] or None, 'controls': controls, 'watch': watch, 'plots': plots, 'regions': regions,
            'exprs': exprs, 'report': rep}


def prepare_choices(circ):
    """(2026-12-01) A figure draws a switch in one position; until now the reading had no place for that, so the model wrote the
    switch as a resistor in the position it chose (closed, so that current flows) and the page showed a current through switches
    drawn open. The reading now says it: circ['choices'] =
        [{"id": "A", "label_ko": "스위치 A", "drawn": 0,
          "positions": [{"name_ko": "열림", "set": {"RA": "1G"}}, {"name_ko": "닫힘", "set": {"RA": "0.01"}}]}]
    A position sets the value of one or more elements (a changeover switch sets two; a logic input sets its source to 0 or 5 V);
    "drawn" is the position the figure shows, and the netlist is written in it. Nothing here knows what a switch is: this checks
    the list against the netlist. Returns (choices, report); a choice is {'id', 'label', 'drawn', 'names', 'sets': [{element:
    value}], 'elements'}. A choice is left out when an element does not exist or has no value, a value is not a number, the
    positions do not set the same elements, an element is in two choices, or the netlist is not in the drawn position."""
    raw = circ.get('choices'); rep = []; out = []
    if not isinstance(raw, list):
        return [], []
    base = {e['name'].lower(): e for e in S.parse(circ.get('netlist') or '')}
    more = {e['name'].lower(): e for e in S.parse(circ.get('explore_netlist') or '')} if circ.get('explore_netlist') else base
    taken = set()
    if len(raw) > MAX_CHOICES:
        rep.append('more than %d choices: the rest left out' % MAX_CHOICES)
    for c in raw[:MAX_CHOICES]:
        if not isinstance(c, dict):
            continue
        cid = str(c.get('id') or 'c%d' % len(out)); pos = []; why = None
        for q in c.get('positions') if isinstance(c.get('positions'), list) else []:
            st = q.get('set') if isinstance(q, dict) else None
            if not isinstance(st, dict) or not st:
                why = 'a position sets nothing'; break
            vals = {}
            for el, v in st.items():
                e = base.get(str(el).lower()); x = _num(v)
                if e is None or e['value'] is None or e['letter'] not in 'RCLVI' or str(el).lower() not in more:
                    why = '%r is not an element with a value to change' % (el,); break
                if x is None:
                    why = 'the value of %s is not a number (%r)' % (el, v); break
                vals[e['name']] = x
            if why:
                break
            pos.append({'name': str(q.get('name_ko') or '')[:16] or str(len(pos) + 1), 'set': vals})
        d = c.get('drawn')
        if not why and not 2 <= len(pos) <= 4:
            why = 'it needs 2 to 4 positions (it has %d)' % len(pos)
        if not why and any(set(q['set']) != set(pos[0]['set']) for q in pos):
            why = 'its positions do not set the same elements'
        if not why and any(el.lower() in taken for el in pos[0]['set']):
            why = 'an element is in two choices'
        if not why and (isinstance(d, bool) or not isinstance(d, int) or not 0 <= d < len(pos)):
            why = 'no drawn position (%r)' % (d,)
        if not why:
            off = [el for el, x in pos[d]['set'].items() if abs(base[el.lower()]['value'] - x) > 1e-6 * max(abs(x), abs(base[el.lower()]['value']), 1e-30)]
            if off:
                why = 'the netlist is not written in the drawn position (%s)' % ', '.join(off)
        if why:
            rep.append('choice %s: %s' % (cid, why)); continue
        taken |= {el.lower() for el in pos[0]['set']}
        out.append({'id': cid, 'label': str(c.get('label_ko') or cid)[:24], 'drawn': d, 'names': [q['name'] for q in pos], 'sets': [q['set'] for q in pos], 'elements': sorted(pos[0]['set'])})
    while out and math.prod(len(c['names']) for c in out) > MAX_COMBOS:
        rep.append('choice %s: left out, more than %d positions together' % (out[-1]['id'], MAX_COMBOS)); out.pop()
    return out, rep


def combos(choices):
    """every way to set the choices: tuples of position numbers, the first choice slowest; the page finds a tuple's place the same way"""
    out = [()]
    for c in choices:
        out = [t + (k,) for t in out for k in range(len(c['names']))]
    return out


def unit_for(expr, symbol):
    """the unit a value is shown with: from its expression (circuit_spice.unit_of); a symbol written as a ratio (v_o/v_i) measured
    as a plain voltage or current is a ratio to the 1 V or 1 A input, as the page already treats the values a book asks for"""
    u = S.unit_of(expr, symbol)
    return '' if '/' in str(symbol) and u in ('V', 'A') else u


def _mag(x, ac, unit=''):
    """the size of a packed value [re, im] as the page shows it: the real part of a DC value, a phase or a dB figure; the size of
    an AC signal"""
    if x is None:
        return None
    z = complex(x[0], x[1])
    return abs(z) if ac and unit not in ('°', 'dB') else z.real


def _moves(ys, floor=0.0):
    ys = [y for y in ys if y is not None]
    if len(ys) < 2:
        return False
    span = max(ys) - min(ys)
    return span > max(0.01 * max(abs(max(ys)), abs(min(ys))), floor)


def finish(P, Q, ac, runs_of, biased_runs=None, assumed=(), extra=()):
    """the plan against the results. runs_of: {control id: [state per step]} (a state as circuit_flow.solve gives it: 'v', 'pins',
    'q', 'flow'); Q: the expressions behind state['q']. Returns (knobs for the page, plan for the page). extra (2026-12-01): more states
    the page can show (the positions of the switches taken together); they count when a region is judged, and the plan carries the
    region of each as 'extra_regions'."""
    rep = list(P['report']); qi = {e: k for k, e in enumerate(Q)}; knobs = []; index = {}
    unit = {e: S.unit_of(e) for e in Q}
    val = lambda st, e: _mag((st.get('q') or [None] * len(Q))[qi[e]], ac, unit[e]) if e in qi else None
    for c in P['controls']:
        runs = runs_of.get(c['id']) or []; n = len(c['values'])
        if len(runs) != n:
            rep.append('%s: not computed' % c['id']); continue
        solved = [any(v is not None for v in (r.get('v') or {}).values()) for r in runs]
        a = c['mid'] if c['mid'] is not None and solved[c['mid']] else next((k for k in range(n) if solved[k]), None)
        if a is None:
            rep.append('%s: no step could be solved' % c['id']); continue
        lo = hi = a                                                             # the solved stretch around the book's value
        while lo > 0 and solved[lo - 1]:
            lo -= 1
        while hi < n - 1 and solved[hi + 1]:
            hi += 1
        if hi - lo + 1 < 5:
            rep.append('%s: only %d steps in a row could be solved' % (c['id'], hi - lo + 1)); continue
        if (lo, hi) != (0, n - 1):
            rep.append('%s: range cut to %g..%g (ngspice did not solve the rest)' % (c['id'], c['values'][lo], c['values'][hi]))
        rs = runs[lo:hi + 1]; vs = c['values'][lo:hi + 1]; mid = c['mid'] - lo if c['mid'] is not None and lo <= c['mid'] <= hi else None
        if mid is None:                                                         # the page starts every control at the book's value
            rep.append('%s: the book\'s own value is not among the steps that could be solved' % c['id']); continue
        shown = [[val(r, e) for r in rs] for e in P['exprs']]                    # what the plan wants to show
        nodes = [[_mag(r['v'].get(nd), ac) for r in rs] for nd in (rs[0].get('v') or {})]
        if not any(_moves(ys) for ys in (shown or nodes)):
            rep.append('%s: moving it changes none of the values the plan shows' % c['id']); continue
        index[c['id']] = len(knobs)
        knobs.append({'name': c['element'], 'label': c['label'], 'unit': c['unit'], 'log': c['log'], 'what': c['what'], 'values': vs, 'mid': mid,
                      'runs': rs, 'dcruns': (biased_runs or {}).get(c['id'], [None] * n)[lo:hi + 1] if biased_runs and biased_runs.get(c['id']) else None,
                      'assumed': str(c['element']).lower() in assumed, 'plan': True, 'id': c['id'], 'fine': True})
    # regions: the first whose condition holds names a step; one that is never or always true over every control says nothing
    OPS = {'<': lambda a, b: a < b, '<=': lambda a, b: a <= b, '>': lambda a, b: a > b, '>=': lambda a, b: a >= b}

    def holds(r, st):
        for e, op, v in r['when']:
            x = val(st, e)
            if x is None or not OPS[op](x, v):
                return False
        return True
    regions = []
    for r in P['regions']:
        truth = [holds(r, st) for k in knobs for st in k['runs']] + [holds(r, st) for st in extra]
        if truth and any(truth) and not all(truth):
            regions.append(r)
        else:
            rep.append('region "%s": %s over the whole range' % (r['label'], 'true' if truth and all(truth) else 'never true'))
    for k in knobs:
        k['regions'] = [next((r['label'] for r in regions if holds(r, st)), None) for st in k['runs']] if regions else None
    plots = []
    for p in P['plots']:
        if p['control'] not in index:
            continue
        k = knobs[index[p['control']]]; ys = []
        for y in p['y']:
            series = [val(st, y['expr']) for st in k['runs']]
            if any(v is None for v in series):
                rep.append('curve of %s: not every step has a value' % y['symbol'])
            elif not _moves(series):
                rep.append('curve of %s: it does not change over the range' % y['symbol'])
            else:
                ys.append({'symbol': y['symbol'], 'qi': qi[y['expr']], 'unit': unit_for(y['expr'], y['symbol'])})
        if ys:
            plots.append({'k': index[p['control']], 'title': p['title'], 'y': ys})
    watch = [{'symbol': w['symbol'], 'qi': qi[w['expr']], 'unit': unit_for(w['expr'], w['symbol']), 'target': None} for w in P['watch'] if w['expr'] in qi]
    return knobs, {'point': P['point'], 'plots': plots, 'watch': watch, 'regions': [r['label'] for r in regions], 'report': rep,
                   'extra_regions': [next((r['label'] for r in regions if holds(r, st)), None) for st in extra] if regions and extra else None}


# ---------------------------------------------------------------------------------------------------------------- the plan call
PLAN_PROMPT = """The first image is a circuit figure from a lecture or textbook page, as printed. The second image is the same figure with what a program read from it drawn over it: every part boxed with its name, the wires coloured by node. The program's reading as SPICE (one circuit per panel) is given below; ngspice solves it.

A student will explore each circuit on the page: a slider changes one thing, the currents and voltages on the figure follow, and a curve shows how a value changes along the slider. Decide, for each circuit, what is worth moving and watching so that the student sees what THIS figure is there to teach. The program will run ngspice for every step of every control; it only executes your plan and takes all numbers from ngspice.

Return only this JSON:
{"plans": [
  {"circuit": 0,
   "point_ko": "one Korean sentence in polite informal style (해요체): what the student should notice when moving the controls",
   "controls": [{"id": "vin", "what": "value", "element": "VBB", "min": 0, "max": 5, "scale": "linear", "label_ko": "입력 전압"},
                {"id": "f", "what": "frequency", "min": 10, "max": 1e6, "scale": "log", "label_ko": "주파수"}],
   "watch": [{"symbol": "I_C", "expr": "-i(VCC)"}],
   "plots": [{"control": "vin", "title_ko": "입력에 따른 V_C", "y": [{"symbol": "V_C", "expr": "v(n4)"}]}],
   "regions": [{"label_ko": "포화", "when": "v(n4) < 0.3"}]}
]}

Rules:
- One entry per circuit, "circuit" being its number below. A circuit with nothing worth moving gets "controls": [] (also every circuit whose analysis is "tran": the page already has a time slider for it).
- Controls: at most 3, the ones that carry the figure's point; fewer is better than a slider on everything. "value" changes the main value of one element of that circuit's netlist (a resistance, capacitance, inductance, or the DC value of a V or I source; when an "explore netlist" is given, the element must be in it). "frequency" changes the frequency of an AC analysis and is only for circuits whose analysis is "ac"; use it when something in the circuit depends on frequency. Give min and max as numbers in SI units (ohm, farad, henry, volt, ampere, hertz), a range a student would try that contains the value the figure gives; "scale" is "log" for ranges over more than two decades.
- Expressions are ngspice expressions over this circuit's own node and element names: v(n5), v(n2,n3), i(VNAME) for the current through a voltage source, @R1[i], @Q1[ic], @M1[id], vdb(n5), ph(v(n5)), and ratios such as v(n2)/v(n3). In an AC circuit a plain v(...) or i(...) is shown as the size of the signal; ph() is measured and compared in degrees and vdb() in dB, so write no unit in a symbol. When an explore netlist is given, an expression must work in both netlists: they share node names and source names, so prefer node voltages and source currents to a device's own quantities.
- "watch": up to 4 values to keep in view. "plots": at most one curve set per control, with 1 to 3 values on y that share a unit.
- "regions": named operating states the student should recognise (cut-off, active, saturation; below or above a corner frequency), each with a condition "expr < number" or "expr > number" on measured values, several joined by " and ". Numbers are plain or with SPICE suffixes (10u, 4.7k). Region labels are short (about 10 characters, no explanation in brackets). Leave "regions" empty when the circuit has no such states.
- A circuit that lists switches or inputs the student can throw needs no slider on them: the page shows every combination of their positions. Give it "regions" that name what those combinations do (the bulb is on, the output is 0) and a "watch" value that shows it; "controls" may be [].
- Korean for point_ko, label_ko, title_ko and region labels; symbols as the figure writes them (V_C, v_o/v_i).

The circuits:
%s"""


def describe(circuits):
    """the circuits as the plan question shows them"""
    out = []
    for i, c in enumerate(circuits):
        asked = ', '.join('%s = %s' % (a.get('symbol'), a.get('expr')) for a in (c.get('asked') or []) + (c.get('answers') or []) if isinstance(a, dict) and a.get('expr'))
        out.append('Circuit %d%s: %s\nanalysis: %s\nnetlist:\n%s%s%s' % (
            i, ' (panel %s)' % c['panel'] if c.get('panel') else '', c.get('title_ko') or '', c.get('analysis') or 'op', '\n'.join(S.lines_of(c.get('netlist'))),
            '\nexplore netlist (the sliders run on this one):\n' + '\n'.join(S.lines_of(c['explore_netlist'])) if c.get('explore_netlist') else '',
            '\nvalues the figure asks for or prints: ' + asked if asked else '') +
            ''.join('\nswitch or input the student can throw: %s (%s), positions %s, drawn: %s' % (ch['label'], ', '.join(ch['elements']), ' / '.join(ch['names']), ch['names'][ch['drawn']]) for ch in prepare_choices(c)[0]))
    return '\n\n'.join(out)


def plan_call(key, shown, drawn, circuits):
    """(2026-12-01, a trial) the model says what to move and watch in each circuit; the answer's plans go to circ['plan'] by number"""
    import pipeline2 as P2
    return P2.call(key, [shown, drawn], PLAN_PROMPT % describe(circuits), 'medium', 4000)


def attach(circuits, answer):
    """puts the plans of a plan call's answer on their circuits; returns how many were attached"""
    n = 0
    for p in (answer or {}).get('plans') or [] if isinstance(answer, dict) else []:
        if isinstance(p, dict) and isinstance(p.get('circuit'), int) and 0 <= p['circuit'] < len(circuits):
            circuits[p['circuit']]['plan'] = p; n += 1
    return n
