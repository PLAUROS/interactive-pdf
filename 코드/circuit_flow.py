# Current flowing in the drawn wires (2026-11-28), for the circuit page: the first UI mockup showed the currents of a BJT circuit
# moving along its wires, and the user wants the circuit pages to look like that rather than like a table of sliders.
#   pin currents   every element pin gets a 0 V sense source in series (plain SPICE: the element's node is renamed and the source
#                  joins the two), so ngspice reports the current into every pin of every element, transistors and subcircuits
#                  included, at the book's values and at each slider step
#   wire currents  each node's drawn wires are a small graph (wire ends, T joints, the points where pins meet the wire); the pin
#                  currents leave it where the pins are, and Kirchhoff's current law gives the current in every wire piece (the
#                  least-norm flow, which on a tree of wires is the only one). Where a node's currents do not add up to zero on the
#                  drawing (a ground symbol drawn as several pieces, a pin the program could not place), the difference enters at a
#                  free wire end, the lowest one for ground.
import re
import numpy as np
import circuit_spice as S


def probe(netlist):
    """the netlist with a 0 V source in series with every pin of every top-level element: (deck, [(element, pin index, node, source)]).
    i(source) is the current from the node into that pin."""
    out, probes, depth, k = [], [], 0, 0
    for s in S.lines_of(netlist):
        low = s.lower()
        if low.startswith('.subckt'):
            depth += 1; out.append(s); continue
        if low.startswith('.ends'):
            depth = max(0, depth - 1); out.append(s); continue
        if s.startswith('.') or depth:
            out.append(s); continue
        tok = s.split(); L = tok[0][0].upper()
        if L == 'X':
            words = [t for t in tok[1:] if '=' not in t and t.lower() != 'params:']; n = max(0, len(words) - 1)
        elif L in S.PINS:
            n = len(S.PINS[L])
        else:
            out.append(s); continue
        for i in range(n):
            if 1 + i >= len(tok):
                break
            node = tok[1 + i]; new = '%s_pp%d' % (node, k); src = 'vpp%d' % k
            out.append('%s %s %s 0' % (src, node, new)); tok[1 + i] = new; probes.append((tok[0], i, node.lower(), src)); k += 1
        out.append(' '.join(tok))
    return '\n'.join(out), probes


def element_places(R, circ):
    """where each element and its pins are on the picture, as the drawing for the check call places them: {element (lower case):
    {'name', 'letter', 'box', 'pins': [[x, y, pin, node] or None per pin]}}"""
    nmap = S.node_of(circ); segs = S.node_segs(R, nmap); box = {p['tag']: p for p in R['parts']}
    tags = {str(k).lower(): v for k, v in (circ.get('parts') or {}).items()}; tol = 2 * R['stroke'] + 2
    els = S.parse(circ.get('netlist')); boxes = [box[tags[e['name'].lower()]]['box'] for e in els if tags.get(e['name'].lower()) in box]
    out = {}
    P = {str(k).lower(): v for k, v in (circ.get('pins') or {}).items()} if isinstance(circ.get('pins'), dict) else {}
    reach = 4 * R['stroke'] + 10                                               # as far as wire_split snaps a pin
    ok_xy = lambda xy: isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)
    for e in els:
        b = box.get(tags.get(e['name'].lower())); pins = [None] * len(e['nodes'])
        pos = P.get(e['name'].lower()) if isinstance(P.get(e['name'].lower()), list) else None
        if pos and any(ok_xy(xy) and segs.get(nd) for xy, nd in zip(pos, e['nodes'])):
            # (2026-11-29) the reading says where each pin is: every drawn pin there, on its node, the ground one too (a MOSFET with no
            # box had only two pins placed and its source current never reached the ground wires). A pin the reading leaves out
            # (null: a supply's ground end that is not drawn) stays out, and so does one that lands on no wire of its node.
            # (2026-12-01) The part boxes no longer place pins: over the 280 elements of the full run every drawn element had
            # coordinates and none fell back to its box (분야확장시험/규칙정리/replay_wire_rules.py; as it was: 보관/circuit_flow_2026-12-01.py).
            for i, (pin, node) in enumerate(zip(e['pins'], e['nodes'])):
                xy = pos[i] if i < len(pos) else None
                q = S.nearest_on(segs[node], xy[0], xy[1]) if segs.get(node) and ok_xy(xy) else None
                if q is not None and np.hypot(q[0] - xy[0], q[1] - xy[1]) <= reach:
                    pins[i] = [float(q[0]), float(q[1]), pin, node]
        else:                                                                    # no coordinates: an element the reading added, not drawn
            live = [(i, nd) for i, nd in enumerate(e['nodes']) if segs.get(nd)]
            if len(live) >= 2 and any(nd == '0' for _, nd in live):
                live = [x for x in live if x[1] != '0']
            if len(live) >= 2:
                (i1, n1), (i2, n2) = live[0], live[1]
                e1 = [(q[0], q[1]) for q in segs[n1]] + [(q[2], q[3]) for q in segs[n1]]
                e2 = [(q[0], q[1]) for q in segs[n2]] + [(q[2], q[3]) for q in segs[n2]]
                u, v = min(((u, v) for u in e1 for v in e2), key=lambda uv: (uv[0][0] - uv[1][0]) ** 2 + (uv[0][1] - uv[1][1]) ** 2)
                pins[i1] = [float(u[0]), float(u[1]), e['pins'][i1], n1]; pins[i2] = [float(v[0]), float(v[1]), e['pins'][i2], n2]
            elif live:
                i1, n1 = live[0]; fe = S.free_ends(segs[n1], tol, boxes); xy = fe[0] if fe else tuple(segs[n1][0][:2])
                pins[i1] = [float(xy[0]), float(xy[1]), e['pins'][i1], n1]
        out[e['name'].lower()] = {'name': e['name'], 'letter': e['letter'], 'kind': e['kind'], 'box': list(b['box']) if b else None, 'pins': pins,
                                  'rest': e['rest']}
    return out


def wire_graph(R, nmap, places):
    """the drawn wires of every node as a graph: {node: {'pts': [[x, y]], 'edges': [(a, b)], 'pin_at': {(element, pin index): vertex}}}"""
    tol = 2 * R['stroke'] + 2; G = {}
    segs_by = S.node_segs(R, nmap)
    for nd, segs in segs_by.items():
        pts = []

        def vid(x, y):
            for k, (u, v) in enumerate(pts):
                if abs(u - x) <= tol and abs(v - y) <= tol:
                    return k
            pts.append([float(x), float(y)]); return len(pts) - 1
        on = lambda p, x, y: (abs(p[1] - p[3]) < 1e-6 and abs(y - p[1]) <= tol and min(p[0], p[2]) - tol <= x <= max(p[0], p[2]) + tol) or \
                             (abs(p[0] - p[2]) < 1e-6 and abs(x - p[0]) <= tol and min(p[1], p[3]) - tol <= y <= max(p[1], p[3]) + tol)
        cand = [(p[0], p[1]) for p in segs] + [(p[2], p[3]) for p in segs]
        pin_at = {}
        for el, P in places.items():
            for i, q in enumerate(P['pins']):
                if q and q[3] == nd:
                    x, y = S.nearest_on(segs, q[0], q[1]); cand.append((x, y)); pin_at[(el, i)] = (x, y)
        for x, y in cand:
            vid(x, y)
        edges = set(); line = {}
        for p in segs:
            horiz = abs(p[1] - p[3]) < 1e-6
            on_seg = sorted({k for k, (x, y) in enumerate(pts) if on(p, x, y)}, key=lambda k: pts[k][0] if horiz else pts[k][1])
            for a, b in zip(on_seg, on_seg[1:]):
                if a != b:
                    edges.add((a, b)); line[(a, b)] = p
        G[nd] = {'pts': pts, 'edges': sorted(edges), 'pin_at': {k: vid(*xy) for k, xy in pin_at.items()}, 'line': line}
    return G


def flows(G, pin_cur, report=None, links=None):
    """the current in every wire piece: {node: [current from edge's first point to its second]} from pin_cur {(element, pin index):
    current from the node into the pin} (complex for AC).
    (2026-11-30) A node is one conductor even where its drawing is in pieces (a gap at a terminal circle or a junction dot, a few
    pixels past the joining tolerance, ground symbols drawn apart): its pieces are joined by hidden links across their smallest gaps
    (shortest first), so no current has to appear at an arbitrary wire end. Wire pieces conduct in proportion to 1/length. Whatever
    then does not add up comes from a pin the drawing does not place: on ground it enters at the ground symbol's lowest joint (a
    supply whose ground end is not drawn); on any other node the node is reported in report[node] as the share of its largest pin
    current that is unaccounted for, and the page leaves that node still rather than show a current the drawing cannot carry. A
    share below 0.1 % is the simulator's rounding (currents printed to 7 digits) and is spread where it does no harm. links, if given,
    gets the hidden links of each node as [(joint, joint)]."""
    out = {}
    for nd, g in G.items():
        pts = g['pts']; n = len(pts); d = np.zeros(n, dtype=complex)
        for key, v in g['pin_at'].items():
            if key in pin_cur and pin_cur[key] is not None:
                d[v] += pin_cur[key]
        E = [(a, b, 1.0 / max(1.0, float(np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])))) for a, b in g['edges']]
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for a, b, _ in E:
            parent[find(a)] = find(b)
        hidden = []
        gaps = sorted((float(np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])), a, b) for a in range(n) for b in range(a + 1, n))
        for gap, a, b in gaps:
            if find(a) != find(b):
                parent[find(a)] = find(b); hidden.append((a, b, 1.0 / max(1.0, gap)))
        if links is not None:
            links[nd] = [(a, b) for a, b, _ in hidden]
        f = np.zeros(len(g['edges']), dtype=complex)
        if n == 0:
            out[nd] = f; continue
        tot = d.sum(); big = np.abs(d).max(initial=0)
        if 0 < abs(tot) <= 1e-3 * big:                                          # rounding: taken out where the pins are, in proportion
            w = np.abs(d); d -= tot * w / w.sum()
        elif abs(tot) > 1e-18:
            if nd == '0':                                                        # into the ground symbol: its lowest joint (2026-11-29;
                ymax = max(p[1] for p in pts)                                    # an end of its bar sent the current sideways along it)
                deg = [0] * n
                for a, b, _ in E:
                    deg[a] += 1; deg[b] += 1
                low = [v for v in range(n) if pts[v][1] >= ymax - 6]
                d[max(low, key=lambda v: (deg[v], pts[v][1]))] -= tot
            else:
                if report is not None:
                    report[nd] = float(abs(tot) / max(big, 1e-30))
                out[nd] = None; continue
        L = np.zeros((n, n), dtype=complex)
        for a, b, w in E + hidden:
            L[a, a] += w; L[b, b] += w; L[a, b] -= w; L[b, a] -= w
        phi = np.linalg.lstsq(L, -d, rcond=None)[0]
        for k, (a, b, w) in enumerate(E):
            f[k] = (phi[a] - phi[b]) * w
        out[nd] = f
    return out


def target_of(expr):
    """what a printed value is measured on, for highlighting: ('node', n), ('element', name), or ('element', name, pin) when the
    expression is one terminal's current of a device (@q1[ib] -> ('element', 'q1', 'b'), the pin named as in circuit_spice.PINS)"""
    m = re.match(r'^\s*-?\s*v\(\s*([^,\s)]+)\s*(?:,\s*([^,\s)]+))?', str(expr or ''), re.I)
    if m:                                                                       # v(0, a): placed at a
        return ('node', (m.group(2) if m.group(1) == '0' and m.group(2) else m.group(1)).lower())
    m = re.search(r'@(\w+)\[\s*i(\w)\s*\]', str(expr or ''), re.I)
    if m:
        return ('element', m.group(1).lower(), m.group(2).lower())
    m = re.search(r'i\(\s*([^)\s]+)\s*\)|@(\w+)\[', str(expr or ''), re.I)
    if m:
        return ('element', (m.group(1) or m.group(2)).lower())
    return None


def pack(z):
    if z is None:
        return None
    z = complex(z)
    return [float('%.5g' % z.real), float('%.5g' % z.imag)]


def on_line(u, v, p):
    """a wire piece drawn on its own printed stroke (2026-11-29): its two ends are joint points shared with other strokes, kept
    within a few pixels, so a piece of a vertical wire could run slanted beside the printed one; both ends are put back on the
    stroke's line (x of a vertical stroke, y of a horizontal one)"""
    if not p:
        return [*u, *v]
    if abs(p[1] - p[3]) < 1e-6:
        return [u[0], p[1], v[0], p[1]]
    if abs(p[0] - p[2]) < 1e-6:
        return [p[0], u[1], p[0], v[1]]
    return [*u, *v]


GENERAL_STEPS = 41            # a general slider's states at most, the filled-in ones included
CHECK = None                  # a measurement hook (분야확장시험/연속값): called with every control's final values, states and the function that computes states


def circuit_view(R, circ, measured, steps=None):
    """everything the page needs for one circuit: wire pieces with their node, the current in each at the book's values and at each
    slider step, node voltages, the elements with their pins and pin currents, and the book's values as steps"""
    S.normalize(circ)
    nmap = S.node_of(circ); places = element_places(R, circ); G = wire_graph(R, nmap, places)
    ana = circ.get('analysis') or 'op'; temp = circ.get('temp'); ac = ana.startswith('ac')
    edges = [{'p': on_line(G[nd]['pts'][a], G[nd]['pts'][b], G[nd]['line'].get((a, b))), 'node': nd} for nd in sorted(G) for a, b in G[nd]['edges']]

    # the values the book prints or asks for, computed from their own expressions in every state the page can show (2026-11-30: the
    # page showed the voltage of the expression's first node, or the first pin's current, so v_ab read as v_a and a phase as a current)
    Q = list(dict.fromkeys([x['expr'] for x in measured['compare']] + [a['expr'] for a in measured['asked']]))
    base_pins = {e['name'].lower(): e['nodes'] for e in S.parse(circ.get('netlist') or '')}
    # (2026-12-01) the interaction plan the reading gave (circuit_plan): what to move and what to watch. Its expressions are tried
    # once at the book's values; only those ngspice evaluates are kept, so a wrong one cannot fail the circuit's own run.
    import circuit_plan as CP
    P = CP.prepare(circ, ana)
    if P and P['exprs']:
        got = S.run_many(probe(circ.get('netlist') or '')[0], ana, P['exprs'], [()], temp)['runs'][0]
        bad = [e for e in P['exprs'] if got.get(e) is None]
        if bad:
            P['report'] += ['expression not computed: %s' % e for e in bad]; keep = lambda xs: [x for x in xs if x['expr'] not in bad]
            P['watch'] = keep(P['watch']); P['plots'] = [dict(p, y=keep(p['y'])) for p in P['plots'] if keep(p['y'])]
            P['regions'] = [r for r in P['regions'] if not any(e in bad for e, _, _ in r['when'])]; P['exprs'] = [e for e in P['exprs'] if e not in bad]
        Q = list(dict.fromkeys(Q + P['exprs']))

    def solve(net, scen, how=None, series=0, hows=None):
        deck, probes = probe(net); nodes = sorted({n for e in S.parse(net) for n in e['nodes'] if n != '0'})
        ex = ['i(%s)' % p[3] for p in probes] + ['v(%s)' % n for n in nodes] + Q
        r = S.run_many(deck, how or ana, ex, scen, temp, series=series, analyses=hows)
        seq = r['runs']
        if series and r.get('times'):                                           # a transient over time: one state per time step
            seq = [{e: ys[k] for e, ys in r['runs'][0].items() if isinstance(ys, list) and k < len(ys)} for k in range(len(r['times']))]
        res = []
        for run in seq:
            pc = {}
            for el, i, node, src in probes:
                v = run.get('i(%s)' % src); pc[(el.lower(), i)] = v
            # (2026-11-30) the slider runs use explore_netlist, which may model a drawn device with other elements (X1 or DB + FB in
            # the book's version, Q1 with a real model here): the current into those elements at a node is the current into the
            # drawn device's pin on that node; it was dropped and the transistor's leads went dark on every step but the middle one
            gone = [(el, i, nd) for el, P in base_pins.items() if el not in {p[0].lower() for p in probes} for i, nd in enumerate(P)]
            if gone:
                new = [(p[0].lower(), p[1], p[2]) for p in probes if p[0].lower() not in base_pins]
                for nd in {g[2] for g in gone}:
                    tot = [pc[(el, i)] for el, i, n in new if n == nd and pc.get((el, i)) is not None]
                    tg = [(el, i) for el, i, n in gone if n == nd]
                    for key in tg:
                        pc[key] = sum(tot) / len(tg) if tot else None
            bad = {}; F = flows(G, pc, bad)
            res.append({'flow': [pack(F[e['node']][k]) if F[e['node']] is not None else None for e, k in edge_index(G)],
                        'unbalanced': {nd: round(x, 4) for nd, x in bad.items()},
                        'pins': {el: [pack(pc.get((el, i))) for i in range(len(P['pins']))] for el, P in places.items()},
                        'v': {n: pack(run.get('v(%s)' % n)) for n in nodes},
                        'q': [pack(degrees(e, run.get(e))) for e in Q]})
        return res, r['ok']
    base, ok = solve(circ.get('netlist') or '', [()])
    # a small-signal circuit drawn with its supplies (V_CC, a bias source): the book prints its DC values on the same figure, so the
    # DC operating point is worked out too (2026-11-29); the page shows DC on the wires and the signal beside it
    biased = ac and any(e['letter'] in 'VI' and dc_of(e) for e in S.parse(circ.get('netlist') or ''))
    dc = solve(circ.get('netlist') or '', [()], 'op')[0][0] if biased else None
    # (2026-12-01) a transient: the circuit at 41 instants from 0 to the end of the run, for the page's time slider (the page showed
    # only the last instant). The value sliders are left out for a transient: one value at a time over all instants is a later step.
    tr_ = ana.lower().split() if ana.lower().startswith('tran') else None
    frames, times = None, None
    if tr_ and len(tr_) > 2 and S.num(tr_[2]):
        frames = solve(circ.get('netlist') or '', [()], None, series=80)[0]    # 81 instants (41 until 2026-12-01); the page joins neighbours
        times = [k * S.num(tr_[2]) / 80 for k in range(len(frames))] if frames else None
    # (2026-12-01) the positions of the figure's switches (circuit_plan.prepare_choices), every combination computed: the page
    # shows the drawn position first and lets each switch be thrown. A circuit over time keeps its time slider only.
    choices, crep = CP.prepare_choices(circ); combos = dccombos = None
    if choices and frames:
        crep.append('a circuit over time has its time slider only'); choices = []
    if choices:
        netc = circ.get('explore_netlist') or circ.get('netlist') or ''
        sc = [tuple((el, v) for ch, k in zip(choices, t) for el, v in ch['sets'][k].items()) for t in CP.combos(choices)]
        combos = solve(netc, sc)[0]
        if not all(any(v is not None for v in (r_.get('v') or {}).values()) for r_ in combos):
            crep.append('not every combination of positions could be solved'); choices = []; combos = None
        elif biased:
            dccombos = solve(netc, sc, 'op')[0]
    held = {el.lower() for ch in choices for el in ch['elements']}
    els = S.parse(circ.get('explore_netlist') or circ.get('netlist') or '') if not frames else []
    knobs = [e for e in els if e['value'] and e['letter'] in 'RCLVI' and not (e['letter'] in 'VI' and ac and 'ac' in e['rest'].lower())
             and not (e['letter'] == 'V' and e['value'] == 0) and e['name'].lower() not in held]
    assumed = {str(a.get('element')).lower() for a in circ.get('assumed') or [] if isinstance(a, dict)}
    kn = []
    big0 = max([abs(complex(*x)) for P in base[0]['pins'].values() for x in P if x] + [0.0])

    def flag(runs):                                                             # (2026-11-30) a step whose currents are more than 1000 times
        for r_ in runs:                                                         # the book's (a source straight across a junction, x2.5:
            m_ = max([abs(complex(*x)) for P in r_['pins'].values() for x in P if x] + [0.0])   # 2400 GA) is out of any real range
            if big0 > 0 and m_ > 1e3 * big0:
                r_['extreme'] = True
        return runs
    units = [S.unit_of(e) for e in Q]

    def sweep(values, states, log, cap):
        """(2026-12-01) the states at values, and more of them where the states bend (circuit_plan.bends): the page joins neighbours
        with straight lines so that a slider moves through continuous values, and they must be close enough for that"""
        values = list(values); runs = states(values)
        for _ in range(3):
            new = CP.bends(values, runs, log, cap - len(values), ac, units)
            if not new:
                break
            both = sorted(zip(values + new, runs + states(new)), key=lambda t: t[0])
            values = [v for v, _ in both]; runs = [r for _, r in both]
        if CHECK:
            CHECK(values, runs, states, log, ac, units)
        return values, runs
    planview = None
    if P and P['controls'] and not frames:                                       # the plan's controls, one at a time
        net2 = circ.get('explore_netlist') or circ.get('netlist') or ''; runs_of, dcruns_of = {}, {}
        for c in P['controls']:
            book = c['values'][c['mid']] if c['mid'] is not None else None
            if c['what'] == 'frequency':
                st = lambda vs: solve(circ.get('netlist') or '', [() for _ in vs], hows=['ac lin 1 %.9g %.9g' % (f_, f_) for f_ in vs])[0]
            else:
                st = lambda vs, el=c['element']: flag(solve(net2, [((el, v),) for v in vs])[0])
            c['values'], runs_of[c['id']] = sweep(c['values'], st, c['log'], CP.MAX_STEPS)
            c['mid'] = c['values'].index(book) if book is not None else None
            if biased and c['what'] != 'frequency':
                dcruns_of[c['id']] = solve(net2, [((c['element'], v),) for v in c['values']], 'op')[0]
        kn, planview = CP.finish(P, Q, ac, runs_of, dcruns_of, assumed, extra=combos or ())
    elif P and choices:                                                          # no slider, but positions to throw: the plan's regions and values still apply
        kn, planview = CP.finish(P, Q, ac, {}, None, assumed, extra=combos or ())
    elif P:
        planview = {'point': P['point'], 'plots': [], 'watch': [], 'regions': [], 'report': P['report'] + (['a circuit over time has its time slider only'] if frames and P['controls'] else [])}
    if kn:                                                                       # the plan gave working controls: the page uses those
        knobs = []
    elif planview is not None and P['controls'] and not frames:
        planview['report'].append('no control of the plan could be used: the sliders are the general ones')
    if knobs:
        # (2026-12-01) the general sliders: each value from a quarter to four times the book's, 17 states evenly spaced on a
        # logarithmic scale (seven fixed multiples until now, and the numbers jumped from one to the next), more where the states
        # bend. All sliders are computed together: one ngspice run for the 17, then one per round of filling in.
        net2 = circ.get('explore_netlist') or circ.get('netlist') or ''
        fs = list(steps) if steps else [float('%.6g' % (0.25 * 16 ** (k / 16.0))) for k in range(17)]
        many = lambda Fs: flag(solve(net2, [((e['name'], e['value'] * f_),) for e, F_ in zip(knobs, Fs) for f_ in F_])[0])
        Fs = [list(fs) for _ in knobs]; got = many(Fs); Rs = [got[i * len(fs):(i + 1) * len(fs)] for i in range(len(knobs))]
        for _ in range(3):
            new = [CP.bends(Fs[i], Rs[i], True, GENERAL_STEPS - len(Fs[i]), ac, units) for i in range(len(knobs))]
            if not any(new):
                break
            more = many(new); o = 0
            for i, nf in enumerate(new):
                both = sorted(zip(Fs[i] + nf, Rs[i] + more[o:o + len(nf)]), key=lambda t: t[0]); o += len(nf)
                Fs[i] = [f_ for f_, _ in both]; Rs[i] = [r_ for _, r_ in both]
        if CHECK:
            for i in range(len(knobs)):
                CHECK(Fs[i], Rs[i], lambda vs, i=i: many([vs if j == i else [] for j in range(len(knobs))]), True, ac, units)
        dcruns = solve(net2, [((e['name'], e['value'] * f_),) for e, F_ in zip(knobs, Fs) for f_ in F_], 'op')[0] if biased else None
        o = 0
        for i, e in enumerate(knobs):
            kn.append({'name': e['name'], 'unit': S.UNIT.get(e['letter'], ''), 'assumed': e['name'].lower() in assumed, 'values': [e['value'] * f_ for f_ in Fs[i]],
                       'log': True, 'fine': True, 'mid': Fs[i].index(1.0), 'runs': Rs[i], 'dcruns': dcruns[o:o + len(Fs[i])] if dcruns else None})
            o += len(Fs[i])
    printed = []
    for x in measured['compare']:
        printed.append({'symbol': x['symbol'], 'printed': x['printed'], 'solved': pack(degrees(x['expr'], x['solved'])) if x['solved'] is not None else None,
                        'match': x['match'], 'why': x.get('why'), 'target': target_of(x['expr']), 'qi': Q.index(x['expr']), 'unit': S.unit_of(x['expr'], x['symbol']),
                        'at': x.get('at'), 'fixed': pack(degrees(x['expr'], x['solved'])) if x.get('at') is not None and x['solved'] is not None else None})
    asked = [{'symbol': a['symbol'], 'value': pack(degrees(a['expr'], a['value'])) if a['value'] is not None else None, 'target': target_of(a['expr']),
              'qi': Q.index(a['expr']), 'unit': S.unit_of(a['expr'], a['symbol']), 'at': a.get('at'),
              'fixed': pack(degrees(a['expr'], a['value'])) if a.get('at') is not None and a['value'] is not None else None} for a in measured['asked']]
    added = {str(a.get('element')).lower() for a in circ.get('added') or [] if isinstance(a, dict)}
    given = [{'name': e['name'], 'kind': e['kind'], 'text': e['rest'], 'assumed': e['name'].lower() in assumed, 'added': e['name'].lower() in added}
             for e in S.parse(circ.get('netlist'))]
    tran = ana.lower().split()[:3] if ana.lower().startswith('tran') else None   # (2026-11-30) a transient: values are at its last time
    return {'title': circ.get('title_ko') or circ.get('panel') or '회로', 'panel': circ.get('panel'), 'ac': ac, 'edges': edges, 'base': base[0], 'dc': dc,
            'tran_end': (S.num(tran[2]) if tran and len(tran) > 2 else None), 'frames': frames, 'times': times, 'fine': True,   # fine: states close enough to be joined (2026-12-01)
            'i_floor': current_floor(circ.get('netlist')),
            'elements': list(places.values()), 'knobs': kn, 'printed': printed, 'asked': asked, 'given': given, 'netlist': circ.get('netlist'),
            'explore': bool(circ.get('explore_netlist')), 'ok': ok, 'plan': planview,
            'choices': [{'id': ch['id'], 'label': ch['label'], 'drawn': ch['drawn'], 'names': ch['names'], 'elements': ch['elements']} for ch in choices],
            'combos': combos, 'dccombos': dccombos, 'choices_report': crep}


def degrees(expr, z):
    """ngspice gives a phase, ph(..), in radians; the page shows degrees"""
    if z is not None and S.unit_of(expr) == '°':
        return complex(z).real * 180.0 / np.pi
    return z


def dc_of(e):
    """the DC value of a source line: 'V1 a b 10', 'V1 a b dc 3 ac 1' -> 10, 3; 'V1 a b ac 1' -> 0"""
    t = (e.get('rest') or '').lower().split()
    if 'dc' in t and t.index('dc') + 1 < len(t):
        return S.num(t[t.index('dc') + 1]) or 0
    return (e.get('value') or 0) if not t or t[0] not in ('ac', 'sin(', 'pulse(') and not t[0].startswith(('ac', 'sin', 'pulse')) else 0


def current_floor(netlist):
    """(2026-11-29) the current below which a wire carries nothing, from the circuit's own scale: the largest source voltage over the
    smallest resistance (and the largest current source), times 1e-6. A switch drawn open is a 1e12-ohm resistor to ngspice and
    leaks 5e-12 A; the page used to scale the dots to the largest current in the circuit, so that leak ran at full speed."""
    els = S.parse(netlist or ''); vs, rs, cur = [], [], []
    for e in els:
        t = (e.get('rest') or '').lower().split()
        mags = []
        for k in ('dc', 'ac'):
            if k in t and t.index(k) + 1 < len(t):
                mags.append(abs(S.num(t[t.index(k) + 1]) or 0))
        if e['value'] is not None:
            mags.append(abs(e['value']))
        if e['letter'] == 'V':
            vs += mags
        elif e['letter'] == 'I':
            cur += mags
        elif e['letter'] == 'R' and e['value']:
            rs.append(abs(e['value']))
    scale = max([max(vs) / min(rs) if vs and rs else 0.0] + cur + [0.0])
    return max(1e-12, 1e-6 * scale) if scale > 0 else 1e-12


def edge_index(G):
    """(edge dict, index in its node's flow list) in the order circuit_view lists the edges"""
    for nd in sorted(G):
        for k, ab in enumerate(G[nd]['edges']):
            yield {'node': nd}, k
