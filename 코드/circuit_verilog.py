# The logic-circuit route in Verilog (2026-11-28), the same split as the SPICE route for analog circuits:
#   the model judges   the drawn logic circuit as Verilog: gate primitives for drawn gates, small modules for drawn blocks (flip-flops,
#                      multiplexers, adders) with the behaviour the page gives, wires named after the program's nets, and the truth
#                      tables, Boolean expressions and state sequences the page prints
#   the code measures  Yosys (yowasp-yosys, pip only) checks and flattens the Verilog into its fixed set of one-bit cells ($_AND_,
#                      $_MUX_, $_DFF_P_ ...); this module evaluates those cells (no figure knowledge), makes the truth table or steps
#                      the clock, compares the printed tables and expressions (an expression is compiled the same way and compared on
#                      every input), and draws the reading back for the check call
import io, itertools, json, os, re, tempfile
import numpy as np

READ_PROMPT = '''The first image is a figure cut from a lecture or textbook page. The second image is the same figure after image processing: every wire net the program found is drawn in one colour and named (n1, n2, ...), and every ink group that touches wire ends is boxed and numbered (P1, P2, ...), with a coloured dot where it touches a net; a light grid gives pixel coordinates (numbers on the top and left edges, a line every 50 px). Small nets that only run inside a label or a symbol are noise. The last image is the whole page, for the truth tables, expressions and sequences in the text.

Write the logic circuit in Verilog, so that a logic synthesizer (Yosys) can compute it. Return only this JSON:
{
 "kind": "logic, or not_logic",
 "title_ko": "a short Korean title",
 "verilog": "module top(input A, input B, output Y); ... endmodule, then any module top instantiates",
 "nodes": {"A": ["n3"], "n5": ["n5", "n9"], "Y": ["n12"]},
 "parts": {"g1": "P5", "u1": "P9", "g4": null},
 "points": {"A": [[40, 120]], "n5": [[210, 150], [260, 180]], "Y": [[480, 200]], "VDD": [[300, 20]], "gnd": [[300, 560]]},
 "inputs": ["A", "B"],
 "outputs": ["Y"],
 "clock": null,
 "initial": {},
 "printed": {
  "truth_table": [{"in": {"A": 0, "B": 1}, "out": {"Y": 1}}],
  "expressions": [{"output": "Y", "verilog": "(A & B) | ~C", "as_printed": "Y = AB + C'"}],
  "sequence": [{"in": {"X": 1}, "out": {"Q1": 0, "Q0": 1}}]
 },
 "not_computed": null
}

Rules:
- One module named top for the circuit drawn. Its ports are the circuit's inputs and outputs, named as printed (A, B, Cin, S, Q0); its internal wires are named after the program's nets (n5). One-bit signals only.
- Each drawn gate is one gate primitive with an instance name, output first: and g1(n5, A, B); or, nand, nor, xor, xnor, not g3(n7, n5); buf. A bubble on an input is a not gate of its own (instance name ending in _b, part null).
- Each drawn block (flip-flop, latch, multiplexer, decoder, adder, register) is an instance of a module you write after top, with named connections, e.g. DFF u1(.clk(clk), .d(n7), .q(Q0)); its behaviour as the page describes it (a D flip-flop takes D on the rising clock edge unless the page shows otherwise; JK, T and SR flip-flops by their characteristic tables). Do not add parts that are not drawn.
- "nodes": for every port and wire of top, the program's nets drawn as that signal (joined at a junction or by labels of the same name). Every net a part touches must be listed.
- "parts": each instance name and the program's box (P#) of that part, or null when the program did not box it.
- "points": for every signal of top, and every other electrical node drawn (a supply, a ground, the node between two switches or transistors of a switch-level drawing), one or more (x, y) pixel positions in the second image, read from its grid, on that node's wire next to where it meets a part. The program cuts a net it drew as one where your points are on different nodes (a switch or transistor drawn as a box often joins its two ends in the second image), so give a point at each end of every drawn switch, transistor and gate.
- "clock": the clock input of a sequential circuit, else null. "initial": the flip-flop outputs' values before the first clock edge when the page gives them.
- "printed": what the page prints for this circuit, copied, not computed. Truth table rows; Boolean expressions rewritten as Verilog expressions over the port names (& | ^ ~), with the printed form in "as_printed"; a state sequence as rows of the inputs applied before each clock edge and the outputs after it. Empty lists if none.
- A figure with nothing to compute (a block diagram without behaviour, a timing diagram alone, an analog circuit): "not_computed" with the reason, and "verilog": null.'''


def read_call(key, shown, tagged, page_png):
    import pipeline2 as P2
    imgs = [shown, tagged] + ([page_png] if page_png else [])
    return P2.call(key, imgs, READ_PROMPT, 'medium', 9000)


CHECK_PROMPT = '''The first image is a logic circuit figure cut from a lecture or textbook page, as printed. The second image is what a program read from it, drawn over the same figure: every gate or block it read is boxed with its instance name and type ("g1 nand", "u1 DFF"); the wires are coloured by signal (wires of one colour are one signal; wires left grey were not read as part of the circuit), and a part's coloured dots show which signal each of its pins is on, marked "out" for an output pin and with the port name for a block's pins (d, clk, q).

Check the reading against the printed figure. Return only this JSON:
{"wrong_parts": [{"part": "g2 nor", "problem": "the printed gate is an OR"}], "missing_parts": ["the inverter on input B"], "wrong_nodes": [{"where": "...", "problem": "two different signals share a colour, or one signal has two colours, or a pin is on the wrong signal, or an output pin is marked as an input"}], "verdict": "right or wrong", "note": "one short phrase"}

"verdict" is "right" only if every gate and block of the drawn circuit is read with the right type, every input bubble is kept, and every pin is on the right signal. Labels and a lecturer's marks are not parts.

Notes from the program (part of what you check):
%s'''


def check_call(key, shown, drawn, notes='- none'):
    import pipeline2 as P2
    return P2.call(key, [shown, drawn], CHECK_PROMPT % notes, 'medium', 3000)


# ---------------------------------------------------------------------------------------------------------------- Yosys
def synth(verilog, top='top'):
    """Yosys reads the Verilog: the hierarchy as written (for the ports) and the flattened one-bit cells (for computing).
    Returns {'ok', 'error', 'ports', 'eval': top module of the flattened netlist, 'modules': the written modules}"""
    import yowasp_yosys
    d = tempfile.mkdtemp(prefix='ys_'); src = os.path.join(d, 'c.v').replace('\\', '/'); io.open(src, 'w', encoding='utf-8').write(verilog or '')
    s_, e_, log = [os.path.join(d, x).replace('\\', '/') for x in ('s.json', 'e.json', 'log.txt')]
    script = 'read_verilog %s; hierarchy -check -top %s; proc; opt_clean; write_json %s; flatten; proc; techmap; opt -purge; write_json %s' % (src, top, s_, e_)
    try:
        rc = yowasp_yosys.run_yosys(['-q', '-l', log, '-p', script])
    except SystemExit as ex:
        rc = ex.code
    text = io.open(log, encoding='utf-8', errors='replace').read() if os.path.exists(log) else ''
    if rc != 0 or not os.path.exists(e_):
        err = [l for l in text.split('\n') if 'ERROR' in l or 'error' in l.lower()]
        return {'ok': False, 'error': ' '.join(err)[-400:] or 'yosys failed', 'log': text[-2000:]}
    S = json.load(io.open(s_, encoding='utf-8'))['modules']; E = json.load(io.open(e_, encoding='utf-8'))['modules'][top]
    warn = [l.strip() for l in text.split('\n') if 'Warning' in l][:6]
    return {'ok': True, 'error': '', 'warnings': warn, 'modules': S, 'eval': E,
            'ports': {k: (v['direction'], v['bits']) for k, v in E['ports'].items()}}


# ---------------------------------------------------------------------------------------------------------------- evaluating Yosys cells
GATE = {'$_BUF_': lambda p: p['A'], '$_NOT_': lambda p: 1 - p['A'], '$_AND_': lambda p: p['A'] & p['B'], '$_NAND_': lambda p: 1 - (p['A'] & p['B']),
        '$_OR_': lambda p: p['A'] | p['B'], '$_NOR_': lambda p: 1 - (p['A'] | p['B']), '$_XOR_': lambda p: p['A'] ^ p['B'],
        '$_XNOR_': lambda p: 1 - (p['A'] ^ p['B']), '$_ANDNOT_': lambda p: p['A'] & (1 - p['B']), '$_ORNOT_': lambda p: p['A'] | (1 - p['B']),
        '$_MUX_': lambda p: p['B'] if p['S'] else p['A'], '$_NMUX_': lambda p: 1 - (p['B'] if p['S'] else p['A']),
        '$_AOI3_': lambda p: 1 - ((p['A'] & p['B']) | p['C']), '$_OAI3_': lambda p: 1 - ((p['A'] | p['B']) & p['C']),
        '$_AOI4_': lambda p: 1 - ((p['A'] & p['B']) | (p['C'] & p['D'])), '$_OAI4_': lambda p: 1 - ((p['A'] | p['B']) & (p['C'] | p['D']))}
FF = re.compile(r'^\$_(DFF|DFFE|SDFF|SDFFE|SDFFCE|DLATCH)_([PN01]+)_$')


def flop(t):
    """a Yosys flip-flop or latch cell type -> {'kind', 'clk', 'rst', 'rval', 'en', 'sync'}; None for other cells"""
    m = FF.match(t)
    if not m:
        return None
    k, pol = m.group(1), m.group(2)
    if k == 'DLATCH':
        return {'kind': 'latch', 'en': pol[0]}
    f = {'kind': 'ff', 'clk': pol[0], 'rst': None, 'rval': 0, 'en': None, 'sync': k.startswith('SDFF')}
    rest = pol[1:]
    if k in ('DFF', 'SDFF') and len(rest) == 2:
        f['rst'], f['rval'] = rest[0], int(rest[1])
    elif k == 'DFFE' and len(rest) == 1:
        f['en'] = rest[0]
    elif k in ('DFFE', 'SDFFE', 'SDFFCE') and len(rest) == 3:
        f['rst'], f['rval'], f['en'] = rest[0], int(rest[1]), rest[2]
    elif rest:
        return None
    return f


def cells_of(E):
    """the flattened cells as [{'type', 'conn': {port: bit}}] (bits are ints or the strings '0', '1'); unknown cell types listed"""
    out, unknown = [], []
    for name, c in E['cells'].items():
        t = c['type']
        if t == '$scopeinfo':
            continue
        if t not in GATE and not flop(t):
            unknown.append(t); continue
        out.append({'type': t, 'conn': {p: b[0] for p, b in c['connections'].items()}})
    return out, sorted(set(unknown))


def evaluate(cells, ins, state, prev=None):
    """one settled evaluation: ins {bit: 0/1}, state {Q bit: 0/1}, prev: the values the circuit held before (a latch or a flip-flop
    built from gates keeps its state in its feedback loop, so it must settle from where it was, not from zeros). Returns {bit: 0/1},
    or None when the logic does not settle (an oscillating loop)"""
    v = dict(prev or {}); v.update(ins); v.update(state); v['0'] = 0; v['1'] = 1
    val = lambda b: v.get(b, 0) if not isinstance(b, str) else (1 if b == '1' else 0)
    # event driven: a cell whose output changes passes the change on at once (last in, first out). Updating every cell from the old
    # values made a NAND latch (a NAND is an AND and a NOT after Yosys) flip Q and Q' together for ever (2026-11-29).
    fan = {}
    for k, c in enumerate(cells):
        for p, b in c['conn'].items():
            if p not in ('Y', 'Q'):
                fan.setdefault(b, []).append(k)
    stack = list(range(len(cells)))[::-1]; queued = set(stack); budget = 60 * len(cells) + 50
    while stack:
        budget -= 1
        if budget < 0:
            return None
        k = stack.pop(); queued.discard(k); c = cells[k]; t = c['type']
        if t in GATE:
            y = GATE[t]({p: val(b) for p, b in c['conn'].items() if p != 'Y'}); b = c['conn']['Y']
        else:
            f = flop(t)
            if f['kind'] != 'latch':
                continue
            act = val(c['conn']['E']) == (1 if f['en'] == 'P' else 0); b = c['conn']['Q']
            y = val(c['conn']['D']) if act else v.get(b, 0)
        if v.get(b) != y:
            v[b] = y
            for j in fan.get(b, []):
                if j not in queued:
                    stack.append(j); queued.add(j)
    if any(c['type'] not in GATE and flop(c['type'])['kind'] == 'ff' and c['conn']['Q'] not in v for c in cells):
        for c in cells:
            if c['type'] not in GATE and flop(c['type'])['kind'] == 'ff':
                v.setdefault(c['conn']['Q'], 0)
    return v


def clock_edge(cells, v):
    """the next state at one active clock edge, from the settled values v: {Q bit: 0/1}"""
    val = lambda b: v.get(b, 0) if not isinstance(b, str) else (1 if b == '1' else 0)
    nxt = {}
    for c in cells:
        f = flop(c['type'])
        if not f or f['kind'] != 'ff':
            continue
        q = c['conn']['Q']; d = val(c['conn']['D'])
        on = lambda pin, pol: val(c['conn'][pin]) == (1 if pol == 'P' else 0)
        if f['rst'] and on('R', f['rst']):
            nxt[q] = f['rval']
        elif f['en'] and not on('E', f['en']):
            nxt[q] = val(q)
        else:
            nxt[q] = d
    return nxt


def has_loop(cells):
    """a feedback loop through gates (a latch or a flip-flop drawn as gates)"""
    drv = {}
    for k, c in enumerate(cells):
        if c['type'] in GATE:
            drv[c['conn']['Y']] = k
    nxt = {k: [drv[b] for p, b in c['conn'].items() if p != 'Y' and b in drv] for k, c in enumerate(cells) if c['type'] in GATE}
    seen, stack = {}, []

    def visit(k):
        seen[k] = 1
        for j in nxt.get(k, []):
            if seen.get(j) == 1 or (j not in seen and visit(j)):
                return True
        seen[k] = 2
        return False
    return any(k not in seen and visit(k) for k in nxt)


class Circuit:
    """the evaluated circuit: names of one-bit signals and their bits, inputs, outputs, flops. A circuit is sequential when Yosys
    found flip-flops, or when it has a clock input and a feedback loop through gates (a flip-flop drawn as NAND gates)."""
    def __init__(self, Y, clock=None):
        E = Y['eval']; self.cells, self.unknown = cells_of(E)
        self.bit = {k: v['bits'][0] for k, v in E['netnames'].items() if len(v['bits']) == 1 and '.' not in k}
        self.ins = [k for k, (d, b) in Y['ports'].items() if d == 'input' and len(b) == 1]
        self.outs = [k for k, (d, b) in Y['ports'].items() if d == 'output' and len(b) == 1]
        self.clock = clock if clock in self.ins else None
        self.qbits = [c['conn']['Q'] for c in self.cells if flop(c['type']) and flop(c['type'])['kind'] == 'ff']
        self.loops = has_loop(self.cells)
        self.gate_seq = bool(self.clock) and not self.qbits and self.loops
        self.sequential = bool(self.qbits) or self.gate_seq
        self.data_ins = [i for i in self.ins if i != self.clock]

    def settle(self, inv, state, prev=None):
        return evaluate(self.cells, {self.bit[k]: int(inv.get(k, 0)) for k in self.ins}, state, prev)

    def table(self, limit=10):
        """the truth table of a combinational circuit: (inputs, outputs, rows) or None"""
        if self.sequential or len(self.data_ins) > limit:
            return None
        rows = []
        for combo in itertools.product((0, 1), repeat=len(self.data_ins)):
            v = self.settle(dict(zip(self.data_ins, combo)), {})
            rows.append(list(combo) + ([v[self.bit[o]] if v else None for o in self.outs]))
        return self.data_ins, self.outs, rows

    def start(self, initial=None):
        """the state before the first clock: flip-flop outputs 0 or as the page gives them"""
        st = {b: 0 for b in self.qbits}; cur = {}
        for k, x in (initial or {}).items():
            if k in self.bit:
                if self.bit[k] in st:
                    st[self.bit[k]] = int(x)
                cur[self.bit[k]] = int(x)
        return st, cur

    def step(self, row, st, cur):
        """one clock pulse with the inputs of row: (state, values, outputs or None). Gate-built flip-flops: the clock goes 0, 1, 0 and
        the circuit settles from its previous values each time; Yosys flip-flops: the cells take their D at the edge."""
        row = {k: int(x) for k, x in row.items() if k != self.clock}
        if self.qbits:
            v = self.settle(dict(row, **({self.clock: 0} if self.clock else {})), st, cur)
            if v is None:
                return st, cur, None
            st = clock_edge(self.cells, v); v2 = self.settle(row, st, v)
        else:
            v2 = cur
            for c in (0, 1, 0):
                v2 = self.settle(dict(row, **{self.clock: c}), {}, v2) if v2 is not None else None
            if v2 is None:
                return st, cur, None
        return st, v2, {o: v2[self.bit[o]] for o in self.outs}

    def run(self, seq, initial=None):
        """a clocked sequence: rows of inputs applied before each pulse; returns the outputs after each pulse"""
        st, cur = self.start(initial); out = []
        if self.gate_seq and seq:
            cur = self.settle(dict(seq[0], **{self.clock: 0}), {}, cur) or cur
        for row in seq:
            st, cur, o = self.step(row, st, cur); out.append(o)
        return out


def compare(C, printed, initial=None):
    """the page's truth table rows, expressions and state sequence against the circuit: [{'what', 'symbol', 'printed', 'match', 'why'}].
    For a sequential circuit a table row is one clock pulse from the start (outputs named among the row's inputs are the state
    before it), and an expression is the next state: compared after one pulse on every input row and from both starting states."""
    res = []
    P = printed or {}
    fmt = lambda d: ', '.join('%s=%s' % kv for kv in d.items())
    for row in P.get('truth_table') or []:
        if not isinstance(row, dict):
            continue
        ins, outs = row.get('in') or {}, row.get('out') or {}
        miss = [k for k in list(outs) + list(ins) if k not in C.bit]
        if miss:
            res.append({'what': 'truth table', 'symbol': fmt(ins), 'printed': fmt(outs), 'match': None, 'why': 'names not in the circuit: %s' % miss}); continue
        if C.sequential:
            state = {k: x for k, x in ins.items() if k in C.outs}
            g = C.run([{k: x for k, x in ins.items() if k in C.ins}], dict(initial or {}, **state))[0]
            got = {k: g[k] for k in outs if k in g} if g else None
        else:
            v = C.settle({k: int(x) for k, x in ins.items()}, {})
            got = {k: v[C.bit[k]] for k in outs} if v else None
        res.append({'what': 'truth table', 'symbol': fmt(ins), 'printed': fmt(outs), 'solved': fmt(got) if got else None,
                    'match': None if not got or len(got) < len(outs) else all(int(outs[k]) == got[k] for k in outs)})
    for ex in P.get('expressions') or []:
        if not isinstance(ex, dict) or not ex.get('verilog') or ex.get('output') not in C.outs:
            continue
        r = {'what': 'expression', 'symbol': ex.get('output'), 'printed': ex.get('as_printed') or ex.get('verilog'), 'match': None}
        used = sorted(set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', ex['verilog'])))
        state_used = [u for u in used if u in C.outs] if C.sequential else []
        if any(u not in C.data_ins and u not in state_used for u in used):
            r['why'] = 'the expression uses names that are not inputs: %s' % [u for u in used if u not in C.data_ins and u not in state_used]; res.append(r); continue
        names = C.data_ins + [u for u in state_used if u not in C.data_ins]
        Y = synth('module top(%s, output F); assign F = %s; endmodule\n' % (', '.join('input %s' % i for i in names), ex['verilog']))
        if not Y['ok']:
            r['why'] = 'expression did not compile: %s' % Y['error'][:120]; res.append(r); continue
        B = Circuit(Y)
        starts = [{o: s0 for o in C.outs} for s0 in (0, 1)] if C.sequential else [{}]
        # a next-state equation of a flip-flop leaves out its control inputs (Q(t+1) = D holds while Reset is inactive): for a
        # sequential circuit the inputs the expression does not name may be held at one fixed value, the one that makes it hold
        free = [i for i in C.data_ins if i not in used] if C.sequential else []
        holds = [dict(zip(free, a)) for a in itertools.product((0, 1), repeat=len(free))] if len(free) <= 4 else [{}]
        best = None
        for hold in holds:
            bad = n = 0
            for s0 in starts:
                for combo in itertools.product((0, 1), repeat=len(C.data_ins)):
                    row = dict(zip(C.data_ins, combo))
                    if any(row[k] != x for k, x in hold.items()):
                        continue
                    n += 1
                    if C.sequential:
                        g = C.run([row], s0)[0]; a = g[ex['output']] if g else None
                    else:
                        v = C.settle(row, {}); a = v[C.bit[ex['output']]] if v else None
                    vb = B.settle(dict(row, **{u: s0.get(u, 0) for u in state_used}), {})
                    if a is None or vb is None or a != vb[B.bit['F']]:
                        bad += 1
            if best is None or bad < best[0]:
                best = (bad, n, hold)
            if bad == 0:
                break
        bad, n, hold = best
        cond = (' (%s일 때)' % ', '.join('%s=%d' % kv for kv in hold.items())) if hold else ''
        r['match'] = bad == 0; r['solved'] = ('differs on %d of %d cases' % (bad, n) if bad else 'same on every case (%d)' % n) + cond
        res.append(r)
    seq = [s for s in P.get('sequence') or [] if isinstance(s, dict)]
    if seq:
        got = C.run([{k: int(x) for k, x in (s.get('in') or {}).items() if k in C.ins} for s in seq], initial)
        for k, (s, g) in enumerate(zip(seq, got)):
            want = {o: int(x) for o, x in (s.get('out') or {}).items() if o in C.outs}
            res.append({'what': 'sequence', 'symbol': 'step %d' % (k + 1), 'printed': json.dumps(s.get('out')), 'solved': json.dumps(g),
                        'match': None if g is None or not want else all(g[o] == x for o, x in want.items())})
    return res


# ---------------------------------------------------------------------------------------------------------------- drawing back
PRIM = ('and', 'nand', 'or', 'nor', 'xor', 'xnor', 'not', 'buf')


def instances(verilog, modules):
    """the instances of module top as written: [{'name', 'type', 'pins': [(pin, signal, 'out'|'in')]}]. Gate primitives: output first.
    Block instances: named connections, pin directions from the module Yosys read."""
    m = re.search(r'module\s+top\b(.*?)endmodule', verilog or '', re.S)
    body = re.sub(r'//[^\n]*|/\*.*?\*/', '', m.group(1) if m else '', flags=re.S)
    out = []
    for st in body.split(';'):
        st = st.strip()
        g = re.match(r'^(and|nand|or|nor|xor|xnor|not|buf)\s*(?:#\S+\s*)?(\w+)?\s*\((.*)\)$', st, re.S)
        if g:
            sig = [x.strip() for x in g.group(3).split(',')]
            out.append({'name': g.group(2) or '', 'type': g.group(1), 'pins': [('out', sig[0], 'out')] + [('in', s, 'in') for s in sig[1:]]}); continue
        b = re.match(r'^(\w+)\s+(\w+)\s*\((.*)\)$', st, re.S)
        if b and b.group(1) in modules and b.group(1) != 'top':
            ports = modules[b.group(1)].get('ports') or {}
            pins = [(p, s_.strip(), 'out' if (ports.get(p) or {}).get('direction') == 'output' else 'in')
                    for p, s_ in re.findall(r'\.(\w+)\s*\(\s*([^)]*?)\s*\)', b.group(3))]
            out.append({'name': b.group(2), 'type': b.group(1), 'pins': pins})
    return out


def signal_of(A):
    """{program net: Verilog signal}"""
    out = {}
    for sig, nets in (A.get('nodes') or {}).items():
        for n in nets if isinstance(nets, list) else [nets]:
            out[str(n)] = str(sig)
    return out


def draw(im, R, A, insts, path):
    import cv2
    import circuit_cv as CC, circuit_spice as S
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    o = cv2.cvtColor(((0.35 + 0.65 * a) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    th = max(2, R['stroke'] + 1); fs = max(0.45, min(R['W'], R['H']) / 900.0)
    box = {p['tag']: p for p in R['parts']}; smap = signal_of(A); colours = {}
    for k, sg in enumerate(sorted(set(smap.values()))):
        colours[sg] = CC.PALETTE[k % len(CC.PALETTE)][::-1]
    segs = S.node_segs(R, smap)
    for s_ in R['segs']:
        if s_['net'] in smap:
            x0, y0, x1, y1 = [int(round(v)) for v in s_['p']]; cv2.line(o, (x0, y0), (x1, y1), colours[smap[s_['net']]], th + 2)
    placed = []

    def text(t, x, y, col=(20, 20, 20), sc=0.8):
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs * sc, 2); y = max(y, h + 2)
        for _ in range(12):
            if not any(x < q[2] and x + w > q[0] and y - h < q[3] and y > q[1] for q in placed):
                break
            y += h + 6
        placed.append((x, y - h, x + w, y))
        cv2.putText(o, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs * sc, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs * sc, col, 2, cv2.LINE_AA)
    tags = {str(k): v for k, v in (A.get('parts') or {}).items()}
    for ins in insts:
        b = box.get(tags.get(ins['name']))
        if not b:
            continue
        x0, y0, x1, y1 = [int(v) for v in b['box']]; cv2.rectangle(o, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (40, 40, 40), 1)
        text('%s %s' % (ins['name'], ins['type']), x0, y0 - 5)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; used = []
        for pin, sg, d in ins['pins']:
            q = next((q for q in b['terms'] if smap.get(q['net']) == sg and q['xy'] not in used), None)
            xy = q['xy'] if q else (S.nearest_on(segs[sg], cx, cy) if segs.get(sg) else None)
            if not xy:
                continue
            used.append(xy); x, y = int(xy[0]), int(xy[1])
            cv2.circle(o, (x, y), th + 4, colours.get(sg, (0, 0, 0)), -1); cv2.circle(o, (x, y), th + 4, (0, 0, 0), 1)
            lab = 'out' if (d == 'out' and pin == 'out') else (pin if pin != 'in' else '')
            if lab:
                text(lab, x + th + 5, y + th + 4, (0, 0, 160), 0.7)
    for sg, ss in segs.items():                                                   # the port names, so the check sees which wire is which input
        if sg in (A.get('inputs') or []) + (A.get('outputs') or []):
            x0, y0, x1, y1 = ss[0]
            text(sg, (x0 + x1) / 2, (y0 + y1) / 2 - th - 4, colours.get(sg, (0, 0, 0)), 0.7)
    cv2.imencode('.png', o)[1].tofile(path)
    return path


def check_notes(A, insts):
    out = []
    nb = [i['name'] for i in insts if not (A.get('parts') or {}).get(i['name'])]
    if nb:
        out.append('- Parts the program did not box are not drawn as boxes (an input bubble written as a not gate of its own, a gate the program did not box): ' + ', '.join(nb) + '. Judge them by the wires: their pins are still on their signals.')
    if A.get('not_computed'):
        out.append('- Left out on purpose, with the reason the reader gave: "%s". Judge whether the reason is true.' % A['not_computed'])
    return '\n'.join(out) or '- none'


def ink_runs(im, segs, boxes, min_px=4):
    """(2026-11-29) the printed wires themselves, per net, for the page to colour: every stroke of ink outside the parts' boxes that
    a net's traced segments touch, and no other net's. The tracer keeps only straight strokes above a length, so short leads into a
    gate or a junction stayed black and the drawing looked cut; colouring the connected ink shows each net as printed. A stroke that
    touches two nets (a crossing drawn without a dot) is left as printed. Returns {net: SVG path of horizontal pixel runs}."""
    import numpy as np
    from scipy import ndimage
    import circuit_cv as CC
    ink = CC.ink_of(im).copy(); H, W = ink.shape
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        ink[max(0, y0 + 1):max(0, y1), max(0, x0 + 1):max(0, x1)] = False          # the body of a gate, a latch, a label
    # where traced segments of two different nets cross (drawn without a dot), the printed ink is one blob joining both: cut it there
    # so each wire keeps its own colour up to the crossing
    r = 3
    for i, a in enumerate(segs):
        for b in segs[i + 1:]:
            if a['net'] == b['net']:
                continue
            (x1, y1, x2, y2), (x3, y3, x4, y4) = a['p'], b['p']
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-9:
                continue
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den; u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den
            if 0 <= t <= 1 and 0 <= u <= 1:
                cx, cy = int(round(x1 + t * (x2 - x1))), int(round(y1 + t * (y2 - y1)))
                ink[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = False
    lab, n = ndimage.label(ink, structure=np.ones((3, 3)))
    owner = {}
    for sg in segs:
        x0, y0, x1, y1 = sg['p']; m = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0, 1, max(2, m // 2)):
            x, y = int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if 0 <= y + dy < H and 0 <= x + dx < W and lab[y + dy, x + dx]:
                        owner.setdefault(int(lab[y + dy, x + dx]), set()).add(sg['net'])
    out = {}
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(n + 1)) if n else []
    for k, nets in owner.items():
        if len(nets) != 1 or sizes[k] < min_px:
            continue
        net = next(iter(nets)); ys, xs = np.nonzero(lab == k)
        rows = {}
        for y, x in zip(ys.tolist(), xs.tolist()):
            rows.setdefault(y, []).append(x)
        parts = []
        for y, row in rows.items():
            row.sort(); a = prev = row[0]
            for x in row[1:] + [None]:
                if x is not None and x == prev + 1:
                    prev = x; continue
                parts.append('M%d %.1fh%d' % (a, y + 0.5, prev - a + 1))
                if x is not None:
                    a = prev = x
        out.setdefault(net, []).append(''.join(parts))
    return {k: ''.join(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------- the page
def view_item(R, A, Y, C, cmp, rect, page, src, checked, image=None, bodies=None):
    import base64
    import pymupdf
    from PIL import Image
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=72, method=6)
    netpos = {}
    for n, ids in R['nets'].items():
        s = max((R['segs'][i] for i in ids), key=lambda s: abs(s['p'][2] - s['p'][0]) + abs(s['p'][3] - s['p'][1]))
        netpos[n] = [(s['p'][0] + s['p'][2]) / 2, (s['p'][1] + s['p'][3]) / 2]
    T = C.table()
    return {'kind': 'verilog', 'title': A.get('title_ko') or '논리회로', 'src': src, 'page': page.number + 1, 'page_w': page.rect.width, 'page_h': page.rect.height,
            'page_img': base64.b64encode(buf.getvalue()).decode(), 'rect': list(rect), 'W': R['W'], 'H': R['H'], 'stroke': R['stroke'],
            'segs': [{'net': s['net'], 'p': list(s['p'])} for s in R['segs']], 'netpos': netpos, 'parts': [],
            'cells': [{'t': c['type'], 'c': c['conn']} for c in C.cells], 'bit': C.bit, 'ins': C.data_ins, 'outs': C.outs, 'clock': C.clock,
            'qbits': C.qbits, 'gate_seq': C.gate_seq, 'signal': signal_of(A), 'initial': {C.bit[k]: int(v) for k, v in (A.get('initial') or {}).items() if k in C.bit},
            'table': T and {'ins': T[0], 'outs': T[1], 'rows': T[2]}, 'printed': cmp, 'verilog': A.get('verilog'), 'checked': checked,
            'ink': ink_runs(image, R['segs'], bodies if bodies else [q['box'] for q in R.get('parts') or []]) if image is not None else {}}   # the gate bodies cut out, not the wider part boxes


# ---------------------------------------------------------------------------------------------------------------- the route
def run_figure(key, pdf, page_no, rect, out, name, tell=lambda step, **info: None, prepared=None, bodies=None):
    """the logic route for one figure; tell(step, ...) reports 'read', 'solve' and 'check' as the other routes do. prepared: (shown,
    tagged, page_png, R, page) when the analog route already cut the figure. Opens when Yosys reads the Verilog, the check call says
    the drawing is right, and no printed table row, expression or sequence step disagrees."""
    import pymupdf
    import circuit_cv as CC, circuit_route as CRT, cvkit as K, figure_find as FF
    if prepared:
        shown, tagged, pp, R, page = prepared; why = ''
    else:
        shown, clean, why = CRT.cut(pdf, page_no, rect, out, name)
        R = CC.read(K.load(clean)); tagged = CC.draw_tags(K.load(shown), R, os.path.join(out, name + '_tags.png'), grid=True)
        page = pymupdf.open(pdf)[page_no - 1]; pp = FF.page_png(page, os.path.join(out, name + '_page.png'), 1500)
    a = read_call(key, shown, tagged, pp); usd = a['usd']; A = a['answer'] or {}
    rec = {'answer': A, 'cleaned': why, 'reading': {k: R[k] for k in ('segs', 'nets', 'parts', 'dots', 'circles', 'stroke', 'W', 'H')},
           'answer_raw': json.loads(json.dumps(A))}
    tell('read', usd=a['usd'], seconds=a['seconds'], answer=A, tagged=tagged)

    def res(opened, reason, html=None, fallback=None):
        return {'opened': opened, 'reason': reason, 'html': html, 'usd': usd, 'record': rec, 'fallback': fallback}
    if not A:
        return res(False, '논리회로 읽기 답을 읽지 못했습니다.')
    if not A.get('verilog'):
        tell('solve', ok=False, notes=['계산할 논리회로가 없다고 읽었습니다: %s' % (A.get('not_computed') or A.get('kind'))])
        return res(False, '계산할 논리회로가 없는 그림입니다(%s). 짚어 보기로 보여 줄 수 있습니다.' % (A.get('not_computed') or A.get('kind')), fallback='explain')
    if isinstance(A.get('points'), dict) and isinstance(A.get('nodes'), dict):   # cut nets the reading's points put on different nodes
        import wire_split as WS
        pts = [(str(k), xy) for k, v in A['points'].items() if isinstance(v, list) for xy in v]
        R, rep = WS.split_tables(R, [(A['nodes'], pts)])
        if rep:
            rec['split'] = {'report': rep, 'cut': R.get('cut'), 'nodes': A['nodes']}
            rec['reading'] = {k: R[k] for k in ('segs', 'nets', 'parts', 'dots', 'circles', 'stroke', 'W', 'H')}
    Y = synth(A['verilog'])
    if not Y['ok']:
        rec['yosys'] = Y.get('log'); tell('solve', ok=False, notes=['Yosys가 Verilog를 읽지 못했습니다: %s' % Y['error'][:200]])
        return res(False, '읽은 논리회로를 Yosys가 읽지 못했습니다: %s' % Y['error'][:160])
    C = Circuit(Y, A.get('clock'))
    if C.unknown:
        tell('solve', ok=False, notes=['아직 계산하지 않는 Yosys 셀: %s' % ', '.join(C.unknown)])
        return res(False, '아직 계산하지 않는 셀이 있습니다: %s' % ', '.join(C.unknown))
    cmp = compare(C, A.get('printed'), A.get('initial')); T = C.table()
    insts = instances(A['verilog'], Y['modules'])
    rec.update(yosys_warnings=Y.get('warnings'), compare=cmp, table=T, instances=insts)
    notes = ['Yosys 경고: %s' % w for w in Y.get('warnings') or []][:3]
    tell('solve', ok=True, netlist=[l for l in A['verilog'].split('\n') if l.strip()], ground=None, omega=None, notes=notes,
         compare=[{'symbol': '%s %s' % (x['what'], x['symbol']), 'printed': x['printed'], 'solved': x.get('solved'), 'match': x['match'], 'why': x.get('why')} for x in cmp],
         gates=insts)
    drawn = draw(K.load(shown), R, A, insts, os.path.join(out, name + '_reading.png'))
    notes_ = check_notes(A, insts); rec['check_notes'] = notes_
    c = check_call(key, shown, drawn, notes_); usd += c['usd']; Ck = c['answer'] or {}; rec['check'] = Ck
    tell('check', usd=c['usd'], seconds=c['seconds'], answer=Ck, drawn=drawn)
    if Ck.get('verdict') != 'right':
        return res(False, '다시 그린 논리회로가 검증을 통과하지 못했습니다: %s' % (Ck.get('note') or '이유 없음'))
    bad = [x for x in cmp if x['match'] is False]
    if bad:
        return res(False, '책에 적힌 값과 계산이 다릅니다: ' + ', '.join('%s %s' % (x['what'], x['symbol']) for x in bad[:4]))
    n_ok = sum(1 for x in cmp if x['match'])
    checked = '다시 그린 회로를 원본과 맞춰 확인했어요.' + (' 책의 표·식 %d개와도 일치해요.' % n_ok if n_ok else '')
    item = view_item(R, A, Y, C, cmp, rect, page, CRT.src_name(pdf), checked, image=K.load(shown), bodies=bodies)
    return res(True, checked, CRT.page_html([item]))
