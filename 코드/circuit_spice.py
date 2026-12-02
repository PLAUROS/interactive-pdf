# The circuit route in SPICE (2026-11-28). The model writes the circuit in SPICE, ngspice computes it. This replaces the home-made
# MNA solver and the part rules that grew around it (transistors not solved, one-terminal supplies dropped, panels mixed): what the
# figure means is the model's judgement, written in a standard language that a standard engine already knows (BJT, MOSFET, diode,
# op-amp macro models, dependent sources, AC). The code only knows SPICE syntax and measures the picture:
#   the model judges   the circuit of each panel as a SPICE netlist whose node names are the program's wire nets, the device models
#                      the page assumes, the values the page prints and where each is measured (an ngspice expression)
#   the code measures  the wires (circuit_cv), runs ngspice, compares the page's values, finds which values rest on a part with no
#                      printed value (by changing that part and seeing whether the value moves), sweeps each value for the sliders
#   a fresh call checks the netlist drawn back over the figure
import io, json, os, re, subprocess, tempfile
import numpy as np

# ngspice: the NGSPICE environment variable, the PATH, this Python's conda environment, or a conda environment named "spice" under
# the home folder (2026-12-01: no machine-specific path in the code)
import shutil as _sh, sys as _sys
_HOME = os.path.expanduser('~')
NGSPICE = os.environ.get('NGSPICE') or next((p for p in (
    _sh.which('ngspice_con'), _sh.which('ngspice'),
    os.path.join(_sys.prefix, 'Library', 'bin', 'ngspice_con.exe'), os.path.join(_sys.prefix, 'bin', 'ngspice'),
    os.path.join(_HOME, 'envs', 'spice', 'Library', 'bin', 'ngspice_con.exe'), os.path.join(_HOME, 'envs', 'spice', 'bin', 'ngspice'))
    if p and os.path.exists(p)), 'ngspice')

# pins per element letter, in SPICE order (SPICE syntax, not a figure rule)
PINS = {'R': ('1', '2'), 'C': ('1', '2'), 'L': ('1', '2'), 'D': ('A', 'K'), 'V': ('+', '-'), 'I': ('from', 'to'), 'B': ('+', '-'),
        'E': ('+', '-'), 'H': ('+', '-'), 'G': ('from', 'to'), 'F': ('from', 'to'), 'Q': ('C', 'B', 'E'), 'M': ('D', 'G', 'S', 'B'),
        'J': ('D', 'G', 'S'), 'S': ('1', '2'), 'W': ('1', '2')}
KIND = {'R': 'R', 'C': 'C', 'L': 'L', 'D': 'diode', 'V': 'V', 'I': 'I', 'B': 'B source', 'E': 'VCVS', 'H': 'CCVS', 'G': 'VCCS', 'F': 'CCCS',
        'Q': 'BJT', 'M': 'MOSFET', 'J': 'JFET', 'S': 'switch', 'W': 'switch', 'X': ''}
UNIT = {'R': 'Ω', 'C': 'F', 'L': 'H', 'V': 'V', 'I': 'A'}
SUFFIX = [('meg', 1e6), ('mil', 25.4e-6), ('t', 1e12), ('g', 1e9), ('k', 1e3), ('m', 1e-3), ('u', 1e-6), ('µ', 1e-6), ('μ', 1e-6),
          ('n', 1e-9), ('p', 1e-12), ('f', 1e-15)]


def lines_of(netlist):
    """SPICE lines without comments (* lines, ; and $ tails) and with + continuations joined"""
    out = []
    for raw in str(netlist or '').replace('\r', '').split('\n'):
        s = re.split(r'\s;|\s\$', ' ' + raw, 1)[0].strip()
        if not s or s.startswith('*'):
            continue
        if s.startswith('+') and out:
            out[-1] += ' ' + s[1:].strip()
        else:
            out.append(s)
    return out


def num(tok):
    """a SPICE number: '3k' 3000, '100meg', '6.9e-16', '10V' 10; None when the token is not a number"""
    m = re.match(r'^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)([a-zA-Zµμ]*)$', str(tok).strip())
    if not m:
        return None
    v, s = float(m.group(1)), m.group(2).lower()
    for k, f in SUFFIX:
        if s.startswith(k):
            return v * f
    return v


def subckt_ports(netlist):
    """{subcircuit name: [port names]} from the .subckt lines"""
    out = {}
    for s in lines_of(netlist):
        if s.lower().startswith('.subckt'):
            t = s.split()
            if len(t) > 1:
                out[t[1].lower()] = [x for x in t[2:] if '=' not in x and x.lower() != 'params:']
    return out


def parse(netlist):
    """the top-level element lines: [{'name', 'letter', 'kind', 'nodes', 'pins', 'rest', 'value', 'line'}]. 'value' is the main
    number of an R, C, L, or of a V or I with a plain DC value (what a slider can change), else None"""
    els, depth, ports = [], 0, subckt_ports(netlist)
    for s in lines_of(netlist):
        low = s.lower()
        if low.startswith('.subckt'):
            depth += 1; continue
        if low.startswith('.ends'):
            depth = max(0, depth - 1); continue
        if s.startswith('.') or depth:
            continue
        tok = s.split(); L = tok[0][0].upper()
        if L == 'X':
            words = [t for t in tok[1:] if '=' not in t and t.lower() != 'params:']
            nodes = words[:-1]; sub = words[-1].lower() if words else ''
            pins = (ports.get(sub) or ['p%d' % (i + 1) for i in range(len(nodes))])[:len(nodes)]
            kind = sub
        elif L in PINS:
            nodes = tok[1:1 + len(PINS[L])]; pins = PINS[L][:len(nodes)]; kind = KIND[L]
        else:
            continue
        rest = tok[1 + len(nodes):] if L != 'X' else tok[1 + len(nodes):]
        value = None
        if L in 'RCL' and rest:
            value = num(rest[0])
        elif L in 'VI':
            r = [x for x in rest if x.lower() not in ('dc',)]
            if len(rest) == 1 or (len(rest) == 2 and rest[0].lower() == 'dc'):
                value = num(r[0]) if r else None
        els.append({'name': tok[0], 'letter': L, 'kind': kind, 'nodes': [x.lower() for x in nodes], 'pins': list(pins), 'rest': ' '.join(rest),
                    'value': value, 'line': s})
    return els


NUMRE = r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)'


def run_many(netlist, analysis='op', exprs=(), scenarios=((),), temp=None, timeout=60, series=0, analyses=None):
    """ngspice in batch mode, once for several scenarios. analysis: 'op', or an AC line such as 'ac lin 1 1k 1k' (the values at that
    frequency). A scenario is a list of (element, value) changes made with 'alter' before the analysis and undone after it.
    Returns {'ok', 'runs': [{expr: float or complex}] one per scenario, 'error', 'log', 'deck'}. An expression that ngspice
    cannot evaluate is missing from its run.
    series (2026-12-01): for a transient ('tran TSTEP TSTOP ...'), the number of equal time steps to give every expression at,
    from 0 to TSTOP; each run then holds {expr: [value at each time]} and the result has 'times'. ngspice computes with the netlist's
    own step as the largest step and resamples (linearize).
    analyses (2026-12-01): an analysis line per scenario in place of the one analysis (a frequency control: one AC line per step)."""
    body = [l for l in lines_of(netlist) if not l.lower().startswith(('.end', '.control', '.endc', '.op', '.ac', '.tran', '.dc', '.print', '.probe', '.plot'))
            or l.lower().startswith('.ends')]
    exprs = list(dict.fromkeys(e for e in exprs if e)); base = {e['name'].lower(): e['value'] for e in parse(netlist)}
    ctl = ['.control', 'set noaskquit', 'save all ' + ' '.join(sorted({e for e in exprs if e.startswith('@')}))]
    times = None
    if series and analysis.lower().startswith('tran'):
        tk = analysis.split(); tstep, tstop = num(tk[1]), num(tk[2])
        if tstep and tstop:
            dt = tstop / int(series); times = [k * dt for k in range(int(series) + 1)]
            analysis = 'tran %.9g %.9g 0 %.9g%s\nlinearize' % (dt, tstop, min(tstep, dt), ' uic' if 'uic' in [x.lower() for x in tk[3:]] else '')
    for s, changes in enumerate(scenarios):
        for el, v in changes:
            ctl.append('alter %s = %.9g' % (el, v))
        ctl.append(analyses[s] if analyses else analysis)
        for k, e in enumerate(exprs):                                           # each print closed by its own marker (2026-11-30): the
            ctl += ['echo XQX%d_%d' % (s, k), 'print %s' % printable(e), 'echo XQXSTOP']   # next analysis's "TNOM = 27" was read as a transient value
        for el, v in changes:
            if base.get(el.lower()) is not None:
                ctl.append('alter %s = %.9g' % (el, base[el.lower()]))
    ctl += ['echo XQXEND', '.endc']
    text = 'figure circuit\n' + '\n'.join(body) + ('\n.temp %s' % temp if temp is not None else '') + '\n' + '\n'.join(ctl) + '\n.end\n'
    d = tempfile.mkdtemp(prefix='spice_'); f = os.path.join(d, 'c.cir'); io.open(f, 'w', encoding='utf-8').write(text)
    try:
        p = subprocess.run([NGSPICE, '-b', f], capture_output=True, text=True, timeout=timeout, encoding='utf-8', errors='replace')
    except Exception as ex:
        return {'ok': False, 'runs': [{} for _ in scenarios], 'error': 'ngspice did not run: %s' % ex, 'log': '', 'deck': text}
    out = p.stdout or ''; log = out + '\n' + (p.stderr or '')
    err = [l.strip() for l in log.split('\n') if re.search(r'error|singular|no convergence|unknown|fatal|could not|not found', l, re.I)
           and not re.search(r'warning|^\s*$', l, re.I)]
    runs = [{} for _ in scenarios]
    pieces = re.split(r'XQX(\d+)_(\d+)\s*\n', out)
    for i in range(1, len(pieces) - 2, 3):
        s, k, chunk = int(pieces[i]), int(pieces[i + 1]), pieces[i + 2].split('XQXSTOP')[0].split('XQXEND')[0]
        e = exprs[k]
        if times is not None:                                                    # the resampled transient: rows of "index value"
            ys = [float(v) for v in re.findall(r'^\s*\d+\s+' + NUMRE + r'\s*$', chunk, re.M)]
            if len(ys) >= 2:
                runs[s][e] = ys[:len(times)]
            continue
        rows = re.findall(r'^\s*\d+\s+' + NUMRE + r'\s+' + NUMRE + r'(?:\s*,\s*' + NUMRE + r')?\s*$', chunk, re.M)   # a vector (a table
        if re.search(r'^\s*Index\s', chunk, re.M) and rows:                    # with an Index column): its last point
            r = rows[-1]; runs[s][e] = complex(float(r[1]), float(r[2])) if r[2] else float(r[1]); continue
        m = re.search(r'=\s*' + NUMRE + r'\s*,\s*' + NUMRE, chunk)                 # complex: re, im
        if m:
            runs[s][e] = complex(float(m.group(1)), float(m.group(2))); continue
        m = re.search(r'=\s*' + NUMRE + r'\s*$', chunk, re.M)
        if m:
            runs[s][e] = float(m.group(1))
    ok = 'XQXEND' in out and not any(re.search(r'singular|no convergence|fatal', l, re.I) for l in err)
    return {'ok': ok, 'runs': runs, 'error': '; '.join(dict.fromkeys(err))[:500], 'log': log[-3000:], 'deck': text, 'times': times}


def printable(e):
    """an expression as ngspice can print it: a difference to ground, v(0,a) or v(a,0), is written -v(a) or v(a) (2026-11-30: v(0,n1)
    came back empty and the page showed "-")"""
    e = re.sub(r'v\(\s*0\s*,\s*([^,\s)]+)\s*\)', lambda m: '(-v(%s))' % m.group(1), e, flags=re.I)
    return re.sub(r'v\(\s*([^,\s)]+)\s*,\s*0\s*\)', lambda m: 'v(%s)' % m.group(1), e, flags=re.I)


def unit_of(expr, symbol=''):
    """the unit of a measured expression, from what it measures (2026-11-30, the page guessed it from the symbol's first letter):
    voltages v(..) -> V, currents i(..) and @dev[i..] -> A, a measurement over a measurement -> no unit (a gain), ph() -> degree,
    db() -> dB, a voltage over a current -> ohm. A voltage over a bare number is a current when the symbol names one (v(a,b)/4k for
    i_ab), else stays a voltage."""
    e = re.sub(r'\s+', '', str(expr or '')).lower()
    if re.match(r'^-?(c?ph|phase)\(', e):
        return '°'
    if re.match(r'^-?(db|vdb)\(', e):
        return 'dB'
    depth, parts, cur = 0, [], ''
    for ch in e:
        depth += ch == '('; depth -= ch == ')'
        if ch == '/' and depth == 0:
            parts.append(cur); cur = ''
        else:
            cur += ch
    parts.append(cur)
    kind = lambda t: ({'V'} if re.search(r'(^|[^a-z])v\(', t) else set()) | ({'A'} if re.search(r'(^|[^a-z])i\(|@\w+\[i', t) else set())
    k0 = kind(parts[0])
    if len(parts) > 1:
        rest = set().union(*[kind(t) for t in parts[1:]])
        if rest:                                                                # a gain; a voltage over a current is an impedance
            return 'Ω' if (k0, rest) == ({'V'}, {'A'}) else 'S' if (k0, rest) == ({'A'}, {'V'}) else ''
        if k0 == {'V'} and re.match(r'^\s*i', str(symbol or ''), re.I):
            return 'A'
    return next(iter(k0)) if len(k0) == 1 else ''


def run(netlist, analysis='op', exprs=(), temp=None):
    r = run_many(netlist, analysis, exprs, [()], temp)
    return {'ok': r['ok'], 'values': r['runs'][0], 'error': r['error'], 'log': r['log'], 'deck': r['deck']}


# ---------------------------------------------------------------------------------------------------------------- the model call
READ_PROMPT = '''The first image is a figure cut from a lecture or textbook page. The second image is the same figure after image processing: every wire net the program found is drawn in one colour and named (n1, n2, ...), and every ink group that touches wire ends is boxed and numbered (P1, P2, ...), with a coloured dot where it touches a net; a light grid gives pixel coordinates (numbers on the top and left edges, a line every 50 px). Small nets that only run inside a label, a symbol or a lecturer's mark are noise. The last image is the whole page, for the values, the assumptions and the worked answers in the text.

Write the circuit in SPICE, so that a circuit simulator (ngspice) can compute it. Return only this JSON:
{
 "kind": "analog, logic, block_diagram or not_a_circuit",
 "title_ko": "a short Korean title",
 "circuits": [
  {"panel": "(b), or null when the figure has one circuit",
   "title_ko": "a short Korean title, e.g. 직류 해석 회로",
   "nodes": {"0": ["n21", "n22"], "n6": ["n6", "n20"]},
   "netlist": "one SPICE line per element, with \\n between lines, and any .model or .subckt it needs",
   "explore_netlist": null,
   "parts": {"Q1": "P20", "RC": "P11", "VCC": null},
   "pins": {"Q1": [[412, 230], [350, 300], [412, 370]], "RC": [[412, 90], [412, 180]], "VCC": [[412, 40], null]},
   "assumed": [{"element": "RC", "why": "printed only as R_C"}],
   "added": [{"element": "VTEST", "why": "example input across B and E to show the model's currents"}],
   "choices": [{"id": "A", "label_ko": "스위치 A", "drawn": 0, "positions": [{"name_ko": "열림", "set": {"RA": "1G"}}, {"name_ko": "닫힘", "set": {"RA": "0.01"}}]}],
   "analysis": "op",
   "temp": null,
   "printed_answers": [{"symbol": "I_C", "value": "2.3 mA", "expr": "-i(VCC)", "approx": false}],
   "asked": [{"symbol": "v_o/v_i", "expr": "v(n5)"}]}
 ],
 "not_computed": "null, or why a panel or the whole figure has nothing to compute"
}

Rules:
- One circuit per panel that shows a circuit to compute. Use the program's net names as node names; write 0 for the ground node. "nodes" lists, for every node you use, all the program's nets drawn as that node (joined by a junction, a ground symbol each, a label of the same name, or a part drawn over a wire). Every net a part touches must be listed.
- "pins": for each element of the netlist that is drawn, where each node of its netlist line, in that order, meets the drawn symbol: the (x, y) pixel position in the second image, read from its grid, of the end of the wire at that terminal (a MOSFET's drain lead, gate lead and source lead; the two ends of a resistor). null for a node that is not drawn (a body terminal, ground written only in the netlist, an added source). The program uses these positions to cut a net it drew as one where your nodes differ (a transistor or a switch drawn as a box often joins its terminals in the second image), so give them for every drawn element.
- "parts": each element name and the program's box (P#) of that part, or null when the program did not box it (a supply written only as "+10 V" at a wire end is still an element: a voltage source from that node to 0).
- Values as printed (3k, 100k, 10). A part printed only as a symbol (R_C, V_CC): choose a typical value and list it in "assumed"; choose the stand-ins together so that the circuit works the way the page describes it (a MOSFET amplifier in saturation, a BJT amplifier in its active region, a diode conducting), since students see the currents they give.
- Device models as the page uses them. When the page takes V_BE = 0.7 V and a current gain beta, write the transistor as that model (a .subckt with a 0.7 V source from base to emitter and an F source of gain beta from collector to emitter); when the page gives a small-signal circuit with g_m and r_pi, write that circuit. Write a .model only with parameters the page gives or implies.
- "explore_netlist": when "netlist" uses a model that holds only in one region (a constant V_BE with a fixed beta, an ideal diode drop), the same circuit with the same node and element names but SPICE device models (.model NPN with BF = beta and IS chosen so that V_BE is near the page's value at the page's current; .model D for a diode), so that a student who changes values sees saturation and cut-off; else null.
- "analysis": "op" for DC values; "ac lin 1 F F" for small-signal or phasor values at frequency F (use 1k when the page gives none); a sinusoidal or small-signal source then carries "ac 1" (or its printed amplitude and phase); "tran TSTEP TSTOP uic" for a circuit whose values change in time (a switch that acts at t = 0, a pulse or step source, a capacitor or inductor with an initial value written as IC=), with TSTOP a few time constants long.
- "expr": an ngspice expression for where the value is measured: v(n6) or v(n6,n9) for a voltage; i(VCC) for the current through a voltage source, from its + terminal through it (add a 0 V source in series, not boxed, to measure the current of another part); @Q1[ic], @Q1[ib] for device currents; v(n5)/v(n7) for a ratio. For a subcircuit device, measure with a 0 V source or a source current.
- "approx": true when the page reached the value through rounded intermediate values (for example it rounds 0.0108 to 0.011 before multiplying) or marks it with ≃.
- "printed_answers": the values the page states for quantities of this circuit, copied as printed; [] if none. "asked": what the figure or the page asks for or names. With a "tran" analysis, a value at one instant also carries "at": that time in seconds (0.3 for v_o(0.3+), 0 for i(0+)); it is read just after that instant.
- A circuit or a device model drawn with no source (open terminals, a small-signal model to be driven, a network whose input is only named): compute it the way the page or a textbook would to find its gain or impedance. Add an example source across the input the page names (v_be between B and E, v_i at the input terminals), and a load only if the page measures the output into one; list every added element in "added" with why, give it no box ("parts": null), and keep it out of "printed_answers". Then the drawn currents can flow. Leave out only a block diagram or a sketch with nothing electrical to compute, and say so in "not_computed". For a logic circuit set "kind": "logic", "circuits": [], and list each drawn gate or block the program boxed in "logic_parts": [{"tag": "P6", "type": "and, or, not, nand, nor, xor, xnor, buffer, flipflop, mux or block"}] (a gate or block split over several boxes: "tag": ["P5", "P6"]).
- "choices": only for what the figure itself draws as a switch (a switch symbol with a blade, open or closed or thrown to one side; a box the page calls a switch) and a student would want to throw. It never changes how a part is modelled: a transistor drawn as a transistor is written as a transistor with its model, as without this rule, and gets no choice. Write a drawn switch as a resistor whose name starts with R (RSW1: 0.01 ohm closed, 1G open; a changeover switch as two resistors, one per contact); a name starting with S is a controlled switch in SPICE and needs four nodes and a model. A switch you write as a real controlled switch (S with its model and a control source, as for a box driven by a logic input) may stay so: then the choice sets the control source (0 or the logic-high voltage). Each position sets the value of those elements; "name_ko" is at most 8 characters (열림, 닫힘, 0, 1, 왼쪽); "drawn" is the number of the position the figure shows, counted from 0. Write the netlist in the drawn position even when no current then flows: a switch drawn open is open (do not close it to make the bulb light; the student closes it). [] when the figure has none; a switch that acts at one moment (t = 0) belongs to a "tran" analysis and is not a choice. List the switch's resistor in "assumed" with its position.
- Copy values as printed; do not compute answers.'''


# (2026-12-01) The repair loop. Until now a reading that failed locked the figure, and each new kind of failure was answered with
# one more sentence in READ_PROMPT (a resistor must not be named S1; ...). Instead: the answer is used, the program measures (does
# ngspice solve it, what does the independent check of the drawing say, do the printed values come out), and when the figure would
# not open the model gets its own answer back with what was measured and writes it once more. The second answer goes through the
# same measurements; nothing is accepted on the model's word. One retry at most, and only for a figure that would stay closed.
REPAIR_NOTE = '''

You answered this once already. Your earlier answer was:
%s

A program used that answer, and this is what it measured:
%s

Answer again with the whole JSON, corrected where these measurements show the earlier answer to be wrong. Keep everything that was right. Keep every value as the figure prints it: a printed value is never changed to make a number agree.'''


def read_call(key, shown, tagged, page_png, earlier=None, problems=None):
    import pipeline2 as P2
    imgs = [shown, tagged] + ([page_png] if page_png else [])
    prompt = READ_PROMPT
    if earlier is not None and problems:
        prompt += REPAIR_NOTE % (json.dumps(earlier, ensure_ascii=False), '\n'.join('- ' + str(x) for x in problems))
    return P2.call(key, imgs, prompt, 'medium', 9000)


def numbered(netlist):
    """the netlist as ngspice numbers its lines (the program adds a title line first), for an error that names a line"""
    body = [l for l in lines_of(netlist) if not l.lower().startswith(('.end', '.control', '.endc', '.op', '.ac', '.tran', '.dc', '.print', '.probe', '.plot'))
            or l.lower().startswith('.ends')]
    return '\n'.join('%d: %s' % (k + 1, l) for k, l in enumerate(['(title line added by the program)'] + body))


def problems_of(kind, **x):
    """what the measurements found, in words for the model: 'solve' (circuits ngspice could not solve), 'check' (the independent
    check call's answer), 'printed' (printed values that do not come out)"""
    if kind == 'solve':
        return ['ngspice could not solve the circuit "%s": %s\nThe netlist as ngspice numbered it:\n%s' % (c.get('panel') or c.get('title_ko') or 'circuit', m['error'][:400], numbered(c.get('netlist')))
                for c, m in x['pairs']]
    if kind == 'check':
        C = x['check']; out = []
        out += ['wrong part: %s: %s' % (w.get('part'), w.get('problem')) for w in C.get('wrong_parts') or [] if isinstance(w, dict)]
        out += ['missing part: %s' % w for w in C.get('missing_parts') or []]
        out += ['wrong node: %s: %s' % (w.get('where'), w.get('problem')) for w in C.get('wrong_nodes') or [] if isinstance(w, dict)]
        if C.get('polarity_right') is False:
            out.append('a source polarity or arrow direction is wrong')
        if C.get('note'):
            out.append('the check\'s summary: %s' % C['note'])
        return ['An independent check compared a drawing made from your answer with the printed figure and did not accept it. It found: ' + '; '.join(out)] if out else []
    if kind == 'printed':
        f = lambda v: '?' if v is None else ('%.4g' % abs(v) if isinstance(v, complex) else '%.4g' % v)
        return ['the page prints %s = %s, but the circuit as you wrote it gives %s for the expression %s' % (b['symbol'], b['printed'], f(b['solved']), b.get('expr')) for b in x['bad']]
    return []


CHECK_PROMPT = '''The first image is a circuit figure cut from a lecture or textbook page, as printed. The second image is what a program read from it, drawn over the same figure: every part it read is boxed with its name, type and value ("RC 3k", "VCC 10 V", "Q1 BJT"), the wires are coloured by node (wires of one colour are one node; the ground node is black; wires left grey were not read as part of a circuit), and a part's coloured dots show which node each of its terminals is on, marked with the terminal's role: + for the plus end of a voltage source, "to" for the end a current source's arrow points to, C, B, E for a transistor's collector, base and emitter, D, G, S for a MOSFET. When the figure has several panels, each panel is a circuit of its own.

Check the reading against the printed figure. Return only this JSON:
{"parts_right": true, "wrong_parts": [{"part": "RC 3k", "problem": "..."}], "missing_parts": ["the 4 kΩ resistor at the right"], "wrong_nodes": [{"where": "...", "problem": "two different nodes share a colour, or one node has two colours, or a terminal is on the wrong node"}], "polarity_right": true, "verdict": "right or wrong", "note": "one short phrase"}

"verdict" is "right" only if every part of each drawn circuit is read with the right type and value, every source has the right polarity or arrow direction, every transistor terminal is on the right node, and every terminal is on the right node. A supply drawn only as "+10 V" at a wire end counts as a source from that node to ground. Labels, arrows of current names and a lecturer's marks are not parts.

Notes from the program (part of what you check):
%s'''


def check_notes(circuits, not_computed):
    # what the check call must know to judge the drawing fairly: stand-in values, parts marked at their nodes, panels left out
    out = []
    st = ['%s (%s)' % (x.get('element'), x.get('why') or 'not printed') for c in circuits for x in c.get('assumed') or [] if isinstance(x, dict)]
    if st:
        out.append('- Values the page does not print, chosen by the program as stand-ins and labelled "(stand-in)"; students see them marked as such, so a stand-in value is not an error when the part itself is right: ' + '; '.join(st))
    nb = []
    for c in circuits:
        tags = {str(k).lower(): v for k, v in (c.get('parts') or {}).items()}
        nb += [e['name'] for e in parse(c.get('netlist')) if not tags.get(e['name'].lower())]
    ad = ['%s (%s)' % (x.get('element'), x.get('why') or 'example source') for c in circuits for x in c.get('added') or [] if isinstance(x, dict)]
    if ad:
        out.append('- Elements the program added on purpose so that current can flow (an example input source or load the page does not draw, as a textbook adds one to find a gain); they are not drawn parts, students see them marked as added, so they are not errors: ' + '; '.join(ad))
        added = {str(x.get('element')).lower() for c in circuits for x in c.get('added') or [] if isinstance(x, dict)}
        nb = [n for n in nb if n.lower() not in added]
    if nb:
        out.append('- Parts with no box of their own are marked at their nodes with a small square (a supply written only as "+10 V" at a wire end, a part the program did not box): ' + ', '.join(nb))
    ch = ['%s (%s: drawn as "%s")' % (', '.join(c_['elements']), c_['label'], c_['names'][c_['drawn']]) for c in circuits for c_ in __import__('circuit_plan').prepare_choices(c)[0]]
    if ch:                                                                      # (2026-12-01) the positions of switches: the reading must be in the drawn one
        out.append('- Switches and logic inputs the student can throw on the page. Each is read in the position the figure draws (a switch as a resistor: 1G open, 0.01 ohm closed), so such a resistor is not a wrong part. But a position that differs from the drawing (a switch drawn open and read closed, or the other way) is an error: ' + '; '.join(ch))
    if not_computed:
        out.append('- Panels or parts left out on purpose, with the reason the reader gave: "%s". Judge whether the reason is true. A panel left out for a true reason is not an error; when the reason is false, the verdict is "wrong".' % not_computed)
    return '\n'.join(out) or '- none'


def check_call(key, shown, drawn, notes='- none'):
    """(2026-12-01) the yes/no statements about single connections that went with this question are gone: over the 53 checked
    figures of the full run they locked none, and the verdicts were the same without them (분야확장시험/규칙정리/연결질문비교; the code
    as it was: 보관/circuit_spice_2026-12-01.py)."""
    import pipeline2 as P2
    return P2.call(key, [shown, drawn], CHECK_PROMPT % notes, 'medium', 3000)


# ---------------------------------------------------------------------------------------------------------------- measuring
def subckt_calls(circ):
    """(2026-12-01) SPICE syntax, not a figure rule: a device line whose model name is a subcircuit of the same netlist is a call of
    that subcircuit and must begin with X. The reading wrote a transistor as "Q1 c b e HPI" with HPI defined by .subckt (the book's
    hybrid-pi model), and ngspice stopped at "could not find a valid modelname" (9338ddafd11e). The line becomes "XQ1 c b e HPI" when
    the subcircuit has as many ports as the line has nodes; the element's name in "parts", "pins", "assumed" and "added" follows."""
    renamed = {}
    for key in ('netlist', 'explore_netlist'):
        if not circ.get(key):
            continue
        ports = subckt_ports(circ[key]); models = {s.split()[1].lower() for s in lines_of(circ[key]) if s.lower().startswith('.model') and len(s.split()) > 1}
        out, depth = [], 0
        for s in lines_of(circ[key]):
            low = s.lower()
            if low.startswith('.subckt'):
                depth += 1
            elif low.startswith('.ends'):
                depth = max(0, depth - 1)
            tok = s.split(); L = tok[0][0].upper() if tok else ''
            if not s.startswith('.') and not depth and L in 'QMDJ' and L in PINS:
                words = [t for t in tok[1:] if '=' not in t]
                hit = next((k for k, w in enumerate(words) if w.lower() in ports and w.lower() not in models and k >= 2), None)
                if hit is not None and len(ports[words[hit].lower()]) == hit:
                    renamed[tok[0].lower()] = 'X' + tok[0]; s = 'X' + s
            out.append(s)
        circ[key] = '\n'.join(out)
    for old, new in renamed.items():
        for key in ('parts', 'pins'):
            d = circ.get(key)
            if isinstance(d, dict):
                for k in [k for k in d if str(k).lower() == old]:
                    d[new] = d.pop(k)
        for key in ('assumed', 'added'):
            for x in circ.get(key) or []:
                if isinstance(x, dict) and str(x.get('element')).lower() == old:
                    x['element'] = new
    return renamed


def normalize(circ):
    """the netlist made to agree with the reading's own node table: a net the table puts under a node is written as that node's name.
    The model listed net n22 under ground ("0": ["n22"]) but wrote the transistor's emitter as n22, so in SPICE the emitter floated and
    no current flowed (2026-11-29, Example 7.5 in the service). Its own table decides; nothing about the figure is assumed. Idempotent."""
    if circ.get('_normalized'):
        return circ
    # (2026-12-02) SPICE2 took a bare "sin" after a source's values ("v1 1 0 ac 1 sin") and did nothing with it; ngspice stops at
    # it. Books print such listings, and a reading that copies the page's own listing wrote it: two right readings stayed locked
    # (채점대 AC/02125, AC/02119). The word alone goes; "sin(...)" with its numbers is a waveform and stays.
    for key in ('netlist', 'explore_netlist'):
        if isinstance(circ.get(key), str) and re.search(r'\bsin\b', circ[key], re.I):
            out = []
            for s in circ[key].split('\n'):
                tok = s.split()
                if tok and tok[0][0].lower() in 'vi':
                    tok = [w for k, w in enumerate(tok) if not (k >= 3 and w.lower() == 'sin' and not (k + 1 < len(tok) and tok[k + 1].startswith('(')))]
                    s = ' '.join(tok)
                out.append(s)
            circ[key] = '\n'.join(out)
    subckt_calls(circ)
    # (2026-11-30) a net the table lists under several nodes is one traced net that holds several nodes (an op-amp triangle traced as
    # wire joins its inputs and output); it names none of them, and the split by pins separates it. Renaming it to the last of them
    # wrote an op-amp's output onto its + input (76d8b086f7fe) and a switch's top onto ground (204ddbb17f26).
    owners = {}
    for node, nets in (circ.get('nodes') or {}).items():
        for n in nets if isinstance(nets, list) else [nets]:
            owners.setdefault(str(n).lower(), set()).add(str(node))
    alias = {n: next(iter(o)) for n, o in owners.items() if len(o) == 1 and n != next(iter(o)).lower()}
    if alias:
        for key in ('netlist', 'explore_netlist'):
            if not circ.get(key):
                continue
            out, depth = [], 0
            for s in lines_of(circ[key]):
                low = s.lower()
                if low.startswith('.subckt'):
                    depth += 1
                elif low.startswith('.ends'):
                    depth = max(0, depth - 1)
                if s.startswith('.') or depth:
                    out.append(s); continue
                tok = s.split(); L = tok[0][0].upper()
                if L == 'X':
                    words = [k for k, t in enumerate(tok[1:], 1) if '=' not in t and t.lower() != 'params:']; idx = words[:-1]
                elif L in 'EG':
                    idx = list(range(1, 5))                                     # two output nodes and two control nodes
                elif L in PINS:
                    idx = list(range(1, 1 + len(PINS[L])))
                else:
                    idx = []
                for k in idx:
                    if k < len(tok) and tok[k].lower() in alias:
                        tok[k] = alias[tok[k].lower()]
                out.append(' '.join(tok))
            circ[key] = '\n'.join(out)
    circ['_normalized'] = True
    return circ


def node_of(circ):
    """{program net: SPICE node} from the model's "nodes" (lower case)"""
    out = {}
    for node, nets in (circ.get('nodes') or {}).items():
        for n in nets if isinstance(nets, list) else [nets]:
            out[str(n)] = str(node).lower()
    for e in parse(circ.get('netlist')):                                          # a node named after a net, not listed: that net
        for n in e['nodes']:
            if re.match(r'^n\d+$', n) and n not in out and n not in out.values():
                out[n] = n
    return out


def tol_of(printed, approx):
    """how far a printed value may be from the computed one: 2 % or half a unit of its last printed digit, whichever is larger;
    5 % when the page reached it through rounded intermediate values"""
    m = re.search(r'(\d+)(?:\.(\d+))?', str(printed or ''))
    r = 0.0
    if m:
        v = float(m.group(0))
        if v:
            r = 0.5 * (10 ** -len(m.group(2)) if m.group(2) else 1.0) / v
    return max(0.05 if approx else 0.02, r)


def printed_value(text):
    """a printed value as a number: '2.3 mA', '-3.04 V/V', '51.93∠-61.22°', '25 - j45.51Ω' (rectangular), '-j53.05Ω'"""
    import circuit_solve as CS
    s = str(text or '').replace('−', '-').replace('V/V', '').replace('A/A', '').strip()
    m = re.match(r'^\s*([-+]?\d*\.?\d+)\s*([-+])\s*j\s*(\d*\.?\d+)\s*([a-zA-ZΩµμ]*)\s*$', s.replace('(', ' ').replace(')', ' '))
    if m:                                                                        # a ± jb
        im = float(m.group(3)) * (-1 if m.group(2) == '-' else 1)
        return complex(float(m.group(1)), im)
    return CS.si(s)


def measure(circ):
    """run one circuit: its asked and printed values, the comparison, and which printed values move when a part with no printed value
    changes (those are not compared: a stand-in value decides them). Returns a dict for the record and the view."""
    normalize(circ)
    net = circ.get('netlist') or ''; ana = circ.get('analysis') or 'op'; temp = circ.get('temp')
    els = parse(net); nodes = sorted({n for e in els for n in e['nodes'] if n != '0'})
    pr = [p for p in circ.get('printed_answers') or [] if isinstance(p, dict) and p.get('expr')]
    ak = [a for a in circ.get('asked') or [] if isinstance(a, dict) and a.get('expr')]
    exprs = ['v(%s)' % n for n in nodes] + [p['expr'] for p in pr] + [a['expr'] for a in ak]
    assumed = [a.get('element') for a in circ.get('assumed') or [] if isinstance(a, dict)]
    amap = {e['name'].lower(): e for e in els}
    scen = [()] + [((a, amap[a.lower()]['value'] * 2.0),) for a in assumed if a and a.lower() in amap and amap[a.lower()]['value']]
    r = run_many(net, ana, exprs, scen, temp)
    base = r['runs'][0]
    # (2026-12-01) a transient: a value the page gives at one instant ("at": seconds, read as just after it: v(0.3+)) is taken from the
    # run at that time, in every scenario; a value with no instant is the one at the end of the run, as before
    tran = ana.lower().startswith('tran'); at_of = lambda q: float(q['at']) if tran and isinstance(q.get('at'), (int, float)) and not isinstance(q.get('at'), bool) else None
    timed = list(dict.fromkeys(q['expr'] for q in pr + ak if at_of(q) is not None))
    rs = run_many(net, ana, timed, scen, temp, series=2000) if timed else None

    def at_value(k, expr, at):
        ys = rs['runs'][k].get(expr) if rs and rs.get('times') else None
        if not ys:
            return None
        dt = rs['times'][1] - rs['times'][0]; k = int(round(at / dt))
        if k + 2 < len(ys):                                                     # the limit from the right: the two samples after the instant,
            return 2 * ys[k + 1] - ys[k + 2]                                    # carried back to it (right for a jump and for a smooth value)
        return ys[min(len(ys) - 1, k)]
    value = lambda k, q: at_value(k, q['expr'], at_of(q)) if at_of(q) is not None else r['runs'][k].get(q['expr'])
    cmp = []
    for p in pr:
        x = value(0, p); v = printed_value(p.get('value'))
        c = {'symbol': p.get('symbol'), 'printed': p.get('value'), 'expr': p['expr'], 'solved': None if x is None else x, 'match': None, 'at': at_of(p)}
        if x is not None and v is not None:
            xv = abs(x) if isinstance(x, complex) and not isinstance(v, complex) else x
            if isinstance(x, complex) and not isinstance(v, complex) and v < 0:         # a printed gain like -3.04: the phase says the sign
                xv = -abs(x) if abs(np.angle(x, deg=True)) > 90 else abs(x)
            t = tol_of(p.get('value'), p.get('approx'))
            # (2026-12-01) a printed 0 has no size of its own to be 2 % of: it is zero against the circuit's largest printed value
            scale = abs(v) if abs(v) > 0 else max([abs(w) for w in (printed_value(q.get('value')) for q in pr) if w is not None] + [1e-15])
            c['match'] = bool(abs(complex(xv) - complex(v)) <= t * max(scale, 1e-15)); c['tol'] = t
            moved = []
            for k_, s_ in enumerate(scen[1:], 1):
                y = value(k_, p)
                if y is not None and abs(complex(y) - complex(x)) > 0.01 * max(abs(x), 1e-15):
                    moved.append(s_[0][0])
            if moved:
                c['rests_on'] = moved
                if c['match'] is False:
                    c['match'] = None; c['why'] = 'depends on a part with no printed value: %s' % ', '.join(moved)
        if tran and at_of(p) is None and c['match'] is not None:                 # (2026-11-30) no instant given: the value at the end of the
            c['match'] = None; c['why'] = 'transient: no instant given for this value; the program has the value at the end of the run'   # run is not compared
        cmp.append(c)
    asked = [{'symbol': a.get('symbol'), 'expr': a['expr'], 'value': value(0, a), 'at': at_of(a)} for a in ak]
    ok = r['ok'] and all(('v(%s)' % n) in base for n in nodes)
    return {'ok': ok, 'error': r['error'] or ('' if ok else 'some node voltages were not computed'), 'nodes': {n: base.get('v(%s)' % n) for n in nodes},
            'compare': cmp, 'asked': asked, 'elements': els, 'deck': r['deck'], 'log': r['log'] if not ok else ''}


# ---------------------------------------------------------------------------------------------------------------- drawing back
def node_segs(R, nmap):
    """{SPICE node: [segment coords]}"""
    out = {}
    for s_ in R['segs']:
        if s_['net'] in nmap:
            out.setdefault(nmap[s_['net']], []).append(s_['p'])
    return out


def nearest_on(segs, x, y):
    """the point of a set of H/V segments nearest to (x, y)"""
    best = None
    for x0, y0, x1, y1 in segs:
        px = min(max(x, min(x0, x1)), max(x0, x1)); py = min(max(y, min(y0, y1)), max(y0, y1))
        d = (px - x) ** 2 + (py - y) ** 2
        if best is None or d < best[0]:
            best = (d, (px, py))
    return best[1] if best else None


def free_ends(segs, tol, boxes):
    """the ends of a node's wires that touch nothing else of that node and lie in no part box: where a supply written only as
    '+10 V' is drawn"""
    ends = [(p[0], p[1]) for p in segs] + [(p[2], p[3]) for p in segs]
    out = []
    for k, (x, y) in enumerate(ends):
        touch = sum(1 for j, (u, v) in enumerate(ends) if j != k and abs(u - x) <= tol and abs(v - y) <= tol)
        inside = sum(1 for p in segs if (min(p[0], p[2]) + tol < x < max(p[0], p[2]) - tol and abs(p[1] - y) <= tol) or
                     (min(p[1], p[3]) + tol < y < max(p[1], p[3]) - tol and abs(p[0] - x) <= tol))
        if not touch and not inside and not any(b[0] - tol <= x <= b[2] + tol and b[1] - tol <= y <= b[3] + tol for b in boxes):
            out.append((x, y))
    return out


def label_of(e, assumed=False):
    v = e['rest'].split()[0] if e['rest'] else ''
    if e['letter'] in 'RCL':
        t = '%s %s' % (e['name'], v)
    elif e['letter'] in 'VI':
        t = '%s %s' % (e['name'], e['rest'][:24])
    elif e['letter'] == 'X':
        t = '%s %s' % (e['name'], e['kind'])
    else:
        t = '%s %s' % (e['name'], KIND.get(e['letter'], e['letter']))
    return t + (' (stand-in)' if assumed else '')


def draw(im, R, circuits, path):
    """the SPICE reading drawn back over the picture for the verification call: each node of each circuit in one colour, each element
    with its name and value (in its box, or at its nodes with a small square when the program did not box it), its pins as dots in
    the colour of their node with the pin's role"""
    import cv2
    import circuit_cv as CC
    a = im.astype(float); a = a / 255.0 if a.max() > 1.5 else a
    o = cv2.cvtColor(((0.35 + 0.65 * a) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    th = max(2, R['stroke'] + 1); fs = max(0.45, min(R['W'], R['H']) / 900.0); tol = 2 * R['stroke'] + 2
    box = {p['tag']: p for p in R['parts']}; colours = {}

    placed = []

    def text(t, x, y, col=(20, 20, 20)):
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, 2); y = max(y, h + 2)
        for _ in range(12):                                                      # labels may not cover each other
            if not any(x < a[2] and x + w > a[0] and y - h < a[3] and y > a[1] for a in placed):
                break
            y += h + 6
        placed.append((x, y - h, x + w, y))
        cv2.putText(o, t, (int(x), int(max(y, 12))), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(o, t, (int(x), int(max(y, 12))), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, col, 2, cv2.LINE_AA)

    def dot(xy, pin, col):
        x, y = int(xy[0]), int(xy[1])
        cv2.circle(o, (x, y), th + 4, col, -1); cv2.circle(o, (x, y), th + 4, (0, 0, 0), 1)
        if pin not in ('1', '2', 'p1', 'p2', 'p3'):
            cv2.putText(o, pin, (x + th + 5, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(o, pin, (x + th + 5, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.75, (0, 0, 160), 2, cv2.LINE_AA)
    # (2026-11-30) a MOSFET's body terminal is not drawn in these figures (the netlist ties it to the source): marking it put a "B" on
    # the source lead, and the check call read "source terminal read as body" and failed a right reading (6868bbdf66d8)
    shown_pin = lambda e, pin: not (e['letter'] == 'M' and str(pin).upper() == 'B')
    for ci, c in enumerate(circuits):
        nmap = node_of(c)
        for nd in sorted(set(nmap.values())):
            colours[(ci, nd)] = (30, 30, 30) if nd == '0' else CC.PALETTE[len(colours) % len(CC.PALETTE)][::-1]
        for s_ in R['segs']:
            if s_['net'] in nmap:
                x0, y0, x1, y1 = [int(round(v)) for v in s_['p']]; cv2.line(o, (x0, y0), (x1, y1), colours[(ci, nmap[s_['net']])], th + 2)
    # (2026-12-01) the pins are drawn where the page will put them (circuit_flow.element_places: the reading's own pin positions
    # first, the part's box only as a fallback). The drawing had its own placement from the boxes, so a battery's "+" was drawn on its
    # ground side while the reading had it right, and the check call failed a right reading (99b40a4e2a16, "VBB read reversed").
    import circuit_flow as FL
    # (2026-12-02) the names are written after all the pin dots, and around them: a dot drawn over "R2 2" hid the value and the
    # check call refused a right reading for "no value" (채점대 DC/00242)
    labels = []
    for ci, c in enumerate(circuits):
        tags = {str(k).lower(): v for k, v in (c.get('parts') or {}).items()}
        assumed = {str(x.get('element')).lower() for x in c.get('assumed') or [] if isinstance(x, dict)}
        places = FL.element_places(R, c); col = lambda nd: colours.get((ci, nd), (0, 0, 0))
        for e in parse(c.get('netlist')):
            b = box.get(tags.get(e['name'].lower())); lab = label_of(e, e['name'].lower() in assumed)
            pts = [((q[0], q[1]), q[2], q[3]) for q in (places.get(e['name'].lower()) or {}).get('pins') or [] if q and shown_pin(e, q[2])]
            if b:
                x0, y0, x1, y1 = [int(v) for v in b['box']]; cv2.rectangle(o, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (40, 40, 40), 1)
                labels.append((lab, x0, y0 - 5))
            elif pts:                                                            # not boxed: a small square where its pins are
                mx = sum(q[0][0] for q in pts) / len(pts); my = sum(q[0][1] for q in pts) / len(pts); h = th + 6
                gone = [nd for nd, q in zip(e['nodes'], (places.get(e['name'].lower()) or {}).get('pins') or []) if not q]
                extra = ' (other end: %s)' % ('ground' if gone[0] == '0' else gone[0]) if len(pts) == 1 and gone else ''
                if len(pts) == 1:
                    cv2.rectangle(o, (int(mx - h), int(my - h)), (int(mx + h), int(my + h)), (40, 40, 40), 2)
                labels.append((lab + extra, mx + h + 3, min(q[0][1] for q in pts) - h - 3))
            for xy, pin, nd in pts:
                dot(xy, pin, col(nd)); r_ = th + 5
                placed.append((xy[0] - r_, xy[1] - r_, xy[0] + r_, xy[1] + r_))
    for lab, x, y in labels:
        text(lab, x, y)
    cv2.imencode('.png', o)[1].tofile(path)
    return path


# ---------------------------------------------------------------------------------------------------------------- the page
def view_item(R, circuits, measured, sweeps, rect, page, src, title, checked):   # sweeps: unused, circuit_flow makes its own
    import base64
    import pymupdf
    from PIL import Image
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=72, method=6)
    netpos = {}
    for n, ids in R['nets'].items():
        s = max((R['segs'][i] for i in ids), key=lambda s: abs(s['p'][2] - s['p'][0]) + abs(s['p'][3] - s['p'][1]))
        netpos[n] = [(s['p'][0] + s['p'][2]) / 2, (s['p'][1] + s['p'][3]) / 2]
    import circuit_flow as FL
    cs = [FL.circuit_view(R, c, m) for c, m in zip(circuits, measured)]       # currents in every wire piece (2026-11-28)
    return {'kind': 'flow', 'title': title, 'src': src, 'page': page.number + 1, 'page_w': page.rect.width, 'page_h': page.rect.height,
            'page_img': base64.b64encode(buf.getvalue()).decode(), 'rect': list(rect), 'W': R['W'], 'H': R['H'], 'stroke': R['stroke'],
            'segs': [{'net': s['net'], 'p': list(s['p'])} for s in R['segs']], 'netpos': netpos, 'parts': [], 'circuits': cs, 'checked': checked}


def apply_pins(R, circuits):
    """(2026-11-29) the traced nets cut where the reading puts a part's terminals on different nodes (wire_split): a MOSFET's plate or
    a switch drawn as a box is traced as wire and joins drain and source; the model sees the symbol and says where each terminal is,
    the code finds the fewest pixels of stroke that separate them. The circuits' node tables are rewritten to the pieces. Returns
    (R', report)."""
    import wire_split as WS
    entries = []
    for c in circuits:
        tbl = c['nodes'] if isinstance(c.get('nodes'), dict) else c.setdefault('nodes', {})
        if not isinstance(c.get('nodes'), dict):
            c['nodes'] = tbl = {}
        P = {str(k).lower(): v for k, v in (c.get('pins') or {}).items()} if isinstance(c.get('pins'), dict) else {}
        keys = {str(k).lower(): k for k in (c.get('pins') or {})} if isinstance(c.get('pins'), dict) else {}
        added = {str(a.get('element')).lower() for a in c.get('added') or [] if isinstance(a, dict)}
        pins = []
        for e in parse(c.get('netlist')):
            for nd in e['nodes']:
                if re.match(r'^n\d+$', nd) and nd not in tbl and not any(nd in (v if isinstance(v, list) else [v]) for v in tbl.values()):
                    tbl[nd] = [nd]
            pos = P.get(e['name'].lower())
            if isinstance(pos, list):
                nds = e['nodes'] + ([t.lower() for t in e['rest'].split()[:2]] if e['letter'] in 'EG' else [])   # (2026-11-30) an op-amp
                if len(e['nodes']) == 2 and len(pos) == 2 and _turned(R, tbl, e['nodes'], pos):
                    pos = [pos[1], pos[0]]; c['pins'][keys[e['name'].lower()]] = pos; c.setdefault('pins_turned', []).append(e['name'])
                # (2026-12-02) a terminal carries its part's name when the figure draws the part: the ink between a part's own
                # terminals is the part (wire_split._break). A part the reading added (a 0 V meter set into a drawn wire) has none.
                part = None if e['name'].lower() in added else e['name'].lower()
                pins += [(nd, xy, part) for nd, xy in zip(nds, pos)]            # written as E: its two input pins count too
        entries.append((tbl, pins))
    return WS.split_tables(R, entries)


def _turned(R, tbl, nodes, pos):
    """(2026-12-02) are a two-terminal part's positions listed the other way round than its nodes? Measured, not assumed: each
    position sits on a traced net, and the reading's own node table says which node that net is. Only when both ends disagree as
    listed and both agree when turned. (A resistor's ends listed right-then-left made apply_pins put its right end on the left
    node, a good wire was cut and two nodes merged in the drawing: 채점대 DC/00238.)"""
    import wire_split as WS
    ok = lambda xy: isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)
    if nodes[0] == nodes[1] or not (ok(pos[0]) and ok(pos[1])):
        return False
    byid = {s['id']: s for s in R['segs']}; reach = 4 * (R.get('stroke') or 2) + 10; own = []
    for xy in pos:
        sid = WS.snap(R['segs'], xy, reach)
        net = str(byid[sid]['net']) if sid is not None else None
        own.append({str(nd) for nd, nets in tbl.items() if net is not None and net in [str(n) for n in (nets if isinstance(nets, list) else [nets])]})
    a, b = nodes
    return a not in own[0] and b not in own[1] and b in own[0] and a in own[1]


def logic_bodies(im, R, logic_parts):
    """the gate bodies and block frames to cut out of the wires, from the parts the reading call named (circuit_route.bodies); a part
    split over several boxes is measured in the box that covers them all"""
    import circuit_route as CRT
    box = {p['tag']: p['box'] for p in R['parts']}; parts = []; extra = []
    for k, p in enumerate(logic_parts or []):
        if not isinstance(p, dict) or not p.get('tag'):
            continue
        tg = p['tag'] if isinstance(p['tag'], list) else [p['tag']]; bs = [box[t] for t in tg if t in box]
        if not bs:
            continue
        name = tg[0] if len(bs) == 1 else 'U%d' % k
        if len(bs) > 1:
            extra.append({'tag': name, 'box': (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)), 'terms': []})
        parts.append({'tag': name, 'type': p.get('type')})
    return CRT.bodies(im, dict(R, parts=R['parts'] + extra), {'parts': parts}) if parts else {}


# ---------------------------------------------------------------------------------------------------------------- the route
STROKE_PROMPT = """The first picture is a circuit figure from a lecture or textbook page, as printed. The second is the same figure, faded, with every straight stroke that image processing found redrawn in colour and numbered.

The program will treat every numbered stroke as a wire, so strokes that are not conductors join parts that are not connected. List the numbers of the strokes that are NOT wire:
- part bodies and outlines: the edges of an op-amp or gate triangle (its back edge too), a switch, two-port or block drawn as a box, a transistor drawn as a block or cross-section and its junction lines, a MOSFET's gate plate and channel bar with the short stubs inside the symbol
- capacitor and battery plates, the bars of a ground symbol
- arrows and arrowheads (current, voltage, control arrows), braces, leader lines, plus and minus signs, pieces of letters, frames of panels or of a shaded background

Keep the conductors: wire runs, the leads of parts up to the symbol, a short lead between two stacked parts, a lead ending at a terminal circle, the stub above a ground symbol. Each stroke is one whole straight piece; if a piece is part wire and part body, keep it.

Answer with JSON only:
{"not_wire": [<numbers>], "unsure": [<numbers>], "note": "<one short line>"}"""


def mend_wires(R, R0, drop, back, circuits, count=None):
    """(2026-12-01) Wire that the stroke choice took out and no pin sits on (pinned_strokes puts back only the strokes under a pin).
    A wire that carries an arrowhead was taken for the arrow; the figure then opened with a branch missing between two parts.
    Nothing here knows what an arrow is. It measures what the drawing cannot carry:
      - pins the reading placed that land on no wire of their node, and
      - in how many pieces each node is drawn (the hidden links circuit_flow.flows has to add to make a node one conductor).
    Each stroke that was taken out is put back by itself and the two are counted again; a stroke stays only if a pin gets its wire
    back or two pieces of a node become one, and no net ends up on two nodes. A capacitor plate, an arrowhead bar, a ground
    symbol's bar or a part's outline changes neither count and stays out (a first version measured how far apart the pieces lay,
    and put back ground bars because they brought two ground symbols nearer: 21 strokes over the 56 figures of the full run). R: the reading without the dropped strokes (pinned ones
    already put back or not: `back` lists them and is applied here); R0: the reading before the choice. The node tables of
    `circuits` are extended for a stroke that joins pieces of one node. Returns (R with `back` and the mended strokes, mended ids)."""
    import copy
    import circuit_cv as CC, circuit_flow as FL
    t = R0.get('stroke') or 2
    okxy = lambda xy: isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)

    def adopt(Rn, ids, cs):
        """a stroke put back as a net of its own: when the nets it touches that a circuit knows are all one node of that circuit, it is
        that node's too. Touching is measured on the picture (an end of one within the joining tolerance of the other), not taken
        from the tracing's links: a stroke that met its neighbours at a junction dot has no link there, and one that touches a
        stroke no node table names (a plate put back for its pin) is not held back by it."""
        import wire_split as WS
        key = lambda q: tuple(round(float(v), 1) for v in q); at = {key(s_['p']): s_ for s_ in Rn['segs']}; old = {s_['id']: s_ for s_ in R0['segs']}
        tol = 2 * t + 2
        near = lambda p_, q_: min(WS.seg_dist(p_[0], p_[1], q_), WS.seg_dist(p_[2], p_[3], q_), WS.seg_dist(q_[0], q_[1], p_), WS.seg_dist(q_[2], q_[3], p_)) <= tol
        for i in ids:
            me = at.get(key(old[i]['p'])) if i in old else None
            if me is None:
                continue
            nb = {s_['net'] for s_ in Rn['segs'] if s_['net'] != me['net'] and near(me['p'], s_['p'])}
            for c in cs:
                nm = node_of(c)
                if me['net'] in nm:
                    continue
                nodes = {nm[n] for n in nb if n in nm}
                if len(nodes) == 1:
                    tbl = c.setdefault('nodes', {}); nd = next((k for k in tbl if str(k).lower() == next(iter(nodes))), None)
                    if nd is not None:
                        tbl[nd] = (tbl[nd] if isinstance(tbl[nd], list) else [tbl[nd]]) + [me['net']]

    def state(ids):
        Rn = CC.put_back(R, R0, ids) if ids else R; cs = copy.deepcopy(circuits); adopt(Rn, ids, cs)
        try:
            R2, _ = apply_pins(Rn, cs)
        except Exception:
            return None
        gone = 0; gap = 0
        for c in cs:
            nm = node_of(c); seen = {}
            for node, nets in (c.get('nodes') or {}).items():
                for n in nets if isinstance(nets, list) else [nets]:
                    if seen.setdefault(str(n), str(node).lower()) != str(node).lower():
                        return None                                              # one net on two nodes: the stroke shorted them
            places = FL.element_places(R2, c); P = {str(k).lower(): v for k, v in (c.get('pins') or {}).items()} if isinstance(c.get('pins'), dict) else {}
            for name, pl in places.items():
                pos = P.get(name) if isinstance(P.get(name), list) else []
                gone += sum(1 for i, q in enumerate(pl['pins']) if q is None and i < len(pos) and okxy(pos[i]))
            G = FL.wire_graph(R2, nm, places); links = {}; FL.flows(G, {}, None, links)
            for nd, ls in links.items():
                gap += len(ls)
        return gone, gap
    have = list(back); best = state(have); mended = []
    if count is not None:
        count.append(best)                                                       # for the record and the free evaluation: (pins without wire, hidden links)
    if best is None:
        return (CC.put_back(R, R0, have) if have else R), []
    left = [int(i) for i in drop if int(i) not in set(have)]
    while left:
        trials = [(state(have + [i]), i) for i in left]
        better = [(sc, i) for sc, i in trials if sc is not None and (sc[0] < best[0] or (sc[0] == best[0] and sc[1] < best[1]))]
        if not better:
            break
        sc, i = min(better, key=lambda x: x[0]); best = sc; have.append(i); mended.append(i); left.remove(i)
    # a pinned stroke that a mended wire has made needless goes out again: a pin beside a plate and a wire end picked the plate, and
    # with the wire back the plate carries nothing. Only when something was mended, so a run with nothing to mend is as it was.
    for i in [x for x in back if mended]:
        rest = [x for x in have if x != i]; sc = state(rest)
        if sc is not None and sc <= best:
            have = rest; best = sc
    Rn = CC.put_back(R, R0, have) if have else R
    adopt(Rn, have, circuits)
    return Rn, mended


def stroke_call(key, shown, R, out, name):
    """(2026-11-30, a trial, off unless asked) the model says which traced strokes are not wire, from the numbered strokes"""
    import circuit_cv as CC, cvkit as K, pipeline2 as P2
    ids = CC.draw_ids(K.load(shown), R, os.path.join(out, name + '_strokes.png'))
    a = P2.call(key, [shown, ids], STROKE_PROMPT, 'medium', 3000); a['image'] = ids
    return a


def pinned_strokes(R0, drop, circuits):
    """stroke ids among `drop` that a part's pin sits on: the pin is on the stroke (within the stroke width + 2 px) and no stroke
    that was kept is as near (nearer than a stroke width + 2 px more)"""
    import wire_split as WS
    t = R0.get('stroke') or 2; drop = {int(i) for i in drop}; out = set()
    for c in circuits:
        P = {str(k).lower(): v for k, v in (c.get('pins') or {}).items()} if isinstance(c.get('pins'), dict) else {}
        for e in parse(c.get('netlist')):
            for xy in P.get(e['name'].lower()) or []:
                if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)):
                    continue
                ds = sorted((WS.seg_dist(xy[0], xy[1], s['p']), s['id']) for s in R0['segs'])
                if not ds:
                    continue
                d0, i0 = ds[0]; kept = [d for d, i in ds if i not in drop]
                if i0 in drop and d0 <= t + 2 and (not kept or kept[0] - d0 > t + 2):
                    out.add(i0)
    return sorted(out)


def run_figure(key, pdf, page_no, rect, out, name, tell=lambda step, **info: None, strokes=None, plan=None, repair=False):
    """the circuit route for one figure, as the demo service runs it; tell(step, ...) reports 'read', 'solve' and 'check'. Opens when
    the fresh check call says the reading is right, at least one circuit is computed, and no printed value that does not rest on
    a stand-in value disagrees. Logic circuits still go the gate route of circuit_route. Returns {'opened', 'reason', 'html', 'usd',
    'record', 'fallback'}; fallback 'explain' when the figure has nothing to compute."""
    import pymupdf
    import circuit_cv as CC, circuit_route as CRT, cvkit as K, figure_find as FF
    shown, clean, why = CRT.cut(pdf, page_no, rect, out, name)
    im = K.load(clean); R = CC.read(im)
    # (2026-11-30) strokes that are not wire, taken out before the reading: a list of stroke ids (a test with chosen strokes), or
    # 'choose' (the stroke-choice call; also with the environment variable CIRCUIT_STROKES=choose). Off by default.
    strokes = strokes if strokes is not None else (os.environ.get('CIRCUIT_STROKES') or None)
    srec = None
    if strokes == 'choose':
        sc = stroke_call(key, shown, R, out, name); drop = [i for i in ((sc['answer'] or {}).get('not_wire') or []) if isinstance(i, int)]
        srec = {'how': 'choose', 'answer': sc['answer'], 'usd': sc['usd'], 'seconds': sc['seconds'], 'drop': drop}
        tell('strokes', usd=sc['usd'], seconds=sc['seconds'], answer=sc['answer'], image=sc['image'])
    elif isinstance(strokes, (list, tuple)):
        drop = [int(i) for i in strokes]; srec = {'how': 'given', 'drop': drop}
    R0 = R
    if srec:
        srec['segs_before'] = len(R['segs']); R = CC.without(R, srec['drop'])
    tagged = CC.draw_tags(K.load(shown), R, os.path.join(out, name + '_tags.png'), grid=True)
    page = pymupdf.open(pdf)[page_no - 1]; pp = FF.page_png(page, os.path.join(out, name + '_page.png'), 1500)
    a = read_call(key, shown, tagged, pp); usd = a['usd'] + (srec or {}).get('usd', 0.0); A = a['answer'] or {}
    rec = {'answer': A, 'cleaned': why, 'reading': {k: R[k] for k in ('segs', 'nets', 'parts', 'dots', 'circles', 'stroke', 'W', 'H')},
           'answer_raw': json.loads(json.dumps(A))}                            # as the model gave it: the split rewrites the node tables
    if srec:
        rec['strokes'] = srec
    if a['answer'] is None:                                                      # paid for but unread: keep what came back (2026-11-30)
        rec['answer_unread'] = {k: a.get(k) for k in ('raw', 'stop_reason', 'output_tokens', 'parse_error')}
    tell('read', usd=a['usd'], seconds=a['seconds'], answer=A, tagged=tagged)

    def res(opened, reason, html=None, fallback=None):
        return {'opened': opened, 'reason': reason, 'html': html, 'usd': usd, 'record': rec, 'fallback': fallback}
    if not A:
        return res(False, '회로 읽기 답을 읽지 못했습니다.')
    if A.get('kind') == 'logic':                                                 # the Verilog route (one more reading call)
        import circuit_verilog as CV
        if srec:                                                                 # (2026-12-01) the stroke choice was tried on analog figures
            R = R0; srec['used'] = False                                         # only: a logic figure goes on with the full tracing, as before
            tagged = CC.draw_tags(K.load(shown), R, os.path.join(out, name + '_tags.png'), grid=True)
        prep = (shown, tagged, pp, R, page)
        cut_ = logic_bodies(im, R, A.get('logic_parts'))                         # gate bodies and block frames read as wire join signals:
        if cut_:                                                                 # cut them out and read the picture again before the Verilog call
            R2 = CC.read(im, cuts=list(cut_.values())); rec['logic_cuts'] = {k: list(v) for k, v in cut_.items()}
            prep = (shown, CC.draw_tags(K.load(shown), R2, os.path.join(out, name + '_tags2.png'), grid=True), pp, R2, page)
        out_ = CV.run_figure(key, pdf, page_no, rect, out, name + '_v', tell, prepared=prep, bodies=list(cut_.values()) if cut_ else None)
        usd += out_['usd']; rec['logic'] = out_['record']
        r_ = res(out_['opened'], out_['reason'], out_['html'], out_.get('fallback')); r_['logic'] = True
        return r_
    R_drop = R                                                                   # the reading without the dropped strokes: every attempt starts from it

    def attempt(A):
        """(2026-12-01) one answer taken through the measurements: {'ok', 'reason', 'problems', ...}. problems: what was measured, in
        words for the model, when the figure would not open (empty when there is nothing a second answer could change)"""
        nonlocal usd
        R = R_drop
        if srec:
            srec.pop('put_back', None); srec.pop('mended', None)
        circuits = [normalize(c) for c in A.get('circuits') or [] if isinstance(c, dict) and parse(c.get('netlist'))]
        if circuits and srec and srec['drop']:                                       # (2026-12-01) a pin sits on wire: a stroke the choice took
            back = pinned_strokes(R0, srec['drop'], circuits)                        # out that a part's pin sits on is put back (the short lead
            if back:                                                                 # from a battery to its ground symbol was taken for part of
                srec['put_back'] = back                                              # the symbol, and the check failed: 99b40a4e2a16)
            R, more = mend_wires(R, R0, srec['drop'], back, circuits)               # and wire no pin sits on, found by what the drawing cannot carry
            if more:
                srec['mended'] = more; srec['put_back'] = [i for i in back if i in set(R.get('put_back') or [])]   # a pinned stroke the mended wire made needless is out again
        if circuits:
            R, rep = apply_pins(R, circuits)
            rec['reading'] = {k: R[k] for k in ('segs', 'nets', 'parts', 'dots', 'circles', 'stroke', 'W', 'H')}   # with what was put back or cut
            if rep:
                rec['split'] = {'report': rep, 'cut': R.get('cut'), 'nodes': [c.get('nodes') for c in circuits]}
        if not circuits:
            tell('solve', ok=False, notes=['계산할 회로가 없다고 읽었습니다: %s' % (A.get('not_computed') or A.get('kind'))])
            return {'ok': False, 'reason': '계산할 회로가 없는 그림입니다(%s). 짚어 보기로 보여 줄 수 있습니다.' % (A.get('not_computed') or A.get('kind')), 'fallback': 'explain', 'problems': []}
        measured = [measure(c) for c in circuits]
        rec['measured'] = [{k: (v if k != 'elements' else [e['line'] for e in v]) for k, v in m.items()} for m in measured]
        good = [(c, m) for c, m in zip(circuits, measured) if m['ok']]
        notes = ['%s: ngspice가 풀지 못함: %s' % (c.get('panel') or c.get('title_ko') or '회로', m['error'][:160]) for c, m in zip(circuits, measured) if not m['ok']]
        if A.get('not_computed'):
            notes.append('계산하지 않은 부분: %s' % A['not_computed'])
        cmp = [dict(x, panel=c.get('panel')) for c, m in good for x in m['compare']]
        tell('solve', ok=bool(good), netlist=[l for c in circuits for l in lines_of(c.get('netlist'))], ground='0', omega=None, notes=notes,
             compare=[dict(x, solved=None if x['solved'] is None else (round(abs(x['solved']), 6) if isinstance(x['solved'], complex) else round(x['solved'], 6))) for x in cmp])
        if not good:
            return {'ok': False, 'reason': '읽은 회로를 ngspice가 풀지 못했습니다: %s' % '; '.join(notes)[:200], 'problems': problems_of('solve', pairs=[(c, m) for c, m in zip(circuits, measured) if not m['ok']])}
        drawn = draw(K.load(shown), R, circuits, os.path.join(out, name + '_reading.png'))
        notes_ = check_notes(circuits, A.get('not_computed')); rec['check_notes'] = notes_
        c = check_call(key, shown, drawn, notes_); usd += c['usd']; C = c['answer'] or {}; rec['check'] = C
        if c['answer'] is None or not C.get('verdict'):                              # paid for but unread, or read with no verdict: keep what
            rec['check_unread'] = {k: c.get(k) for k in ('raw', 'stop_reason', 'output_tokens', 'parse_error')}   # came back (2026-11-30)
        tell('check', usd=c['usd'], seconds=c['seconds'], answer=C, drawn=drawn)
        if C.get('verdict') != 'right':
            return {'ok': False, 'reason': '다시 그린 회로가 검증을 통과하지 못했습니다: %s' % (C.get('note') or '이유 없음'), 'problems': problems_of('check', check=C)}
        bad = [x for x in cmp if x['match'] is False]
        if bad:
            return {'ok': False, 'reason': '책에 적힌 값과 계산한 값이 다릅니다: ' + ', '.join('%s (책 %s)' % (x['symbol'], x['printed']) for x in bad), 'problems': problems_of('printed', bad=bad)}
        n_ok = sum(1 for x in cmp if x['match'])
        checked = '다시 그린 회로를 원본과 맞춰 확인했어요.' + (' 책에 적힌 값 %d개와도 일치해요.' % n_ok if n_ok else '')
        return {'ok': True, 'reason': checked, 'R': R, 'good': good, 'drawn': drawn}

    T = attempt(A)
    if not T['ok'] and repair and T.get('problems'):                             # written once more, with what was measured
        first = {'reason': T['reason'], 'problems': T['problems'], 'answer_raw': rec.get('answer_raw'), 'check': rec.get('check')}
        a2 = read_call(key, shown, tagged, pp, earlier=rec.get('answer_raw'), problems=T['problems']); usd += a2['usd']; A2 = a2['answer'] or {}
        rec['repair'] = {'first': first, 'usd': a2['usd'], 'seconds': a2['seconds'], 'opened': False}
        tell('read', usd=a2['usd'], seconds=a2['seconds'], answer=A2, tagged=tagged, repaired=T['problems'], before_usd=a['usd'])
        if A2 and A2.get('kind') != 'logic' and isinstance(A2.get('circuits'), list):
            A = A2; rec['answer'] = A2; rec['answer_raw'] = json.loads(json.dumps(A2))
            for k in ('check', 'check_unread', 'check_notes', 'split', 'measured'):
                rec.pop(k, None)
            T = attempt(A2); rec['repair']['opened'] = T['ok']; rec['repair']['reason'] = T['reason']
        else:
            rec['repair']['unread'] = {k: a2.get(k) for k in ('raw', 'stop_reason', 'output_tokens', 'parse_error')}
    if not T['ok']:
        return res(False, T['reason'], fallback=T.get('fallback'))
    R, good, drawn, checked = T['R'], T['good'], T['drawn'], T['reason']
    gc = [g[0] for g in good]
    # (2026-12-01) plan='ask': once the figure is going to open, the model says what to move and watch in each circuit
    # (circuit_plan); the page then shows those controls, curves and regions instead of a slider on every element. A plan that
    # is missing, unread or empty after the measurements leaves the page as it was; nothing here can lock the figure.
    if plan == 'ask':
        import circuit_plan as CP
        try:
            pc = CP.plan_call(key, shown, drawn, gc); usd += pc['usd']
            rec['plan'] = {'answer': pc['answer'], 'usd': pc['usd'], 'seconds': pc['seconds'], 'attached': CP.attach(gc, pc['answer'])}
            if pc['answer'] is None:
                rec['plan']['unread'] = {k: pc.get(k) for k in ('raw', 'stop_reason', 'output_tokens', 'parse_error')}
        except Exception as ex:
            rec['plan'] = {'error': repr(ex)[:200], 'usd': 0.0, 'seconds': 0.0, 'attached': 0}
    item = view_item(R, gc, [g[1] for g in good], None, rect, page, CRT.src_name(pdf), A.get('title_ko') or '회로', checked)
    if any(c.get('choices') or c.get('choices_report') for c in item['circuits']):  # (2026-12-01) the positions of switches the checks kept
        rec['choices'] = [{'title': c['title'], 'kept': ['%s: %s (drawn: %s)' % (ch['label'], ' / '.join(ch['names']), ch['names'][ch['drawn']]) for ch in c.get('choices') or []],
                           'left_out': c.get('choices_report') or []} for c in item['circuits']]
    if rec.get('plan') is not None:                                              # what the measurements kept of each plan
        rec['plan']['kept'] = [{'title': c['title'], 'controls': [k.get('label') or k['name'] for k in c['knobs'] if k.get('plan')],
                                'curves': len((c.get('plan') or {}).get('plots') or []), 'regions': (c.get('plan') or {}).get('regions') or [],
                                'left_out': (c.get('plan') or {}).get('report') or []} for c in item['circuits']]
        tell('plan', usd=rec['plan']['usd'], seconds=rec['plan']['seconds'], kept=rec['plan']['kept'], error=rec['plan'].get('error'))
    return res(True, checked, CRT.page_html([item]))
