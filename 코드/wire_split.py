# Constraint-based wire nets (2026-11-29): the reading says where each part's pins are and which node each pin is on; the code
# measures how the traced strokes must be cut so that pins on different nodes are on different nets, and the fewest pixels of ink
# are taken out of the wiring. The tracer (circuit_cv.read) takes every long straight stroke for a wire, so the plate of a MOSFET or
# the frame of a switch drawn as a box joins its drain and source; the reading model sees the symbol but cannot split a net, only
# join nets ("nodes"). Here the model judges (which pins are different nodes), the code measures (which strokes separate them, by a
# minimum cut over the stroke graph), and the result is checked again by drawing it (the route's check call).
# (2026-12-01) Analog figures have their part bodies taken out before the reading (the stroke choice of circuit_spice.run_figure):
# over the 54 circuits of the full run no net was cut there. The cut still works for logic figures, which have no stroke choice.
# Taken out the same day, after a replay of those 54 and of 3 logic figures gave the same result without them (분야확장시험/규칙정리/
# replay_wire_rules.py): the pruning of idle loops, the cheaper cut inside a part's box, the joining of nets by pins and the
# dropping of strokes inside split (circuit_cv.without does that now). The file as it was: 보관/wire_split_2026-12-01.py.
import numpy as np


def seg_dist(px, py, p):
    x0, y0, x1, y1 = p; dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, ((px - x0) * dx + (py - y0) * dy) / L2))
    return float(np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)))


def snap(segs, xy, reach, net=None):
    """the stroke a pin sits on: the nearest within reach, or None. net: the traced net the reading names for the pin (it reads the
    coloured, named nets well); the position then only has to tell apart places on that net, not neighbouring wires 20 px apart"""
    best = None
    nets = set(net if isinstance(net, (list, tuple, set)) else [net]) if net else set()
    pool = [s for s in segs if s['net'] in nets] if nets and any(s['net'] in nets for s in segs) else segs
    for s in pool:
        d = seg_dist(xy[0], xy[1], s['p'])
        if d <= reach and (best is None or d < best[0]):
            best = (d, s['id'])
    return best[1] if best else None


def _cut(ids, links, cost, src, dst):
    """the strokes to take out so that no chain of joined strokes runs from a stroke in src to one in dst (minimum total cost,
    vertex cut by node splitting); None if a stroke is in both"""
    import networkx as nx
    if set(src) & set(dst):
        return None
    G = nx.DiGraph()
    for i in ids:
        G.add_edge(('i', i), ('o', i), capacity=cost[i])
    for a, b in links:
        if a in ids and b in ids:
            G.add_edge(('o', a), ('i', b)); G.add_edge(('o', b), ('i', a))      # no capacity: unbounded
    for i in src:
        G.add_edge('S', ('i', i))
    for i in dst:
        G.add_edge(('o', i), 'T')
    try:
        val, (A, B) = nx.minimum_cut(G, 'S', 'T')
    except nx.NetworkXUnbounded:
        return None
    return [i for i in ids if ('i', i) in A and ('o', i) in B]


def _break(segs, links, at, t):
    """(2026-12-02) One stroke that carries two terminals of the same part on different nodes is broken between them: the ink
    between a part's own terminals is the part, not wire. A diode drawn with the wire running through its triangle is traced as
    one stroke from the anode's wire to the cathode's; the cut below works between strokes and could only give up there ("pins of
    different nodes on one stroke"), the two nodes kept one colour and the check call refused a right reading (채점대: 3 of the 9
    right readings that stayed locked). at: [(stroke id, node, xy, part)]. Returns (segs', links', the spans taken out, report)."""
    byid = {s['id']: s for s in segs}; on = {}
    for sid, node, xy, part in at:
        if part:
            on.setdefault(sid, []).append((node, xy, part))
    out = list(segs); links = list(links); spans = []; report = []; nxt = max([s['id'] for s in segs] + [0]) + 1
    for sid, ps in on.items():
        s = byid[sid]; x0, y0, x1, y1 = s['p']; dx, dy = x1 - x0, y1 - y0; L = float(np.hypot(dx, dy))
        if L < 1.0 or len({n for n, _, _ in ps}) < 2:
            continue
        ps = sorted(((((xy[0] - x0) * dx + (xy[1] - y0) * dy) / (L * L), node, part) for node, xy, part in ps), key=lambda v: v[0])
        ps = [(min(1.0, max(0.0, u)), node, part) for u, node, part in ps]
        gaps = [(a[0], b[0]) for a, b in zip(ps, ps[1:]) if a[1] != b[1] and a[2] == b[2] and (b[0] - a[0]) * L >= 1.0]
        if not gaps:
            continue
        edges = [0.0] + [v for g in gaps for v in g] + [1.0]                    # kept pieces: edges[0..1], edges[2..3], ...
        pieces = []
        for k in range(0, len(edges), 2):
            a, b = edges[k], edges[k + 1]
            if (b - a) * L >= 1.0:
                pieces.append(dict(s, id=nxt, p=(x0 + a * dx, y0 + a * dy, x0 + b * dx, y0 + b * dy))); nxt += 1
        out = [q for q in out if q['id'] != sid] + pieces
        new_links = []
        for a, b in links:                                                      # what was joined to the stroke is joined to the piece it touches
            if sid not in (a, b):
                new_links.append((a, b)); continue
            other = b if a == sid else a
            if other == sid or other not in byid:
                continue
            op = byid[other]['p']
            near = lambda pc: min(seg_dist(op[0], op[1], pc['p']), seg_dist(op[2], op[3], pc['p']), seg_dist(pc['p'][0], pc['p'][1], op), seg_dist(pc['p'][2], pc['p'][3], op))
            best = min(pieces, key=near) if pieces else None
            if best is not None and near(best) <= 2 * t + 4:
                new_links.append((best['id'], other))
        links = new_links
        for a, b in gaps:
            spans.append((x0 + a * dx, y0 + a * dy, x0 + b * dx, y0 + b * dy))
        report.append({'net': s['net'], 'stroke': sid, 'broken_between': sorted({p for _, _, p in ps}), 'px': round(sum((b - a) * L for a, b in gaps), 1)})
        for pc in pieces:
            byid[pc['id']] = pc
    return out, links, spans, report


def split(R, pins):
    """R: circuit_cv.read output (with 'links'); pins: [{'xy': (x, y), 'node': name, 'nets': the nets named for that node, 'part':
    the part the pin belongs to when the figure draws it}] from the reading. Returns (R', report): R' with the cut strokes left
    out of 'segs', the pieces of a cut net named after it (n7a, n7b, ...), and 'pins_on': [(net the pin sits on or None, node)]
    per pin that found a stroke."""
    t = R.get('stroke') or 2; reach = 4 * t + 10
    segs = R['segs']
    links = [tuple(l) for l in R.get('links') or []]

    def locate(segs):
        byid = {s['id']: s for s in segs}; at = []
        for q in pins:
            nn = q.get('nets') or q.get('net')
            sid = snap(segs, q['xy'], 3 * reach if nn else reach, nn)
            if sid is not None and nn:                                          # the pin sits on another net's stroke and the named ones are
                u = snap(segs, q['xy'], t + 2)                                  # clearly farther: the position wins (2026-11-29, a switch's
                if u is not None and byid[u]['net'] != byid[sid]['net']:        # pin on the box's edge was put on a ground wire 60 px away
                    du = seg_dist(q['xy'][0], q['xy'][1], byid[u]['p'])         # because the reading named the ground's nets)
                    dn = seg_dist(q['xy'][0], q['xy'][1], byid[sid]['p'])
                    if dn - du > 2 * t + 4:
                        sid = u
            if sid is None and nn:                                              # the named nets are nowhere near: the position wins (a
                sid = snap(segs, q['xy'], reach)                                # reading gave a drain the output's nets, but the drain lead
                                                                                # was traced into the ground net, 2026-11-29)
            if sid is not None:
                at.append((sid, q['node'], q['xy'], q.get('part')))
        return at
    at = locate(segs)
    segs, links, spans, broken = _break(segs, links, at, t)
    if broken:
        at = locate(segs)                                                       # the pins found again on the pieces
    at = [(sid, node) for sid, node, _, _ in at]
    byid = {s['id']: s for s in segs}
    cost = {s['id']: max(float(np.hypot(s['p'][2] - s['p'][0], s['p'][3] - s['p'][1])), 1.0) for s in segs}
    for sid, _ in at:
        cost[sid] = 1e9                                                         # a pin's own stroke is a wire
    nets = {}
    for s in segs:
        nets.setdefault(s['net'], []).append(s['id'])
    removed, report = set(), list(broken)
    for net, ids in nets.items():
        groups = {}
        for sid, node in at:
            if byid[sid]['net'] == net:
                groups.setdefault(node, set()).add(sid)
        if len(groups) < 2:
            continue
        for node, g in groups.items():                                          # isolate each node's pins from the others'
            other = set().union(*[h for n, h in groups.items() if n != node])
            c = _cut([i for i in ids if i not in removed], links, cost, g, other)
            if c is None:
                report.append({'net': net, 'node': node, 'cut': None, 'why': 'pins of different nodes on one stroke'})
                continue
            if c:
                removed |= set(c); report.append({'net': net, 'node': node, 'cut': c, 'px': round(sum(cost[i] for i in c), 1)})
    keep = [s for s in segs if s['id'] not in removed]; kid = {s['id'] for s in keep}
    parent = {i: i for i in kid}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a, b in links:
        if a in kid and b in kid:
            parent[find(a)] = find(b)
    # names: a net that was not split keeps its name; the pieces of a split one are named after it (n7a, n7b, ...), so the
    # reading's names still mean what they meant
    comp = {}
    for s in keep:
        comp.setdefault(find(s['id']), []).append(s)
    names = {}; olds = {}
    for r, ss in comp.items():
        olds.setdefault(ss[0]['net'], []).append(r)
    for old, rs in olds.items():
        rs.sort(key=lambda r: -len(comp[r]))
        for k, r in enumerate(rs):
            names[r] = old if len(rs) == 1 else old + 'abcdefghijklmnopqrstuvwxyz'[min(k, 25)]
    newid = {s['id']: k for k, s in enumerate(keep)}                            # ids renumbered: R['nets'] indexes R['segs'] by id
    out = [dict(s, id=newid[s['id']], net=names[find(s['id'])]) for s in keep]
    nn = {}
    for s in out:
        nn.setdefault(s['net'], []).append(s['id'])
    links2 = [(newid[a], newid[b]) for a, b in links if a in newid and b in newid]
    pinned_to = [(names[find(sid)] if sid in kid else None, node) for sid, node in at]
    return dict(R, segs=out, nets=nn, links=links2, cut=[byid[i]['p'] for i in sorted(removed)] + [tuple(round(v, 1) for v in sp) for sp in spans], pins_on=pinned_to), report


def _move(R2, entries):
    """a net that the node table puts under one node but that carries pins of another node only (none of its own) goes to that
    node (2026-11-29: a switch's lower lead was listed under the output node, while the reading's own pin for the switch's ground
    end sat on it; 2026-12-01: a 0 V meter the reading adds in a drawn wire leaves the wire under the meter's far node, and the
    part's pin on it says which node it is). Changes the tables in place; returns [(circuit, net, from, to)]."""
    claim = {}
    for net, node in R2['pins_on']:
        if net:
            claim.setdefault(net, set()).add(node)
    out = []
    for ci, (tbl, _) in enumerate(entries):
        for net, nodes in claim.items():
            mine = {x.split(':', 1)[1] for x in nodes if x.startswith('%d:' % ci)}
            if len(mine) != 1:
                continue
            to = next(iter(mine))
            for nd, nets in list(tbl.items()):
                nets = nets if isinstance(nets, list) else [nets]
                if nd != to and net in nets:
                    tbl[nd] = [n for n in nets if n != net]
                    if to in tbl:
                        if net not in tbl[to]:
                            tbl[to] = (tbl[to] if isinstance(tbl[to], list) else [tbl[to]]) + [net]
                    out.append((ci, net, nd, to))
    return out


def split_tables(R, entries):
    """split() for a route's reading: entries = [(node table {node: [nets]}, [(node, (x, y)), ...])], one per circuit. The pins' nets
    are the table's nets for their node; the tables are rewritten to the pieces (a piece goes to the node whose pins are on it; a
    piece no pin is on stays with every node that had its net, if no other node of that circuit claims it). Returns (R', report)."""
    import re
    pins = []
    for ci, (tbl, ps) in enumerate(entries):
        for row in ps:
            nd, xy = row[0], row[1]; part = row[2] if len(row) > 2 else None    # (2026-12-02) the part a drawn terminal belongs to
            if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)):
                continue
            v = tbl.get(nd); nets = v if isinstance(v, list) else ([v] if v else [])
            pins.append({'xy': (float(xy[0]), float(xy[1])), 'node': '%d:%s' % (ci, nd), 'nets': [str(n) for n in nets],
                         'part': '%d:%s' % (ci, part) if part else None})
    if not pins:
        return R, []
    R2, rep = split(R, pins)
    moved = _move(R2, entries)
    # (2026-12-01) a net that carries a part's pin but is in no node table (a lead put back after the stroke choice, a lead the
    # reading did not list) belongs to that pin's node: the tables below take it in, also when nothing was cut
    listed = [{str(n) for v in tbl.values() for n in (v if isinstance(v, list) else [v])} for tbl, _ in entries]
    unlisted = any(net and net not in listed[int(node.split(':', 1)[0])] for net, node in R2['pins_on'])
    if not rep and not moved and not unlisted:
        return R, []
    if not rep or moved:
        rep = list(rep) + [{'moved': moved}]
    pieces = {}
    for s_ in R2['segs']:
        old = re.sub(r'[a-z]$', '', s_['net'])
        if old != s_['net']:
            pieces.setdefault(old, set()).add(s_['net'])
    claim = {}
    for net, node in R2['pins_on']:
        if net:
            claim.setdefault(net, set()).add(node)
    for ci, (tbl, _) in enumerate(entries):
        for nd, nets in list(tbl.items()):
            nets = nets if isinstance(nets, list) else [nets]; out = []
            for n in nets:
                if n not in pieces:
                    out.append(n); continue
                mine = [p for p in sorted(pieces[n]) if '%d:%s' % (ci, nd) in claim.get(p, ())]
                free = [p for p in sorted(pieces[n]) if not any(x.startswith('%d:' % ci) for x in claim.get(p, ()))]
                out += mine or free
            tbl[nd] = out
        for net, nodes in claim.items():                                         # a piece the pins put on a node whose table had no net
            for x in nodes:                                                      # for it (a source lead on ground, "0": [])
                ci_, nd = x.split(':', 1)
                if int(ci_) == ci and nd in tbl and not any(net in v for v in tbl.values()):
                    tbl[nd].append(net)
    return R2, rep
