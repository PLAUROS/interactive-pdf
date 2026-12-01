// Math written in plain text, set as a textbook sets it (2026-12-01). One implementation for every result page (ui.inline puts it
// in): until now each page had its own, the region page had none ("y = 1/sqrt(x-2)" was shown as typed), and labels on a figure
// showed "V_r/V_i" with its underscores.
//   MT.sym(s)      a symbol, a label or an expression (math throughout): "V_r/V_i", "y = Vmax*x/(Km + x)", "5 e^{-t/RC}"
//   MT.html(s)     a sentence or a title that has math in it: only what is marked as math (X_y, x^2, sqrt(..)) is set; words stay
//   MT.svg(t, s)   the same as MT.sym into an SVG <text> (tspans), for labels on a figure
// What is read: X_y and X_{..} subscripts, x^2, e^{..}, e^(-x) and cosh^-1 superscripts, sqrt(..), \overline{..}, Greek names
// (omega, \beta), * as a product, - as a minus sign, <= >= !=. One-letter quantities are italic; digits, units, function names
// (sin, exp) and word-like subscripts (max, sat, out) are upright.
const MT = (() => {
  const GK = {alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', Delta: 'Δ', epsilon: 'ε', theta: 'θ', lambda: 'λ', mu: 'μ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', phi: 'φ', omega: 'ω', Omega: 'Ω', infty: '∞'};
  const GKRE = new RegExp('^\\\\?(' + Object.keys(GK).join('|') + ')(?![A-Za-z])');
  const UP = new Set(['sat', 'max', 'min', 'on', 'off', 'th', 'eq', 'in', 'out', 'forced', 'avg', 'rms', 'pp', 'ref', 'peak', 'dc', 'ac', 'tot', 'cm', 'osc']);
  const esc = s => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const isL = c => /[A-Za-z]/.test(c || ''), isG = c => /[α-ωΑ-Ω]/.test(c || '');
  // the inside of a subscript: digits and word-like parts upright, the rest italic
  const script = x => { const out = []; String(x).replace(/[A-Za-z]+|[α-ωΑ-Ω]+|[^A-Za-zα-ωΑ-Ω]+/g, w => { out.push({k: 't', s: w.replace(/-/g, '−'), i: (isL(w[0]) && !UP.has(w)) || isG(w[0])}); return ''; }); return out; };
  // s from i to the closing character (or the end): nodes {k: 't', s, i} text (i: italic), {k: 'sub' | 'sup' | 'rad' | 'bar', c: nodes}
  function read(s, i, close, math){ const out = []; let m;
    const push = (txt, it) => { const l = out[out.length - 1]; if (l && l.k === 't' && !!l.i === !!it) l.s += txt; else out.push({k: 't', s: txt, i: !!it}); };
    while (i < s.length) { const ch = s[i], rest = s.slice(i);
      if (close && ch === close) return [out, i + 1];
      if (rest.startsWith('\\overline{')) { const r = read(s, i + 10, '}', true); out.push({k: 'bar', c: r[0]}); i = r[1]; continue; }
      if (rest.startsWith('sqrt(') && !isL(s[i - 1])) { const r = read(s, i + 5, ')', true); out.push({k: 'rad', c: r[0]}); i = r[1]; continue; }
      if (ch === '(' && close === ')') { const r = read(s, i + 1, ')', math); out.push({k: 't', s: '('}); r[0].forEach(n => out.push(n)); out.push({k: 't', s: ')'}); i = r[1]; continue; }   // a pair inside sqrt( .. ) or ^( .. )
      if (ch === '_' || ch === '^') { const kind = ch === '_' ? 'sub' : 'sup';
        if (s[i + 1] === '{') { const r = read(s, i + 2, '}', true); out.push({k: kind, c: kind === 'sub' && r[0].every(n => n.k === 't') ? script(r[0].map(n => n.s).join('')) : r[0]}); i = r[1]; continue; }
        if (ch === '^' && s[i + 1] === '(') { const r = read(s, i + 2, ')', true); out.push({k: 'sup', c: r[0]}); i = r[1]; continue; }
        m = (ch === '^' ? /^[-−+]?(?:\d+(?:\.\d+)?|[A-Za-zα-ω])/ : /^[A-Za-z0-9α-ωΑ-Ω]+(?:,[A-Za-z0-9]+)*/).exec(s.slice(i + 1));
        if (m && (out.length || ch === '^')) { out.push({k: kind, c: script(m[0])}); i += 1 + m[0].length; continue; }
        push(ch); i++; continue; }
      if ((m = GKRE.exec(rest)) && (math || rest[0] === '\\') && !isL(s[i - 1])) { push(GK[m[1]], math); i += m[0].length; continue; }
      if ((m = /^[A-Za-z]+/.exec(rest))) { const w = m[0], nx = s[i + w.length];
        if (nx === '_' || (nx === '^' && w.length === 1)) push(w, true);                              // a quantity with a subscript or a power
        else if (!math) push(w);                                                                      // a word of the sentence
        else if (w.length === 1 || /^d[a-zA-Z]$/.test(w) || /^[A-Z]{2}$/.test(w)) push(w, true);       // x, dx, RC
        else if (w.length > 3 && UP.has(w.slice(1)) || (w.length > 2 && UP.has(w.slice(1)) && /[A-Z]/.test(w[0]))) { push(w[0], true); out.push({k: 'sub', c: script(w.slice(1))}); }   // Vmax, Vout
        else push(w);                                                                                 // sin, exp, area, Km
        i += w.length; continue; }
      if (isG(ch)) { push(ch, math || s[i + 1] === '_'); i++; continue; }
      if (math) {
        if ((m = /^(<=|>=|!=|\*\*|\+-)/.exec(rest))) { push({'<=': '≤', '>=': '≥', '!=': '≠', '+-': '±'}[m[1]] || '^'); i += 2; continue; }
        if (ch === '*') { push(/\d\s*$/.test(s.slice(0, i)) && /^\s*\d/.test(s.slice(i + 1)) ? '×' : '·'); i++; continue; }
        if (ch === '-') { push('−'); i++; continue; } }
      else if (ch === '-' && /(^|[\s(=])$/.test(s.slice(0, i)) && /^(\d|\.\d|[A-Za-z]_)/.test(s.slice(i + 1))) { push('−'); i++; continue; }
      push(ch); i++; }
    return [out, i]; }
  const parse = (s, math) => read(String(s == null ? '' : s), 0, null, math)[0];
  // nodes as HTML: an italic letter with what hangs on it is one "sym" (the serif italic of the shared design); the rest is plain
  function html(nodes){ let h = '';
    for (let k = 0; k < nodes.length; k++) { const n = nodes[k];
      if (n.k === 't' && n.i) { let x = '<i>' + esc(n.s) + '</i>'; while (nodes[k + 1] && (nodes[k + 1].k === 'sub' || nodes[k + 1].k === 'sup')) { k++; x += '<' + nodes[k].k + '>' + inner(nodes[k].c) + '</' + nodes[k].k + '>'; } h += '<span class="sym">' + x + '</span>'; }
      else if (n.k === 't') h += esc(n.s);
      else if (n.k === 'sub' || n.k === 'sup') h += '<' + n.k + ' class="mt">' + inner(n.c) + '</' + n.k + '>';
      else if (n.k === 'rad') h += '<span class="mt-rad">√<span>' + html(n.c) + '</span></span>';
      else if (n.k === 'bar') h += '<span class="mt-bar">' + html(n.c) + '</span>'; }
    return h; }
  // inside a script: italic by <i>, upright by "up"; nested scripts keep their own tags
  const inner = c => c.map(n => n.k === 't' ? (n.i ? '<i>' + esc(n.s) + '</i>' : '<span class="up">' + esc(n.s) + '</span>') : n.k === 'sub' || n.k === 'sup' ? '<' + n.k + '>' + inner(n.c) + '</' + n.k + '>' : html([n])).join('');
  // nodes into an SVG <text>: tspans; a script is smaller and shifted, and the line comes back after it
  function svg(t, nodes, NS){ let back = 0;
    const ts = (txt, cls, dy) => { const e = document.createElementNS(NS || 'http://www.w3.org/2000/svg', 'tspan'); if (cls) e.setAttribute('class', cls); const d = (dy || 0) + back; back = 0; if (d) e.setAttribute('dy', d.toFixed(3) + 'em'); e.textContent = txt; t.appendChild(e); return e; };
    const walk = (ns, lvl) => ns.forEach(n => {
      if (n.k === 't') ts(n.s, (n.i ? 'mi' : '') + (lvl ? ' ms' : '') || null, 0);
      else if (n.k === 'sub' || n.k === 'sup') { const d = n.k === 'sub' ? .3 : -.5, flat = n.c.filter(x => x.k === 't'); if (!flat.length) return;
        flat.forEach((x, j) => ts(x.s, 'ms' + (x.i ? ' mi' : ' up'), j ? 0 : d)); back = -d * .8; }                               // the script is set at 0.8 of the size: the way back is shorter in the line's own em
      else if (n.k === 'rad') { ts('√('); walk(n.c, lvl); ts(')'); }
      else if (n.k === 'bar') { const a = t.childNodes.length; walk(n.c, lvl); for (let j = a; j < t.childNodes.length; j++) t.childNodes[j].setAttribute('text-decoration', 'overline'); } });
    walk(nodes, 0); if (back) ts('​', null, 0); }
  return {
    sym: s => html(parse(s, true)),
    html: s => html(parse(s, false)),
    svg: (t, s, NS) => svg(t, parse(s, true), NS),
    parse };
})();
