# Stricter stem verification (2026-11-28). Written before the run:
#   - why: in the held-out run the judge wrote "ring at n=7 sits slightly low" and still gave misplaced_rings = 0 (f454).
#   - change: the question now defines "misplaced" to include a ring that is even slightly off its dot, names the usual
#     mistakes (a ring on a printed number, on an arrow, below the axis where nothing is drawn), and asks for one yes/no
#     answer "every_ring_exact" and a count of rings it is unsure about. The verdict is right only when the old rule holds
#     AND every_ring_exact is true AND unsure_rings is 0.
#   - the tracer is the current stem_trace.py (with the digit and short-bar rules of the same day).
#   - figures: the 20 stem figures of the TA sample (development) and the 6 stem figures opened in the held-out run (B).
#   - compared with: the first judge on the same figures (S3_줄기심판_결과.csv, held-out records), and Claude's reading of the
#     overlays afterwards. The prompt and the rule are not changed after the run.
# Usage (from 19_상호작용PDF): python -I 설계/통합설계/실험/S3_줄기심판2.py run <keyfile> <usd cap> | score
import base64, csv, io, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, '코드')); sys.path.insert(0, HERE)
import S3_줄기심판 as J1
MODEL, IU, OU = J1.MODEL, J1.IU, J1.OU
OUT = os.path.join(HERE, 'S3_줄기심판2')
PROMPT = J1.PROMPT.replace(
    ' "note": "one short phrase"\n}',
    ' "every_ring_exact": true or false,\n "unsure_rings": 0,\n "note": "one short phrase"\n}'
).replace(
    '- "misplaced_rings": how many rings belong to a real bar but do not sit on its sample dot, for example at the far end of an axis line that passes through the dot.',
    '- "misplaced_rings": how many rings belong to a real sample but are not centred on its dot. A ring that is even slightly above, below or beside its dot counts.\n'
    '- "extra_rings" includes any ring on a printed number or letter, on an arrow or a leader line, or below or above the axis where no sample is drawn.\n'
    '- "every_ring_exact": true only if every ring sits exactly on a printed sample (on its dot, or on the axis for a zero sample) and every printed sample of that panel has a ring. Any doubt: false.\n'
    '- "unsure_rings": how many rings you cannot judge with confidence (too small, crowded, or covering something).')


def verdict(a):
    return 'right' if J1.verdict(a) == 'right' and a.get('every_ring_exact') is True and a.get('unsure_rings') == 0 else 'wrong'


def items():
    out = []
    for r in csv.DictReader(io.open(os.path.join(HERE, 'TA_표본.csv'), encoding='utf-8-sig')):
        if r['type'] == '표본·줄기':
            x = (json.load(io.open(os.path.join(HERE, 'TA_고르기', r['id'] + '.json'), encoding='utf-8')).get('answer') or {}).get('x_axis')
            out.append(('dev', r['id'], os.path.join(ROOT, '새PDF평가', '그림', r['id'] + '.png'), str(x)))
    B = os.path.join(ROOT, '처음보는자료', 'B_결과')
    for f in sorted(os.listdir(B)):
        if f.endswith('.json') and '_' not in f and f != 'hint.json':
            r = json.load(io.open(os.path.join(B, f), encoding='utf-8'))
            if r['status'] == 'opened' and r.get('kind') == 'stem':
                out.append(('held-out', r['id'], os.path.join(ROOT, '처음보는자료', 'B_같은교재', r['id'] + '.png'), str(r['call1']['x_axis'])))
    return out


def views(i, src, x):
    import numpy as np, cv2
    import cvkit as K, gencv as GV, candidates as C, stem_trace as ST
    os.makedirs(OUT, exist_ok=True); a, b, gj = os.path.join(OUT, i + '_clean.png'), os.path.join(OUT, i + '_over.png'), os.path.join(OUT, i + '_stems.json')
    if not os.path.exists(b):
        im, f = GV.normalise(K.load(src)); g = ST.trace(im, C.find(im), x); ST.overlay(im, g, b)
        io.open(gj, 'w', encoding='utf-8').write(json.dumps(g))
        H, W = im.shape[:2]; s = max(1.0, 900.0 / max(W, H)); s = min(s, 2400.0 / max(W, H)) if max(W, H) * s > 2400 else s
        ov = cv2.imdecode(np.fromfile(b, np.uint8), cv2.IMREAD_COLOR); cl = (im[..., ::-1] * 255).astype(np.uint8)
        if s != 1.0:
            size = (int(round(W * s)), int(round(H * s))); cl = cv2.resize(cl, size, interpolation=cv2.INTER_CUBIC); ov = cv2.resize(ov, size, interpolation=cv2.INTER_CUBIC)
        cv2.imencode('.png', cl)[1].tofile(a); cv2.imencode('.png', ov)[1].tofile(b)
    return a, b


def spent():
    return sum(json.load(io.open(os.path.join(OUT, f), encoding='utf-8')).get('usd') or 0 for f in os.listdir(OUT) if f.endswith('_judge.json')) if os.path.isdir(OUT) else 0.0


def main():
    mode = sys.argv[1]; I = items()
    if mode == 'run':
        import requests
        key = io.open(sys.argv[2], encoding='utf-8').read().strip(); cap = float(sys.argv[3])
        for grp, i, src, x in I:
            outf = os.path.join(OUT, i + '_judge.json')
            if not x.startswith('L') or os.path.exists(outf):
                continue
            if spent() + 0.1 > cap:
                sys.exit('cap: spent $%.4f, stopped before %s' % (spent(), i))
            a, b = views(i, src, x); t0 = time.time()
            r = requests.post('https://api.anthropic.com/v1/messages', timeout=600, headers={'x-api-key': key, 'anthropic-version': '2026-10-21', 'content-type': 'application/json'},
                              json={'model': MODEL, 'max_tokens': 3000, 'output_config': {'effort': 'medium'}, 'messages': [{'role': 'user', 'content': [
                                  {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(open(a, 'rb').read()).decode()}},
                                  {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(open(b, 'rb').read()).decode()}},
                                  {'type': 'text', 'text': PROMPT}]}]})
            if r.status_code != 200:
                sys.exit('%s: HTTP %d %s' % (i, r.status_code, r.text[:200].replace(key, '<key>')))
            j = r.json(); u = j.get('usage', {})
            text = ''.join(x_.get('text', '') for x_ in j.get('content', []) if x_.get('type') == 'text')
            rec = {'id': i, 'group': grp, 'usd': round((u.get('input_tokens') or 0) * IU / 1e6 + (u.get('output_tokens') or 0) * OU / 1e6, 6), 'raw': text}
            try:
                rec['answer'] = json.loads(text[text.find('{'):text.rfind('}') + 1])
            except Exception as e:
                rec['answer'] = None; rec['parse_error'] = str(e)[:200]
            io.open(outf, 'w', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False, indent=1))
            print('%s %s | %s | $%.4f' % (grp, i, verdict(rec['answer'] or {}), rec['usd']), flush=True)
        print('spent $%.4f' % spent())
    old = {r['id']: r['verdict'] for r in csv.DictReader(io.open(os.path.join(HERE, 'S3_줄기심판_결과.csv'), encoding='utf-8-sig'))}
    for grp, i, src, x in I:
        if grp == 'held-out':
            old[i] = 'right'                                                    # these were opened, so the first judge called them right
    rows = []
    for grp, i, src, x in I:
        f = os.path.join(OUT, i + '_judge.json')
        if not os.path.exists(f):
            continue
        a = json.load(io.open(f, encoding='utf-8')).get('answer') or {}
        rows.append({'id': i, 'group': grp, 'scope': J1.OUT_SCOPE.get(i, 'in'), 'first_judge': old.get(i), 'strict_judge': verdict(a), 'exact': a.get('every_ring_exact'),
                     'unsure': a.get('unsure_rings'), 'missed_bars': a.get('missed_bars'), 'missed_zero': a.get('missed_zero_dots'), 'extra': a.get('extra_rings'),
                     'misplaced': a.get('misplaced_rings'), 'note': a.get('note')})
    with io.open(os.path.join(HERE, 'S3_줄기심판2_결과.csv'), 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    o = io.open(os.path.join(HERE, 'S3_줄기심판2_결과.txt'), 'w', encoding='utf-8')
    o.write('%d figures, spent $%.4f\n' % (len(rows), spent()))
    for name, sel in (('dev, inside the first scope', [r for r in rows if r['group'] == 'dev' and r['scope'] == 'in']), ('dev, outside', [r for r in rows if r['group'] == 'dev' and r['scope'] != 'in']),
                      ('held-out (opened before)', [r for r in rows if r['group'] == 'held-out'])):
        o.write('%s (%d): first judge right %d, strict judge right %d\n' % (name, len(sel), sum(r['first_judge'] == 'right' for r in sel), sum(r['strict_judge'] == 'right' for r in sel)))
    for r in rows:
        o.write('  %s %-8s %-20s first %-5s strict %-5s exact %s unsure %s bars %s zero %s extra %s misplaced %s | %s\n' % (
            r['id'], r['group'], r['scope'], r['first_judge'], r['strict_judge'], r['exact'], r['unsure'], r['missed_bars'], r['missed_zero'], r['extra'], r['misplaced'], r['note']))
    o.close()
    print(io.open(os.path.join(HERE, 'S3_줄기심판2_결과.txt'), encoding='utf-8').read().encode('ascii', 'replace').decode())


if __name__ == '__main__':
    main()
