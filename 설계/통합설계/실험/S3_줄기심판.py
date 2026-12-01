# The stem tracer (코드/stem_trace.py) judged by a verification call: the 20 stem figures of the TA sample, one fresh Opus 5.5 call
# each (effort medium), the figure as printed and the overlay of S3_줄기/. Written before the run (2026-11-28):
#   - verdict "right" only when the answer says: a stem plot, the baseline is right, no missed bar, no missed zero dot, no extra
#     ring, no misplaced ring. Reported next to it: the same without the zero-dot count (dots on the axis are many and small).
#   - no ground truth exists; after the run Claude looks at the overlays of the figures judged wrong and of a few judged right.
#   - six of the 20 are outside the first scope by Claude's reading (f498: dense, no end marks; f444 f455 f514 f523 f553: several
#     small panels) and are reported apart.
# The prompt and the rule are not changed after the run. Limits: one run, judge and builder are Claude models, the tracer was
# made while looking at these figures.
# Usage (from 19_상호작용PDF): python -I 설계/통합설계/실험/S3_줄기심판.py run <keyfile> <usd cap> | score
import base64, csv, io, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, '코드'))
MODEL, IU, OU, MAX_TOKENS, EFFORT = 'claude-opus-5-5', 4.0, 20.0, 3000, 'medium'
FIG, NEW, ANS, VIEW = os.path.join(ROOT, '새PDF평가', '그림'), os.path.join(HERE, 'S3_줄기'), os.path.join(HERE, 'S3_줄기심판'), os.path.join(HERE, 'S3_줄기심판_그림')
OUT_SCOPE = {'f498': 'dense, no end marks', 'f444': 'small panels', 'f455': 'small panels', 'f514': 'small panels', 'f523': 'small panels', 'f553': 'small panels'}
PROMPT = '''The first image is a figure from lecture notes: a stem plot. In a stem plot each sample is a vertical bar standing on a horizontal axis, usually with a dot at its end; a sample whose value is zero is drawn as a dot lying on the axis.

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


def ids():
    return [r['id'] for r in csv.DictReader(io.open(os.path.join(HERE, 'TA_표본.csv'), encoding='utf-8-sig')) if r['type'] == '표본·줄기' and os.path.exists(os.path.join(NEW, r['id'] + '.png'))]


def views(i):
    """the clean picture and the overlay at the same size, enlarged when the figure is small"""
    import numpy as np, cv2
    import cvkit as K, gencv as GV
    os.makedirs(VIEW, exist_ok=True); a, b = os.path.join(VIEW, i + '_clean.png'), os.path.join(VIEW, i + '_over.png')
    if not (os.path.exists(a) and os.path.exists(b)):
        im, f = GV.normalise(K.load(os.path.join(FIG, i + '.png'))); H, W = im.shape[:2]
        s = max(1.0, 900.0 / max(W, H)); s = min(s, 2400.0 / max(W, H)) if max(W, H) * s > 2400 else s
        ov = cv2.imdecode(np.fromfile(os.path.join(NEW, i + '.png'), np.uint8), cv2.IMREAD_COLOR)
        cl = (im[..., ::-1] * 255).astype(np.uint8)
        if s != 1.0:
            size = (int(round(W * s)), int(round(H * s))); cl = cv2.resize(cl, size, interpolation=cv2.INTER_CUBIC); ov = cv2.resize(ov, size, interpolation=cv2.INTER_CUBIC)
        cv2.imencode('.png', cl)[1].tofile(a); cv2.imencode('.png', ov)[1].tofile(b)
    return a, b


def verdict(a, with_dots=True):
    if not isinstance(a, dict):
        return None
    ok = a.get('kind') == 'stem_plot' and a.get('baseline_ok') is True and a.get('missed_bars') == 0 and a.get('extra_rings') == 0 and a.get('misplaced_rings') == 0
    return 'right' if ok and (not with_dots or a.get('missed_zero_dots') == 0) else 'wrong'


def spent():
    return sum(json.load(io.open(os.path.join(ANS, f), encoding='utf-8')).get('usd') or 0 for f in os.listdir(ANS)) if os.path.isdir(ANS) else 0.0


def main():
    mode = sys.argv[1]; I = ids()
    if mode == 'run':
        import requests
        key = io.open(sys.argv[2], encoding='utf-8').read().strip(); cap = float(sys.argv[3]); os.makedirs(ANS, exist_ok=True)
        for i in I:
            outf = os.path.join(ANS, i + '.json')
            if os.path.exists(outf):
                continue
            if spent() + 0.1 > cap:
                sys.exit('cap: spent $%.4f, stopped before %s' % (spent(), i))
            a, b = views(i); t0 = time.time()
            r = requests.post('https://api.anthropic.com/v1/messages', timeout=600, headers={'x-api-key': key, 'anthropic-version': '2026-10-21', 'content-type': 'application/json'},
                              json={'model': MODEL, 'max_tokens': MAX_TOKENS, 'output_config': {'effort': EFFORT}, 'messages': [{'role': 'user', 'content': [
                                  {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(open(a, 'rb').read()).decode()}},
                                  {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(open(b, 'rb').read()).decode()}},
                                  {'type': 'text', 'text': PROMPT}]}]})
            if r.status_code != 200:
                sys.exit('%s: HTTP %d %s' % (i, r.status_code, r.text[:200].replace(key, '<key>')))
            j = r.json(); u = j.get('usage', {})
            text = ''.join(x.get('text', '') for x in j.get('content', []) if x.get('type') == 'text')
            rec = {'id': i, 'input_tokens': u.get('input_tokens'), 'output_tokens': u.get('output_tokens'),
                   'usd': round((u.get('input_tokens') or 0) * IU / 1e6 + (u.get('output_tokens') or 0) * OU / 1e6, 6), 'seconds': round(time.time() - t0, 1), 'raw': text}
            try:
                rec['answer'] = json.loads(text[text.find('{'):text.rfind('}') + 1])
            except Exception as e:
                rec['answer'] = None; rec['parse_error'] = str(e)[:200]
            io.open(outf, 'w', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False, indent=1))
            print('%s | $%.4f | %s' % (i, rec['usd'], 'ok' if rec['answer'] else 'NOT JSON'), flush=True)
        print('spent $%.4f' % spent())
    rows = []
    for i in I:
        f = os.path.join(ANS, i + '.json')
        if not os.path.exists(f):
            continue
        a = json.load(io.open(f, encoding='utf-8')).get('answer') or {}
        g = json.load(io.open(os.path.join(NEW, i + '.json'), encoding='utf-8'))['graphs'][0]
        rows.append({'id': i, 'scope': OUT_SCOPE.get(i, 'in'), 'samples': len(g['samples']), 'verdict': verdict(a), 'verdict_without_dots': verdict(a, False), 'kind': a.get('kind'),
                     'baseline_ok': a.get('baseline_ok'), 'missed_bars': a.get('missed_bars'), 'missed_zero_dots': a.get('missed_zero_dots'), 'extra_rings': a.get('extra_rings'),
                     'misplaced_rings': a.get('misplaced_rings'), 'note': a.get('note')})
    if not rows:
        return
    with io.open(os.path.join(HERE, 'S3_줄기심판_결과.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    o = io.open(os.path.join(HERE, 'S3_줄기심판_결과.txt'), 'w', encoding='utf-8')
    o.write('%d stem figures, spent $%.4f\n' % (len(rows), spent()))
    for name, sel in (('inside the first scope', [r for r in rows if r['scope'] == 'in']), ('outside', [r for r in rows if r['scope'] != 'in'])):
        o.write('%s (%d): judged right %d; right when zero dots are not counted %d\n' % (name, len(sel), sum(r['verdict'] == 'right' for r in sel), sum(r['verdict_without_dots'] == 'right' for r in sel)))
    for r in rows:
        o.write('  %s %-20s samples %3d %-5s kind %-12s baseline %s missed bars %s zero dots %s extra %s misplaced %s | %s\n' % (
            r['id'], r['scope'], r['samples'], r['verdict'], r['kind'], r['baseline_ok'], r['missed_bars'], r['missed_zero_dots'], r['extra_rings'], r['misplaced_rings'], r['note']))
    o.close()
    print(io.open(os.path.join(HERE, 'S3_줄기심판_결과.txt'), encoding='utf-8').read().encode('ascii', 'replace').decode())


if __name__ == '__main__':
    main()
