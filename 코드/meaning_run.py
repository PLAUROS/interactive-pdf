# Call 2 (meaning) for the pictures pipeline2.py opened, and the menus that pass their checks. Paid.
#   curves - prompt version 2 of read_figure.py (unchanged), read_figure.check, graph_spec.convert (no second tick reading here:
#            two printed numbers give "approx" as decided on 2026-11-28)
#   stems  - meaning2.STEM_PROMPT, meaning2.stem_check
# Usage: python -I meaning_run.py dry <result dir> <picture dir> <figures.json>
#        python -I meaning_run.py run <keyfile> <usd cap> <result dir> <picture dir> <figures.json>    (resumable: <result dir>/<id>_meaning.json)
import base64, io, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cvkit as K, gencv as GV, meaning2 as M2
import pipeline2 as P2


def opened(d):
    for f in sorted(os.listdir(d)):
        if f.endswith('.json') and '_' not in f and f != 'hint.json':
            r = json.load(io.open(os.path.join(d, f), encoding='utf-8'))
            if r['status'] == 'opened':
                yield r


def prepare(r, src_dir, figs, out, text=None):
    """text: the words of the page; when None they are read from the lecture PDF named in figs (the demo service gives them)"""
    i = r['id']
    if text is None:
        fi = figs[i]; text = M2.page_text(fi['pdf'], fi['page'])
    im, sc = GV.normalise(K.load(os.path.join(src_dir, i + '.png'))); pref = os.path.join(out, i + '_m')
    if r['kind'] == 'stem':
        g = r['graph']; M2.stem_tag_picture(im, g, pref + '_stemtags.png'); P2.save_png(pref + '.png', im)
        return {'kind': 'stem', 'g': g, 'text': text, 'images': [pref + '.png', pref + '_stemtags.png'], 'prompt': M2.STEM_PROMPT % text.strip()[:4000]}
    cv = M2.curve_inputs(im, r['graph'], text, pref)
    cv_, prompt = M2.RF.build_prompt2(pref, pref + '_text.txt')
    return {'kind': 'curve', 'cv': cv, 'text': text, 'images': [pref + '.png', pref + '_check.png'], 'prompt': prompt}


def do_one(key, r, src_dir, figs, d, text=None):
    """call 2 for one opened record of pipeline2.py; saves <d>/<id>_meaning.json and returns it"""
    i = r['id']; outf = os.path.join(d, i + '_meaning.json')
    if os.path.exists(outf):
        return json.load(io.open(outf, encoding='utf-8'))
    x = prepare(r, src_dir, figs, d, text)
    a = P2.call(key, x['images'], x['prompt'], 'medium', 16000 if x['kind'] == 'curve' else 3000)
    rec = {'id': i, 'kind': x['kind'], 'tracer': r.get('tracer'), 'usd': a['usd'], 'seconds': a['seconds'], 'answer': a['answer'], 'raw': a['raw'] if a['answer'] is None else '', 'menus': []}
    if x['kind'] == 'curve' and a['answer']:
        notes = M2.RF.check(a['answer'], x['cv'])
        S = M2.GS.convert(i, x['cv'], a['answer'], {'model': P2.MODEL, 'source': 'pipeline2 + meaning_run', 'second_reading': 'none'}, notes, page_text=x['text'])
        rec.update(menus=S['menus'], notes=notes)
        io.open(os.path.join(d, i + '_spec.json'), 'w', encoding='utf-8').write(json.dumps(S, ensure_ascii=False, indent=1))
    elif x['kind'] == 'stem' and a['answer']:
        menus, chk, approx = M2.stem_check(x['g'], a['answer'])
        rec.update(menus=menus, checks=chk, approx=approx, samples=[(s.get('tag'), s.get('k'), s.get('n'), s.get('value')) for s in x['g']['samples']])
    io.open(outf, 'w', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def main():
    mode = sys.argv[1]
    if mode == 'dry':
        d, src, ff = sys.argv[2:5]
    else:
        key = io.open(sys.argv[2], encoding='utf-8').read().strip(); cap = float(sys.argv[3]); d, src, ff = sys.argv[4:7]
    figs = {f['id']: f for f in json.load(io.open(ff, encoding='utf-8'))}
    spent = 0.0; rows = []
    for r in opened(d):
        i = r['id']; outf = os.path.join(d, i + '_meaning.json')
        if os.path.exists(outf):
            rec = json.load(io.open(outf, encoding='utf-8')); spent += rec.get('usd', 0); rows.append(rec); continue
        x = prepare(r, src, figs, d)
        if mode == 'dry':
            print(i, x['kind'], 'prompt chars', len(x['prompt'])); continue
        if spent + 0.12 > cap:
            sys.exit('cap: spent $%.4f, stopped before %s' % (spent, i))
        a = P2.call(key, x['images'], x['prompt'], 'medium', 16000 if x['kind'] == 'curve' else 3000); spent += a['usd']
        rec = {'id': i, 'kind': x['kind'], 'tracer': r.get('tracer'), 'usd': a['usd'], 'seconds': a['seconds'], 'answer': a['answer'], 'raw': a['raw'] if a['answer'] is None else ''}
        if x['kind'] == 'curve' and a['answer']:
            notes = M2.RF.check(a['answer'], x['cv'])
            S = M2.GS.convert(i, x['cv'], a['answer'], {'model': P2.MODEL, 'source': 'pipeline2 + meaning_run', 'second_reading': 'none'}, notes, page_text=x['text'])
            rec.update(menus=S['menus'], checks={k: list(v.values()) if isinstance(v, dict) else v for k, v in S['checks'].items()}, notes=notes,
                       ticks=[(t['id'], t['value']) for t in S['axes']['x']['ticks']], x=S['axes']['x']['symbol'], y=S['axes']['y']['symbol'],
                       curves=[(c['id'], c['name'], c['role']) for c in S['curves']])
            io.open(os.path.join(d, i + '_spec.json'), 'w', encoding='utf-8').write(json.dumps(S, ensure_ascii=False, indent=1))
        elif x['kind'] == 'stem' and a['answer']:
            menus, chk, approx = M2.stem_check(x['g'], a['answer'])
            rec.update(menus=menus, checks=chk, approx=approx, samples=[(s.get('tag'), s.get('k'), s.get('n'), s.get('value')) for s in x['g']['samples']])
        io.open(outf, 'w', encoding='utf-8').write(json.dumps(rec, ensure_ascii=False, indent=1)); rows.append(rec)
        print('%s %s | menus %s | $%.4f' % (i, x['kind'], ''.join(rec.get('menus') or []) or '-', a['usd']), flush=True)
    print('spent $%.4f' % spent)


if __name__ == '__main__':
    main()
