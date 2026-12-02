# 움직이는 PDF 시연 서비스 (2026-11-28)
# A local web page: put in a PDF, choose a picture on a page (a picture box the PDF itself names, or a region dragged by hand),
# and the picture goes through the new pipeline exactly as it was tested:
#   cut at 2.5 px per PDF point (as batch_extract.py) -> pipeline2.one (line candidates, call 1, scope gate, tracing, call 3)
#   -> meaning_run.do_one (call 2, menus) -> build_demo2.curve_fig / stem_fig -> share_template.html, one page.
# (2026-11-28) Before that, the formula routes (코드/formula_route.py): the spec call says what the figure is and writes its equations;
# a solid is drawn again over the slide (volume filling, cuts), a graph with equations is drawn again from them, checked by a fresh
# verification call and made interactive (areas, bounds, values); only a figure without equations goes on to the tracing above.
# Every step is shown with its pictures and answers. Model calls are paid: each run is started by a click, the server keeps a
# running total, and refuses a run that could pass the cap. The API key is read from a file on this computer, used only in the
# requests to the API, never sent to the page and never written anywhere.
# Usage (from 19_상호작용PDF): python -I 시연서비스/server.py [--port 8770] [--cap <dollars>] [--key <key file>] [--lock <password file>]
import argparse, base64, hashlib, io, json, os, queue, re, sys, threading, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); CODE = os.path.join(ROOT, '코드')
EXP = os.path.join(ROOT, '설계', '통합설계', '실험')
sys.path.insert(0, CODE); sys.path.insert(0, EXP)
import pymupdf
from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory, session
from PIL import Image

import pipeline2 as P2, meaning_run as MR, build_demo2 as BD, panels as PN, cvkit as K, formula_route as FR, circuit_route as CRT, circuit_spice as CSP
import explain_route as XR

DATA = os.path.join(HERE, 'data'); DOCS = os.path.join(DATA, 'docs'); JOBS = os.path.join(DATA, 'jobs')
SCALE = 2.5                                        # pixels per PDF point, as the pictures the pipeline was tested on (batch_extract.py)
MAX_RUN_USD = 0.30                                 # most one run can cost: the spec call (about $0.03), a route ($0.08 to $0.13), and the base layer when
EXPLAIN_USD = 0.12                                 # the route locks the figure (about $0.09, 2026-11-29); EXPLAIN_USD is what the run must still have left for it
MIN_W, MIN_H = 40, 30                              # smallest region, PDF points
FIG = 'fig'                                        # the picture's name inside a job folder

CLASS_KO = {'curve_graph': '곡선 그래프', 'stem_plot': '표본(줄기) 그림', 'impulse_plot': '임펄스(화살표) 그림', 'pole_zero_plot': '극·영점 그림',
            'phasor_diagram': '페이저 그림', 'constellation': '성상도', 'band_diagram': '대역 그림', 'circuit': '회로도', 'block_diagram': '블록도',
            'equation_or_text': '수식이나 글', 'photo_or_illustration': '사진이나 삽화', 'table': '표', 'other': '기타'}
TRACER_KO = {'new tracer': '새 따기', 'old tracer': '옛 따기', 'stem tracer': '줄기 따기', 'piece choice': '조각 고르기', 'piece choice again': '조각 다시 고르기'}
STEPS = [('cut', '그림 자르기', 'free'), ('spec', '식 읽기 호출: 그림 종류와 식', 'paid'), ('route', '갈 길 정하기', 'free'),
         ('solid', '입체 식 읽기 호출', 'paid'), ('fit', '식을 그림에 맞추기', 'free'), ('check', '다시 그린 그림 검증 호출', 'paid'),
         ('cread', '회로 읽기 호출: 소자·값·단자', 'paid'), ('csolve', '회로 풀기와 책의 값 대조', 'free'), ('ccheck', '다시 그린 회로 검증 호출', 'paid'),
         ('candidates', '따기: 직선 후보 찾기', 'free'), ('call1', '따기 호출 1: 그림 종류와 축', 'paid'), ('gate', '따기: 범위 확인', 'free'),
         ('trace', '따기: 곡선·표본 따기', 'free'), ('judge', '따기 호출 3: 따기 검증', 'paid'), ('meaning', '따기 호출 2: 이름·숫자·뜻 읽기', 'paid'),
         ('explain', '짚어 보기 호출: 요소·설명·본문 인용 (잠긴 그림 대신)', 'paid'), ('view', '움직이는 그림 만들기', 'free')]
FORMULA_STEPS = ('spec', 'route', 'solid', 'fit', 'check', 'cread', 'csolve', 'ccheck'); TRACE_STEPS = ('candidates', 'call1', 'gate', 'trace', 'judge', 'meaning')


def reason_ko(reason):
    """the pipeline's reason for a refusal, in Korean"""
    r = reason or ''
    m = re.match(r'not a graph \((.*)\)', r)
    if m:
        return '그래프가 아니라고 판단했습니다(%s). 지금은 곡선 그래프와 표본 그림만 움직이게 합니다.' % CLASS_KO.get(m.group(1), m.group(1))
    if r.startswith('impulse plot'):
        return '임펄스(세운 화살표) 그림은 아직 다루지 않습니다.'
    m = re.match(r'horizontal axis not among the candidates \((.*)\)', r)
    if m:
        return '가로축을 직선 후보 가운데서 찾지 못했습니다(%s). 축이 아주 가늘거나 끊겨 있으면 생깁니다.' % ('축 없음' if m.group(1) == 'none' else '후보에 없음')
    m = re.match(r'main curve drawn (\w+)', r)
    if m:
        return '주 곡선이 %s 그려져 있어 아직 다루지 않습니다.' % ('점선으로' if m.group(1) == 'dashed' else '점(표식)으로')
    if r.startswith('stem plot without filled'):
        return '막대 끝에 점이나 원이 없는 표본 그림은 아직 다루지 않습니다.'
    m = re.match(r'too many straight lines to tag \((\d+)\)', r)
    if m:
        return '직선이 너무 많습니다(%s개). 그래프 하나만 들어가게 영역을 더 작게 골라 주세요.' % m.group(1)
    if r.startswith('no trace passed'):
        return '따기 결과가 검증을 통과하지 못했습니다. 아래 겹침 그림과 검증 메모에서 어디가 틀렸는지 볼 수 있습니다.'
    return r


# ---------------------------------------------------------------- spending
LOCK = threading.Lock()


def over_cap(usd):
    """whether usd is above the spending cap; never when the server runs without one (--cap left out, 2026-12-01)"""
    return ARGS.cap is not None and usd > ARGS.cap


def spent():
    f = os.path.join(DATA, 'spent.json')
    return json.load(io.open(f, encoding='utf-8'))['usd'] if os.path.exists(f) else 0.0


def add_spent(usd, what):
    with LOCK:
        total = round(spent() + usd, 6)
        io.open(os.path.join(DATA, 'spent.json'), 'w', encoding='utf-8').write(json.dumps({'usd': total}))
        with io.open(os.path.join(DATA, 'spent_log.txt'), 'a', encoding='utf-8') as f:
            f.write('%s\t%.6f\t%.6f\t%s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), usd, total, what))
    return total


# ---------------------------------------------------------------- documents
def doc_dir(d):
    if not re.fullmatch(r'[0-9a-f]{16}', d or ''):
        abort(404)
    p = os.path.join(DOCS, d)
    if not os.path.isdir(p):
        abort(404)
    return p


def doc_meta(d):
    return json.load(io.open(os.path.join(doc_dir(d), 'meta.json'), encoding='utf-8'))


def page_boxes(page, cache=None):
    """picture regions on a page (2026-11-29): the learned layout detector (코드/layout_detect.py, PP-DocLayoutV3, chosen by the
    comparison in 분야확장시험/검출비교), kept per page in the document's folder. When the model cannot be loaded no box is
    offered (the PDF rules that stood in, 코드/figure_boxes.py, were taken out on 2026-11-30 and kept in 코드/보관/); a person can
    always drag a region of their own."""
    if cache and os.path.exists(cache):
        try:
            c = json.load(io.open(cache, encoding='utf-8'))
            if c.get('version') == BOX_VERSION:
                return c['boxes']
        except Exception:
            pass
    try:
        import layout_detect
        boxes = layout_detect.figure_boxes(page)
    except Exception as e:                                                      # no rule-made boxes in its place (2026-11-30): the PDF rules
        log_error('layout detector unavailable, no boxes shown: %s' % e)        # scored F1 0.650 against the detector's 0.849 on the locked
        return []                                                               # test (분야확장시험/검출비교); a person can still drag a region
    if cache:
        io.open(cache, 'w', encoding='utf-8').write(json.dumps({'version': BOX_VERSION, 'boxes': boxes}))
    return boxes


BOX_VERSION = 'v3-0.6-snap-2026-11-29'


def log_error(msg):
    try:
        io.open(os.path.join(DATA, 'errors.log'), 'a', encoding='utf-8').write(time.strftime('%Y-%m-%d %H:%M:%S') + ' ' + msg + '\n')
    except Exception:
        pass


def warm_detector():
    """load the detector in the background when the server starts, so the first page shown does not wait for it"""
    try:
        import layout_detect
        layout_detect.load(layout_detect.SERVICE_MODEL)
    except Exception as e:
        log_error('layout detector did not load: %s' % e)


# ---------------------------------------------------------------- jobs
Q = queue.Queue(); JOB_LOCK = threading.RLock()
LIVE = {}                                          # jobs started by this process: the page reads these from memory, not from job.json
# (2026-11-28) On Windows a file that another thread has open cannot be replaced: the page polling job.json every 1.5 s made the
# worker's save fail, and the worker thread died with the run marked "running". Reads of live jobs now come from memory, saving
# retries and never raises, and the worker cannot die.


def _read_json(f, tries=10):
    for k in range(tries):
        try:
            return json.load(io.open(f, encoding='utf-8'))
        except (OSError, ValueError):
            if k == tries - 1:
                raise
            time.sleep(0.05)


def snapshot(J):
    for _ in range(20):
        try:
            with JOB_LOCK:
                return json.loads(json.dumps(J, ensure_ascii=False))
        except RuntimeError:                                                    # changed while being copied
            time.sleep(0.01)
    return json.loads(json.dumps({k: J.get(k) for k in ('id', 'doc', 'page', 'rect', 'state', 'usd', 'created', 'meaning')}))


def job_dir(j):
    if not re.fullmatch(r'[0-9a-f]{12}', j or ''):
        abort(404)
    return os.path.join(JOBS, j)


def load_job(j):
    d = job_dir(j)
    if j in LIVE:
        return snapshot(LIVE[j])
    f = os.path.join(d, 'job.json')
    if not os.path.exists(f):
        abort(404)
    return _read_json(f)


def save_job(J):
    """keeps the job in memory and writes job.json; a file that cannot be written now is retried, and in the end skipped, never raised"""
    with JOB_LOCK:
        LIVE[J['id']] = J
        try:
            text = json.dumps(J, ensure_ascii=False, indent=1)
        except RuntimeError:
            return
    p = os.path.join(JOBS, J['id'], 'job.json'); tmp = p + '.tmp'
    for _ in range(40):
        try:
            io.open(tmp, 'w', encoding='utf-8').write(text); os.replace(tmp, p); return
        except OSError:
            time.sleep(0.05)
    try:
        io.open(p, 'w', encoding='utf-8').write(text)
    except OSError:
        pass


def set_step(J, key, state, **info):
    # (2026-11-29) each step keeps when it started and ended, so the time a run spends in each stage can be measured
    now = time.strftime('%Y-%m-%d %H:%M:%S'); t = time.time()
    with JOB_LOCK:
        for s in J['steps']:
            if s['key'] == key:
                if state == 'running' and s.get('state') != 'running':
                    s['started'] = now; s['_t0'] = t
                elif state in ('done', 'refused', 'skipped', 'error') and s.get('state') == 'running':
                    s['ended'] = now; s['wall'] = round(t - s.pop('_t0', t), 1)
                s['state'] = state; s.update(info)
    save_job(J)


def rel(J, path):
    """a file inside the job folder as the name the page asks for"""
    return os.path.basename(path) if path and os.path.dirname(os.path.abspath(path)) == os.path.abspath(os.path.join(JOBS, J['id'])) else None


def call1_ko(c1):
    if not c1:
        return ['답을 읽지 못했습니다.']
    out = ['종류: %s, 그래프 판 %s개' % (CLASS_KO.get(c1.get('class'), c1.get('class')), c1.get('graph_panels'))]
    if c1.get('kind') not in (None, 'none'):
        out.append('가로축 후보: %s, 세로축 후보: %s' % (c1.get('x_axis'), c1.get('y_axis')))
        if c1.get('kind') == 'curve':
            out.append('주 곡선 %s개, 선 모양 %s%s' % (c1.get('main_curves'), {'solid': '실선', 'dashed': '점선', 'markers': '점(표식)'}.get(c1.get('main_line_style'), c1.get('main_line_style')),
                                                 ', 곡선이 축 위를 지나는 구간 있음' if c1.get('curve_on_axis') else ''))
        elif c1.get('kind') == 'stem':
            out.append('막대 끝: %s' % {'filled': '채운 점', 'hollow': '빈 원', 'none': '표시 없음'}.get(c1.get('end_marks'), c1.get('end_marks')))
    return out


def _v(a, k, names=None):
    """one field of a model answer for display: missing or empty is '-', true/false are 예/아니오, names translate words"""
    v = a.get(k) if isinstance(a, dict) else None
    if v is None or v == '':
        return '-'
    if v is True:
        return '예'
    if v is False:
        return '아니오'
    return (names or {}).get(v, v) if isinstance(v, str) else v


def judge_ko(a, tracer):
    """the verification answer in Korean; a display problem never stops a run (the raw answer is shown instead)"""
    if not isinstance(a, dict):
        return ['답을 읽지 못했습니다.']
    try:
        out = []
        want = 'stem_plot' if tracer == 'stem tracer' else 'curve'
        if a.get('kind') != want:
            out.append('검증 호출이 본 그림 종류: %s' % _v(a, 'kind', {'curve': '곡선', 'stem_plot': '표본 그림', 'impulse_arrows': '임펄스 화살표', 'other': '기타'}))
        if tracer == 'stem tracer':
            out.append('기준선 맞음 %s, 놓친 막대 %s, 놓친 0 점 %s, 남는 고리 %s, 어긋난 고리 %s, 확실하지 않은 고리 %s, 모든 고리 정확 %s' % tuple(
                _v(a, k) for k in ('baseline_ok', 'missed_bars', 'missed_zero_dots', 'extra_rings', 'misplaced_rings', 'unsure_rings', 'every_ring_exact')))
        else:
            cov = {'whole': '전체', 'most': '대부분', 'part': '일부'}; cs = [c for c in (a.get('curves') or []) if isinstance(c, dict)] if isinstance(a.get('curves'), list) else []
            out.append('따진 선 %d개%s' % (len(cs), ': ' + '; '.join('%s%s%s' % (_v(c, 'covers', cov), ', 엉뚱한 것을 따라감' if c.get('strays') is True else '',
                                                                          ' (' + str(c['note']) + ')' if c.get('note') else '') for c in cs) if cs else ''))
            out.append('따지 못한 곡선 %s개, 가로축 맞음 %s, 세로축 맞음 %s' % (_v(a, 'untraced_curves'), _v(a, 'x_axis_ok'), _v(a, 'y_axis_ok', {'none': '세로축 없음'})))
        if a.get('note'):
            out.append('검증 메모(모델이 쓴 원문): %s' % a['note'])
        return out
    except Exception:
        return ['답 원문: ' + json.dumps(a, ensure_ascii=False)[:600]]


def run_job(J, key):
    d = os.path.join(JOBS, J['id']); src = os.path.join(d, FIG + '.png'); meta = doc_meta(J['doc'])
    usd = [float(J.get('usd') or 0.0) if J.get('explain_only') else 0.0]       # the explain-only run adds to what the job already spent

    def charge(x, what):
        usd[0] += x; J['usd'] = round(usd[0], 6); add_spent(x, '%s %s' % (J['id'], what))

    def tell(step, **info):
        try:                                                                    # showing a step must never stop a paid run
            _tell(step, **info)
        except Exception as e:
            J.setdefault('display_errors', []).append('%s: %s' % (step, e)); save_job(J)

    def _tell(step, **info):
        if step == 'candidates':
            set_step(J, 'candidates', 'done', lines=['직선 후보 %d개%s' % (info['tagged'], ' (너무 많아 멈춤)' if info['too_many'] else '')])
            if not info['too_many']:
                set_step(J, 'call1', 'running')
        elif step == 'call1':
            charge(info['usd'], 'call1')
            try:
                lines = call1_ko(info['answer'])
            except Exception:
                lines = ['답 원문: ' + json.dumps(info['answer'], ensure_ascii=False)[:600]]
            set_step(J, 'call1', 'done', usd=info['usd'], seconds=info['seconds'], lines=lines, images=[rel(J, p) for p in info['images'][1:]])
            gp = (info['answer'] or {}).get('graph_panels')
            if isinstance(gp, int) and gp >= 2 and not J.get('parent'):
                ps, _ = PN.split(K.load(src), gp)
                if len(ps) != gp:
                    J['panel_note'] = ('이 영역에 그래프 판이 %d개 있다고 보았지만 판을 %d개로만 나눌 수 있어, 가장 큰 판 하나만 열었습니다. '
                                       '다른 판은 판마다 따로 고르면 각각 열립니다.' % (gp, len(ps)))
                elif over_cap(spent() + MAX_RUN_USD * (gp + max(Q.unfinished_tasks - 1, 0))):
                    J['panel_note'] = '판 %d개를 따로 실행하면 지출 상한을 넘을 수 있어, 가장 큰 판 하나만 열었습니다.' % gp
                else:
                    raise SplitPanels(ps)
            set_step(J, 'trace', 'running')                                     # the tracing itself takes the time that follows (2026-11-29)
        elif step == 'trace':
            set_step(J, 'gate', 'done', lines=['범위 안: 따기로 넘어갑니다.'])
            set_step(J, 'trace', 'done', lines=['%s: %s' % (TRACER_KO.get(t['tracer'], t['tracer']), '따진 것 있음' if t['has'] else '따진 것 없음') for t in info['tries']],
                     images=[rel(J, t['overlay']) for t in info['tries'] if t['has']])
            set_step(J, 'judge', 'running')
        elif step == 'trace_more':                                              # piece choice and the second choice, only when the new tracer's drawing failed
            st = next(s for s in J['steps'] if s['key'] == 'trace')
            if info.get('usd'):                                                 # (2026-11-29) piece choice made a model call of its own
                charge(info['usd'], 'pieces'); st['usd'] = round(st.get('usd', 0) + info['usd'], 6)
                if info.get('what') == 'piece choice again':
                    st.setdefault('lines', []).append('조각 다시 고르기 호출 (%.4f달러, %.0f초): 검증 메모를 모델에 돌려주고 같은 번호로 다시 고름' % (info['usd'], info.get('seconds') or 0))
                else:
                    st.setdefault('lines', []).append('조각 고르기 호출 (%.4f달러, %.0f초): 잉크를 갈림점마다 잘라 번호를 붙이고 모델이 곡선별 조각을 고름' % (info['usd'], info.get('seconds') or 0))
                if info.get('marks'):
                    st.setdefault('images', []).append(rel(J, info['marks']))
            st.setdefault('lines', []).extend('%s: %s' % (TRACER_KO.get(t['tracer'], t['tracer']), '따진 것 있음' if t['has'] else '따진 것 없음') for t in info['tries'])
            st.setdefault('images', []).extend(rel(J, t['overlay']) for t in info['tries'] if t['has']); save_job(J)
        elif step == 'judge':
            charge(info['usd'], 'judge')
            st = next(s for s in J['steps'] if s['key'] == 'judge')
            st.setdefault('lines', []).append('%s: %s (%.4f달러, %.0f초)' % (TRACER_KO.get(info['tracer'], info['tracer']), '통과' if info['verdict'] == 'right' else '통과 못 함', info['usd'], info['seconds']))
            st['lines'] += ['  ' + x for x in judge_ko(info['answer'], info['tracer'])]
            st['usd'] = round(st.get('usd', 0) + info['usd'], 6)
            save_job(J)

    def formula(text):
        """the formula routes; True when they decided the outcome (opened or refused), False to go on with tracing"""
        set_step(J, 'spec', 'running')
        im, cand = FR.prepare(src)
        # (2026-11-28) a circuit has many straight lines: the limit on tagged lines is for graphs, so the kind is still asked
        page = pymupdf.open(os.path.join(doc_dir(J['doc']), 'doc.pdf'))[J['page'] - 1]
        page_png = FR.page_image(page, d, FIG)                                  # the page goes along: a scanned book's text layer can be garbled
        a = FR.spec_call(key, im, cand, text, d, FIG, page_png); charge(a['usd'], 'spec'); A = a['answer']
        # (2026-12-01) call 1 is asked on its own again: asked inside the spec call (2026-11-30, "trace"), its answers agreed with the
        # recorded ones on 47 % of 17 figures against 76 % when asked apart again, and two would have refused figures that opened
        # (분야확장시험/비용절감/기록.md 3절)
        io.open(os.path.join(d, FIG + '_spec.json'), 'w', encoding='utf-8').write(json.dumps({'answer': A, 'usd': a['usd'], 'raw': a['raw'] if A is None else ''}, ensure_ascii=False, indent=1))
        try:
            lines = FR.spec_ko(A)
        except Exception:
            lines = ['답 원문: ' + json.dumps(A, ensure_ascii=False)[:600]]
        set_step(J, 'spec', 'done', usd=a['usd'], seconds=a['seconds'], lines=lines, images=[rel(J, a['images'][1])])
        route, why = FR.route_of(A, cand)
        set_step(J, 'route', 'done', lines=[why])
        if route == 'trace':
            for k in ('solid', 'fit', 'check', 'cread', 'csolve', 'ccheck'):
                set_step(J, k, 'skipped', lines=['곡선 따기로 갑니다.'])
            return False
        if route != 'circuit':
            for k in ('cread', 'csolve', 'ccheck'):
                set_step(J, k, 'skipped', lines=['회로도가 아닙니다.'])
        for k in TRACE_STEPS:
            set_step(J, k, 'skipped', lines=['식으로 다시 그리는 길로 갔으므로 하지 않습니다.'])
        if route == 'circuit':
            for k in ('solid', 'fit', 'check'):
                set_step(J, k, 'skipped', lines=['회로 경로로 갔습니다.'])
            set_step(J, 'cread', 'running')

            sk = {}                                                              # the stroke-choice call, when it is on (CIRCUIT_STROKES=choose)
            pk = {}                                                              # the plan call, when it is on (CIRCUIT_PLAN, 2026-12-01)

            def ctell(step, **info):
                try:
                    if step == 'strokes':                                        # (2026-12-01) shown with the reading step, charged apart
                        charge(info['usd'], 'cstrokes'); n_ = len(((info.get('answer') or {}).get('not_wire')) or [])
                        sk.update(usd=info['usd'], seconds=info['seconds'], image=info.get('image'),
                                  line='먼저 전선이 아닌 선분 %d개(소자 몸체, 화살표 등)를 골라 뺐습니다.' % n_)
                    elif step == 'plan':                                         # (2026-12-01) shown with the view step, charged apart
                        charge(info['usd'], 'cplan'); kept = info.get('kept') or []; ls = []
                        for c in kept:
                            if c['controls']:
                                ls.append('%s: 움직일 것 %s, 곡선 %d개%s' % (c['title'], ', '.join(c['controls']), c['curves'], ', 구간 ' + ' · '.join(c['regions']) if c['regions'] else ''))
                            ls += ['  뺀 것: %s' % r for r in c['left_out'][:6]]
                        pk.update(usd=info['usd'], seconds=info['seconds'], any=any(c['controls'] for c in kept),
                                  lines=['움직여 볼 것을 모델에게 물었습니다(계획 호출 %.4f달러, %.0f초).' % (info['usd'], info['seconds'])] + (ls or ['쓸 수 있는 계획이 없어 소자마다 슬라이더를 둡니다.']))
                    elif step == 'read':
                        charge(info['usd'], 'cread'); A_ = info['answer'] or {}
                        kind_ko = {'analog': '아날로그 회로', 'logic': '논리회로', 'block_diagram': '블록도', 'not_a_circuit': '회로 아님'}.get(A_.get('kind'), A_.get('kind'))
                        if 'verilog' in A_:                                                  # the Verilog reading (logic)
                            ls = ['논리회로를 Verilog로 읽었습니다%s' % ('' if A_.get('verilog') else ': 계산할 것 없음 (%s)' % A_.get('not_computed'))]
                            ls += ['  ' + l.strip() for l in str(A_.get('verilog') or '').splitlines() if l.strip()][:16]
                        elif 'circuits' in A_:                                               # the SPICE reading
                            cs_ = [c for c in A_.get('circuits') or [] if isinstance(c, dict)]
                            ls = ['종류: %s, 계산할 회로 %d개 (SPICE로 읽음)' % (kind_ko, len(cs_))]
                            for c in cs_:
                                ls.append('%s%s' % (c.get('title_ko') or '회로', ' ' + c['panel'] if c.get('panel') else ''))
                                ls += ['  ' + e['line'] for e in CSP.parse(c.get('netlist'))][:12]
                                ls += ['  값이 책에 없어 임의로 둔 소자: %s (%s)' % (x.get('element'), x.get('why')) for x in c.get('assumed') or [] if isinstance(x, dict)][:4]
                            if A_.get('not_computed'):
                                ls.append('계산하지 않은 부분(모델이 쓴 원문): %s' % A_['not_computed'])
                        else:
                            parts = [p for p in A_.get('parts') or [] if isinstance(p, dict) and p.get('type') not in ('label', 'annotation', 'not_a_part', 'node_marker')]
                            ls = ['종류: %s, 소자 %d개' % (kind_ko, len(parts))]
                            ls += ['%s: %s %s' % (p.get('tag'), p.get('type'), p.get('value') or '') for p in parts[:14]]
                        if info.get('repaired'):                                 # (2026-12-01) the second reading of the repair loop
                            ls = ['처음 읽은 답으로는 그림이 열리지 않아, 측정 결과를 보여 주고 한 번 고쳐 쓰게 했습니다: %s' % ' / '.join(str(x).split('\n')[0][:160] for x in info['repaired'][:3])] + ls
                        if sk:
                            ls = [sk['line']] + ls
                        set_step(J, 'cread', 'done', usd=info['usd'] + info.get('before_usd', 0.0) + sk.get('usd', 0.0), seconds=info['seconds'] + sk.get('seconds', 0.0), lines=ls,
                                 images=([rel(J, sk['image'])] if sk.get('image') else []) + [rel(J, info['tagged'])])
                        set_step(J, 'csolve', 'running')
                    elif step == 'solve':
                        if info.get('netlist') is not None:
                            ls = ['넷리스트 %d줄, 기준 노드 %s%s' % (len(info['netlist']), info.get('ground'), ', 교류 ω = %.4g rad/s' % info['omega'] if info.get('omega') else '') + (', ngspice로 풀었습니다' if info.get('ground') == '0' else '')]                                 if info.get('ground') is not None else ['Verilog %d줄, Yosys로 읽어 계산했습니다' % len(info['netlist'])]
                            ls += ['책의 값 %s%s: 책 %s, 계산 %s -> %s%s' % (c['symbol'], ' (%s)' % c['panel'] if c.get('panel') else '', c['printed'], c['solved'] if not isinstance(c['solved'], float) else '%.4g' % c['solved'], {True: '일치', False: '다름', None: '대조 안 함'}[c['match']],
                                                                     ' (%s)' % c['why'] if c.get('why') else '') for c in info.get('compare') or []]
                        else:
                            ls = ['게이트 %d개' % len(info.get('gates') or [])] if 'gates' in info else []
                        ls += ['메모: %s' % n for n in (info.get('notes') or [])[:5]]
                        set_step(J, 'csolve', 'done' if info.get('ok') else 'refused', lines=ls)
                        if info.get('ok'):
                            set_step(J, 'ccheck', 'running')
                    elif step == 'check':
                        charge(info['usd'], 'ccheck'); C_ = info['answer'] or {}
                        ls = ['판정: %s' % {'right': '맞음', 'wrong': '틀림'}.get(C_.get('verdict'), C_.get('verdict'))]
                        if C_.get('note'):
                            ls.append('검증 메모(모델이 쓴 원문): %s' % C_['note'])
                        for x in (C_.get('wrong_parts') or [])[:4] + (C_.get('wrong_nodes') or [])[:4]:
                            ls.append('  %s' % json.dumps(x, ensure_ascii=False)[:200])
                        set_step(J, 'ccheck', 'done' if C_.get('verdict') == 'right' else 'refused', usd=info['usd'], seconds=info['seconds'], lines=ls, images=[rel(J, info['drawn'])])
                except Exception as e:
                    J.setdefault('display_errors', []).append('circuit %s: %s' % (step, e)); save_job(J)
            # (2026-12-01) the stroke-choice call is on: the model first says which traced strokes are not wire (part bodies, arrows),
            # they are taken out, then the circuit is read (14 test figures: 13 open; 분야확장시험/회로점검/3단계_계획.md).
            # CIRCUIT_STROKES=off in the environment turns it off.
            out = CSP.run_figure(key, os.path.join(doc_dir(J['doc']), 'doc.pdf'), J['page'], J['rect'], d, 'circ', ctell,
                                 strokes=None if os.environ.get('CIRCUIT_STROKES', 'choose') == 'off' else 'choose',   # SPICE route (2026-11-28)
                                 plan=None if os.environ.get('CIRCUIT_PLAN', 'ask') == 'off' else 'ask',
                                 repair=os.environ.get('CIRCUIT_REPAIR', 'off') == 'on')        # (2026-12-01) a failed reading is written once more with what was measured. (2026-12-02) Off unless CIRCUIT_REPAIR=on: it has not had its paid test yet   # (2026-12-01) the interaction plan; CIRCUIT_PLAN=off turns it off
            io.open(os.path.join(d, 'circ_record.json'), 'w', encoding='utf-8').write(json.dumps(out['record'], ensure_ascii=False, indent=1, default=str))
            for k in ('csolve', 'ccheck'):
                st = next(s for s in J['steps'] if s['key'] == k)
                if st['state'] in ('waiting', 'running'):
                    st['state'] = 'skipped'
            if out['opened'] and out.get('logic'):
                io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(out['html'])
                J['outcome'] = {'opened': True, 'kind': 'circuit', 'tracer': '논리회로 읽기(Verilog)', 'menus': ['입력 바꾸기', '진리표·클록', '책의 표·식 대조'], 'route': 'circuit'}
                set_step(J, 'view', 'done', lines=['결과 화면을 만들었습니다: 입력을 누르면 원래 그림의 선이 1(빨강)과 0(파랑)으로 칠해지고, 순차회로는 클록을 한 번씩 넣어 볼 수 있습니다. ' + out['reason']])
            elif out['opened']:
                io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(out['html'])
                J['outcome'] = {'opened': True, 'kind': 'circuit', 'tracer': '회로 읽기(SPICE)', 'menus': ['전류 흐름', '그림 위 전압·전류', '책의 답 따라가기'] + (['값 움직여 보기'] if pk.get('any') else []) + (['스위치 여닫기'] if any(x.get('kept') for x in (out['record'].get('choices') or [])) else []), 'route': 'circuit'}
                set_step(J, 'view', 'done', lines=['결과 화면을 만들었습니다: 원래 그림 위에서 전류가 선을 따라 흐르고, 노드 전압과 소자 전류가 그림 위에 붙으며, 책의 답을 순서대로 짚어 볼 수 있습니다. ' + out['reason']] + (pk.get('lines') or []),
                         **({'usd': pk['usd'], 'seconds': pk['seconds']} if pk else {}))
            else:
                J['outcome'] = {'opened': False, 'reason': out['reason'], 'route': 'circuit'}
                build_view(J, meta); set_step(J, 'view', 'done', lines=['그림을 잠근 채로 쪽을 보여 줍니다.'])
            return True
        if route == 'solid':
            set_step(J, 'check', 'skipped', lines=['입체는 검증 호출 대신, 다시 만든 입체의 모서리가 원본 윤곽선 위에 놓인 비율로 확인합니다.'])
            set_step(J, 'solid', 'running')
            b = FR.solid_call(key, src, text, page_png); charge(b['usd'], 'solid'); B = b['answer'] or {}
            io.open(os.path.join(d, FIG + '_solid.json'), 'w', encoding='utf-8').write(json.dumps({'answer': b['answer'], 'usd': b['usd']}, ensure_ascii=False, indent=1))
            S = B.get('solid') if isinstance(B, dict) else None
            sl = ['제목: %s' % FR.SO.show_title(B.get('title_ko') or '-')]
            try:
                sl.append('입체: ' + FR.solid_ko(S))
            except Exception:
                sl.append('입체: ' + json.dumps(S, ensure_ascii=False)[:400])
            set_step(J, 'solid', 'done', usd=b['usd'], seconds=b['seconds'], lines=sl)
            set_step(J, 'fit', 'running')
            html, it, why = FR.solid_page(src, B, J['rect'], page, meta['name'], J['id'])
            if html is None:
                set_step(J, 'fit', 'refused', lines=[why]); J['outcome'] = {'opened': False, 'reason': why, 'route': 'solid'}
                build_view(J, meta); set_step(J, 'view', 'done', lines=['그림을 잠근 채로 쪽을 보여 줍니다.']); return True
            ex = it['integ'].get('exact')
            set_step(J, 'fit', 'done', lines=['원래 그림의 축을 찾아 같은 시점으로 맞췄습니다. 원본 윤곽과 겹침 %d%%' % round(100 * it['on']),
                                              '그림 비율 보정: ' + ('있음 (그림이 정확한 비율로 그려지지 않아 보이는 위치만 맞춤, 식과 부피는 그대로)' if it['bend'] else '없음'),
                                              '부피: ' + (ex or '정확한 값을 기호로 구하지 못함 (화면에서는 수치로 계산)')])
            io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(html)
            menus = ['부피 채우기'] + (['단면 x = c, y = c'] if S.get('type') == 'z_between' else []) + ['움직이는 적분식']
            J['outcome'] = {'opened': True, 'kind': 'solid', 'tracer': '입체 겹치기', 'menus': menus, 'route': 'solid'}
            set_step(J, 'view', 'done', lines=['결과 화면을 만들었습니다: 원래 쪽 위에 입체가 겹쳐 있고, 오른쪽에서 부피를 채우거나 잘라 볼 수 있습니다.'])
            return True
        set_step(J, 'solid', 'skipped', lines=['입체 그림이 아닙니다.']); set_step(J, 'fit', 'running')
        R = FR.fit_and_check(key, im, cand, A, d, FIG); charge(R['usd'], 'check')
        io.open(os.path.join(d, FIG + '_check.json'), 'w', encoding='utf-8').write(json.dumps({k: R.get(k) for k in ('ok', 'usd', 'answer', 'sx', 'sy', 'params', 'pinned', 'pieces_try')}, ensure_ascii=False, indent=1))
        fl = ['가로 1단위 = %.1f픽셀, 세로 1단위 = %.1f픽셀%s' % (R['sx'], R['sy'], '' if R['pinned'] else ' (그림만으로는 눈금이 하나로 정해지지 않음)')]
        if R['params']:
            fl.append('맞춘 상수: ' + ', '.join('%s = %s' % kv for kv in R['params'].items()))
        set_step(J, 'fit', 'done', lines=fl, images=[rel(J, R['overlay'])])
        cl = ['통과' if R['ok'] else '통과 못 함'] + (['  ' + x for x in judge_ko(R['answer'], 'new tracer')] if R.get('answer') is not None else [R.get('why') or ''])
        if R.get('dropped'):                                                    # only extra lines were wrong: they are left out (2026-11-29)
            cl.append('주 곡선은 맞고 덧붙인 선 %s만 맞지 않아, 그 선을 빼고 엽니다.' % ', '.join(R['dropped']))
            A = dict(A, curves=[c for c in A.get('curves') or [] if not (isinstance(c, dict) and c.get('id') in R['dropped'])])
        T = R.get('pieces_try')
        if T and not T.get('error'):                                            # (2026-11-29) the second fit on the chosen pieces
            cl.append('조각 고르기로 곡선마다 잉크를 나눠 다시 맞춤 (조각 %d개, 잉크를 받은 곡선 %s): %s' % (
                T.get('pieces', 0), ', '.join(T.get('curves_with_ink') or []) or '없음', '통과' if T.get('ok') else '통과 못 함'))
            if T.get('answer_check') is not None:
                cl += ['  ' + x for x in judge_ko(T['answer_check'], 'new tracer')]
        set_step(J, 'check', 'done' if R['ok'] else 'refused', usd=R['usd'], seconds=R['seconds'], lines=cl)
        if not R['ok']:
            # (2026-11-29) not locked here: a figure drawn by hand or in pieces is not its equation exactly, and the tracing route
            # follows the ink instead (분야확장시험/식검증분석: 4 or 5 of the 8 failed figures traced whole)
            J['formula_tried'] = '식으로 다시 그린 곡선이 검증을 통과하지 못해 곡선 따기로 넘어갔습니다.'
            for k in ('cread', 'csolve', 'ccheck'):
                st = next((x for x in J['steps'] if x['key'] == k), None)
                if st and st.get('state') in (None, 'waiting', 'pending'):
                    set_step(J, k, 'skipped', lines=['회로가 아닙니다.'])
            return False
        html, fig = FR.region_page(A, im, cand, J['rect'], page, meta['name'], J['page'], J['id'], fitted=R.get('fitted'))
        io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(html)
        menus = (['넓이: 경계 끌기, 띠, 쓸기'] if fig['regions'] else []) + ['곡선 위 값 읽기']
        J['outcome'] = {'opened': True, 'kind': 'formula', 'tracer': '식으로 다시 그리기', 'menus': menus, 'route': 'formula'}
        set_step(J, 'view', 'done', lines=['결과 화면을 만들었습니다: 원래 쪽 위에서 곡선을 식으로 다시 그렸고, %s' % ('영역 %d개의 넓이를 움직여 볼 수 있습니다.' % len(fig['regions']) if fig['regions'] else '곡선 위 값을 읽을 수 있습니다.')])
        return True

    def explain(asked=False):
        """the base layer (explain_route) for a figure no computing route opened: its elements, explained from the page, to point at
        and to step through. It replaces the locked page; the reason the routes gave stays in the outcome.
        (2026-11-30) Made only when the person asks for it (asked: the button on the result, /api/job/<id>/explain): run by itself
        after every refused figure it was a fifth of all spending (about 0.09 dollars a figure), most of it for figures nobody looked
        at again. A run that ends refused only marks the figure as one that can have it (outcome 'explain_offer')."""
        o = J.get('outcome') or {}
        if o.get('opened') or J.get('parent') or o.get('split') or not J['meaning']:
            set_step(J, 'explain', 'skipped', lines=['계산하는 길이 그림을 열었거나, 뜻 읽기를 끄고 실행해 짚어 보기를 하지 않습니다.' if not o.get('split') else '판마다 따로 실행했습니다.'])
            return
        if not asked:
            J.setdefault('outcome', {})['explain_offer'] = True
            set_step(J, 'explain', 'skipped', lines=['짚어 보기는 화면의 "짚어 보기 만들기"를 누를 때 만듭니다(약 0.09달러).'])
            return
        if not asked and usd[0] + EXPLAIN_USD > MAX_RUN_USD:
            set_step(J, 'explain', 'skipped', lines=['한 번 실행의 지출 상한(%.2f달러)을 넘을 수 있어 짚어 보기를 하지 않습니다.' % MAX_RUN_USD]); return
        set_step(J, 'explain', 'running')

        def etell(step, **info):
            try:
                st = next(s for s in J['steps'] if s['key'] == 'explain')
                if step == 'read':
                    charge(info['usd'], 'explain read'); A_ = info['answer'] or {}
                    st.setdefault('lines', []).append('요소 읽기: %s' % (A_.get('summary') or '답을 읽지 못함'))
                    st['lines'] += ['  %s %s' % (e.get('id'), e.get('name')) for e in (A_.get('elements') or [])[:10] if isinstance(e, dict)]
                elif step == 'check':
                    charge(info['usd'], 'explain check'); C_ = info['answer'] or {}
                    st.setdefault('lines', []).append('검증: %s' % ('모두 맞음' if not info.get('dropped') else '틀린 요소 %s는 뺌' % ', '.join(info['dropped'])))
                    for w in (C_.get('wrong') or [])[:4]:
                        st['lines'].append('  %s: %s (검증 메모 원문)' % (w.get('id'), w.get('problem')))
                    st['images'] = [rel(J, info['numbered'])]
                st['usd'] = round(st.get('usd', 0) + info.get('usd', 0), 6); save_job(J)
            except Exception as e:
                J.setdefault('display_errors', []).append('explain %s: %s' % (step, e)); save_job(J)
        out = XR.build(key, os.path.join(doc_dir(J['doc']), 'doc.pdf'), J['page'], J['rect'], d, 'explain', tell=etell, src_name=meta['name'])   # the document's own name, not doc.pdf
        io.open(os.path.join(d, 'explain_record.json'), 'w', encoding='utf-8').write(json.dumps(out['record'], ensure_ascii=False, indent=1, default=str))
        if not out['html']:
            J['outcome'] = dict(o, explain_offer=False, explain_tried=True)
            set_step(J, 'explain', 'refused', lines=['검증을 통과한 요소가 없어 짚어 보기 화면도 만들지 않았습니다.']); return
        els = out['elements']
        io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(out['html'])
        J['outcome'] = {'opened': True, 'kind': 'explain', 'tracer': '짚어 보기', 'menus': ['짚어 보기', '단계 따라가기'] + (['본문 인용 표시'] if any(e.get('quote_checked') for e in els) else []),
                        'route': o.get('route'), 'locked_reason': o.get('reason')}
        set_step(J, 'explain', 'done'); st = next(s for s in J['steps'] if s['key'] == 'explain')
        st.setdefault('lines', []).append('요소 %d개, 그중 본문에서 인용을 찾은 것 %d개' % (len(els), sum(1 for e in els if e.get('quote_checked'))))
        set_step(J, 'view', 'done', lines=['계산해서 움직이게 하는 길은 그림을 열지 못했습니다(%s). 대신 요소를 짚어 보고 본문 순서대로 따라가는 화면을 만들었습니다.' % (o.get('reason') or '이유 없음')])

    if J.pop('explain_only', False):                                           # (2026-11-30) the person asked for the explain view of a refused figure
        try:
            explain(asked=True); J['state'] = 'done'
        except SystemExit as e:
            J['state'] = 'error'; J['error'] = 'API 호출 실패: %s' % str(e)[:300]
        except Exception as e:
            J['state'] = 'error'; J['error'] = '%s: %s' % (type(e).__name__, str(e)[:300])
            log_error('%s explain on request: %s' % (J['id'], traceback.format_exc()))
        J['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(J); return
    try:
        text = pymupdf.open(os.path.join(doc_dir(J['doc']), 'doc.pdf'))[J['page'] - 1].get_text()
        if J.get('parent'):                                                     # a panel of a split region: its parent already read the figure
            for k in FORMULA_STEPS:
                set_step(J, k, 'skipped', lines=['나눈 판은 곧바로 곡선 따기로 갑니다.'])
        done_f = False
        if not J.get('parent'):
            try:
                done_f = formula(text)
            except Exception as e:                                              # a fault in the formula route (2026-11-29: a name V_0 the
                log_error('%s formula route: %s' % (J['id'], e))               # expression reader did not know) hands the figure on to
                for k in FORMULA_STEPS:                                         # the tracing route instead of failing the whole job
                    st = next((x for x in J['steps'] if x['key'] == k), None)
                    if st and st.get('state') == 'running':
                        set_step(J, k, 'error', lines=['식으로 그리는 길에서 오류가 나 곡선 따기로 넘어갑니다: %s' % str(e)[:120]])
        if done_f:
            explain()
            J['state'] = 'done'; J['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(J); return
        set_step(J, 'candidates', 'running')
        try:
            R = P2.one(key, src, d, FIG, progress=tell)
        except SplitPanels as sp:
            run_panels(J, key, meta, sp.panels); return
        J['status_pipeline'] = R['status']
        if R['status'] != 'opened':
            reason = R.get('reason') or ''
            stop = 'candidates' if reason.startswith('too many') else ('judge' if reason.startswith('no trace') else 'gate')
            st = next(s for s in J['steps'] if s['key'] == stop); set_step(J, stop, 'refused', lines=(st.get('lines') or []) + [reason_ko(reason)])
            for s in J['steps']:
                if s['state'] in ('running', 'waiting') and s['key'] != 'view':
                    s['state'] = 'skipped'
            J['outcome'] = {'opened': False, 'reason': reason_ko(reason), 'reason_raw': reason}
        else:
            set_step(J, 'judge', 'done')
            J['outcome'] = {'opened': True, 'kind': R['kind'], 'tracer': TRACER_KO.get(R['tracer'], R['tracer'])}
            if J['meaning']:
                set_step(J, 'meaning', 'running')
                m = MR.do_one(key, R, d, None, d, text=text); charge(m.get('usd', 0), 'call2')
                menus = [BD.MENU_KO[k] for k in m.get('menus') or []]
                lines = ['열린 상호작용: %s' % (', '.join(menus) if menus else '없음')]
                A = m.get('answer') or {}
                if R['kind'] == 'stem':
                    lines.append('신호: %s' % ((A.get('signal') or {}).get('symbol') or '읽지 못함'))
                    if m.get('approx'):
                        lines.append('대략으로 연 것: %s' % ', '.join({'index': '번호', 'height': '값'}.get(a, a) for a in m['approx']))
                else:
                    gm = A.get('graph') or {}
                    lines.append('제목: %s' % (A.get('title_ko') or ''))
                    lines.append('가로축: %s, 세로축: %s' % ((gm.get('x') or {}).get('symbol') or '-', (gm.get('y') or {}).get('symbol') or '-'))
                    for n in (m.get('notes') or [])[:6]:
                        lines.append('검사 메모: %s' % n)
                set_step(J, 'meaning', 'done', usd=m.get('usd'), seconds=m.get('seconds'), lines=lines)
                J['outcome']['menus'] = menus
            else:
                set_step(J, 'meaning', 'skipped', lines=['뜻 읽기를 끄고 실행했습니다. 움직이는 그림은 만들지 않습니다.'])
        if J.get('panel_note'):
            J['outcome']['panel_note'] = J['panel_note']
        if J['outcome']['opened'] and J['meaning']:
            set_step(J, 'view', 'running')
            build_view(J, meta)
            set_step(J, 'view', 'done', lines=['결과 화면을 만들었습니다.' if J['outcome'].get('menus') else '검사를 통과한 상호작용이 없어 그림을 잠근 채로 보여 줍니다.'])
        else:
            build_view(J, meta); set_step(J, 'view', 'done', lines=['그림을 잠근 채로 쪽을 보여 줍니다.'])
        explain()
        J['state'] = 'done'
    except SystemExit as e:                                                     # pipeline2.call stops on an HTTP error (the key is already masked)
        J['state'] = 'error'; J['error'] = 'API 호출 실패: %s' % str(e)[:300]
    except Exception as e:
        J['state'] = 'error'; J['error'] = '%s: %s' % (type(e).__name__, str(e)[:300])
        io.open(os.path.join(d, 'error.txt'), 'w', encoding='utf-8').write(traceback.format_exc())
        with io.open(os.path.join(DATA, 'errors.log'), 'a', encoding='utf-8') as f_:     # kept when a rerun replaces the job folder (2026-11-29)
            f_.write('%s %s page %s\n%s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), J['id'], J.get('page'), traceback.format_exc()))
    for s in J['steps']:
        if s['state'] in ('running', 'waiting') and J['state'] == 'error':
            s['state'] = 'error'
    J['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(J)


class SplitPanels(BaseException):
    """raised from the call-1 report to stop the whole-region run when its panels are run one by one (BaseException: the
    display guard and pipeline2 let it through)"""
    def __init__(self, panels):
        super().__init__('split'); self.panels = panels


def job_id(d, n, rect, meaning):
    return hashlib.sha1(('%s|%d|%s|%d' % (d, n, rect, meaning)).encode()).hexdigest()[:12]


def new_job(d, n, rect, meaning, parent=None):
    """cuts the region and makes its job record (not queued)"""
    j = job_id(d, n, rect, meaning); p = os.path.join(JOBS, j); os.makedirs(p, exist_ok=True)
    pm = pymupdf.open(os.path.join(doc_dir(d), 'doc.pdf'))[n - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), clip=pymupdf.Rect(*rect))
    pm.save(os.path.join(p, FIG + '.png'))
    J = {'id': j, 'doc': d, 'page': n, 'rect': rect, 'meaning': meaning, 'state': 'queued', 'usd': 0.0, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
         'steps': [{'key': k, 'label': l, 'paid': c == 'paid', 'state': 'waiting'} for k, l, c in STEPS], 'size': [pm.width, pm.height]}
    if parent:
        J['parent'] = parent
    J['steps'][0].update(state='done', lines=['%d x %d 픽셀 (PDF 1포인트당 %.1f픽셀)' % (pm.width, pm.height, SCALE)], images=[FIG + '.png'])
    save_job(J)
    return J


def run_panels(J, key, meta, ps):
    """the region holds several graph panels and the cut agrees with call 1: each panel runs as a job of its own, one after another"""
    from PIL import ImageDraw
    d = os.path.join(JOBS, J['id']); x0, y0 = J['rect'][0], J['rect'][1]
    with Image.open(os.path.join(d, FIG + '.png')) as im:
        pic = im.convert('RGB')
    draw = ImageDraw.Draw(pic)
    for k, r in enumerate(ps):
        draw.rectangle([int(v) for v in r], outline=(232, 89, 12), width=4); draw.text((int(r[0]) + 8, int(r[1]) + 6), str(k + 1), fill=(232, 89, 12))
    pic.save(os.path.join(d, 'panels.png'))
    set_step(J, 'gate', 'done', lines=['그래프 판 %d개로 나누었습니다(호출 1의 판 수와 나누기 결과가 같음). 판마다 따로 실행합니다.' % len(ps)], images=['panels.png'])
    for k in ('trace', 'judge', 'meaning', 'explain'):
        set_step(J, k, 'skipped', lines=['판마다 따로 합니다. 아래 판 목록을 보세요.'])
    rects = [[round(x0 + float(r[0]) / SCALE, 1), round(y0 + float(r[1]) / SCALE, 1), round(x0 + float(r[2]) / SCALE, 1), round(y0 + float(r[3]) / SCALE, 1)] for r in ps]
    J['panels'] = [{'id': job_id(J['doc'], J['page'], r, J['meaning']), 'rect': r} for r in rects]; save_job(J)
    subs = []
    for pn in J['panels']:
        f = os.path.join(JOBS, pn['id'], 'job.json'); S = None
        if pn['id'] in LIVE or os.path.exists(f):
            try:
                S = LIVE.get(pn['id']) or _read_json(f)
            except (OSError, ValueError):
                S = None
        if S is None or S.get('state') != 'done' or J.get('again'):           # "다시 실행" on the whole region runs its panels again too
            import shutil
            shutil.rmtree(os.path.join(JOBS, pn['id']), ignore_errors=True)       # pipeline2.one would otherwise return the old record
            S = new_job(J['doc'], J['page'], pn['rect'], J['meaning'], parent=J['id'])
            S['state'] = 'running'; S['started'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(S)
            run_job(S, key)
        subs.append(S)
    J['usd'] = round(J.get('usd', 0) + sum(S.get('usd') or 0 for S in subs), 6)
    J['outcome'] = {'opened': any((S.get('outcome') or {}).get('opened') for S in subs), 'split': len(subs), 'panels': [
        {'id': S['id'], 'state': S['state'], 'opened': bool((S.get('outcome') or {}).get('opened')), 'menus': (S.get('outcome') or {}).get('menus') or [],
         'reason': (S.get('outcome') or {}).get('reason') or S.get('error')} for S in subs]}
    set_step(J, 'view', 'running'); build_view(J, meta, subs)
    set_step(J, 'view', 'done', lines=['판 %d개 가운데 %d개가 열렸습니다. 결과 화면에 판마다 따로 나옵니다.' % (len(subs), sum(p_['opened'] for p_ in J['outcome']['panels']))])
    J['state'] = 'done'; J['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(J)


def fig_of(J):
    """the figure object share_template.html draws for one job: interactive, or locked with the reason"""
    d = os.path.join(JOBS, J['id']); rect = J['rect']; fig = None; why = None
    mf = os.path.join(d, FIG + '_meaning.json')
    if os.path.exists(mf):
        m = json.load(io.open(mf, encoding='utf-8'))
        if not m.get('answer'):
            why = '뜻 읽기 답을 읽지 못해 움직이게 하지 않았습니다.'
        else:
            try:
                fig = BD.curve_fig(d, FIG, rect) if m['kind'] == 'curve' else BD.stem_fig(d, d, FIG, rect)
            except Exception as e:                                              # a result the page cannot use is shown locked, not as an error
                why = '뜻 읽기 결과를 화면에 옮기지 못했습니다(%s).' % type(e).__name__
    if fig is None:
        J = dict(J, outcome=dict(J.get('outcome') or {}, reason=why or (J.get('outcome') or {}).get('reason')))
        with Image.open(os.path.join(d, FIG + '.png')) as im:
            w, h = im.size
        fig = {'rect': rect, 'w': w, 'h': h, 'u': w / max(rect[2] - rect[0], 1), 'title': '', 'summary': '', 'menus': [], 'graph': None, 'circuit': None,
               'locked': (J.get('outcome') or {}).get('reason') or J.get('error') or '뜻 읽기를 하지 않아 움직이게 하지 않았습니다.'}
    return fig



def share_skin(tpl):
    """the graph page's own styles, then share_service.css: the service's window, paper and panel, light and dark (2026-11-29)"""
    sk = io.open(os.path.join(CODE, 'share_service.css'), encoding='utf-8').read()
    i = tpl.rindex('</style></head>')
    return tpl[:i] + sk + tpl[i:]

def build_view(J, meta, subs=None):
    """one page of share_template.html: the PDF page as it is, the chosen picture (or each of its panels) interactive in place,
    or locked with the reason"""
    d = os.path.join(JOBS, J['id'])
    page = pymupdf.open(os.path.join(doc_dir(J['doc']), 'doc.pdf'))[J['page'] - 1]
    pm = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)); buf = io.BytesIO()
    Image.frombytes('RGB', (pm.width, pm.height), pm.samples).save(buf, 'WEBP', quality=70, method=6)
    figs = [fig_of(S) for S in subs] if subs else [fig_of(J)]
    fig = next((f for f in figs if not f.get('locked')), figs[0])
    title = fig.get('title') or meta['name']
    slide = {'n': J['page'], 'src': re.sub(r'\.pdf$', '', meta['name'], flags=re.I), 'title': title, 'w': page.rect.width, 'h': page.rect.height,
             'img': base64.b64encode(buf.getvalue()).decode(), 'figs': figs}
    tpl = io.open(os.path.join(CODE, 'share_template.html'), encoding='utf-8').read()
    import ui
    tpl = ui.inline(tpl)                                                       # the shared design (2026-11-29)
    tpl = share_skin(tpl)
    tpl = re.sub(r'<footer>.*?</footer>', '<footer>움직이는 PDF로 만든 화면이에요.</footer>', tpl, flags=re.S)
    tpl = re.sub(r'<header class="hero">.*?</header>', '', tpl, flags=re.S)      # the page itself first; the service explains the rest
    tpl = tpl.replace("(si + 1) + '쪽, '", "D.slides[si].n + '쪽, '")           # the real page number in the side panel
    io.open(os.path.join(d, 'view.html'), 'w', encoding='utf-8').write(tpl.replace('__DATA__', ui.data({'slides': [slide]})))


def worker(key_file):
    while True:                                                                 # nothing may end this loop: a dead worker leaves runs hanging
        J = Q.get(); key = None
        try:
            key = io.open(key_file, encoding='utf-8').read().strip()
            J['state'] = 'running'; J['started'] = time.strftime('%Y-%m-%d %H:%M:%S'); save_job(J)
            run_job(J, key)
        except BaseException as e:
            try:
                J['state'] = 'error'; J['error'] = '%s: %s' % (type(e).__name__, str(e)[:300]); save_job(J)
            except BaseException:
                pass
        finally:
            key = None; Q.task_done()


# ---------------------------------------------------------------- web
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024                    # scanned textbooks are 300 MB and more (2026-11-28: 317 MB and 363 MB were refused at 200 MB)
ARGS = None


@app.after_request
def no_cache(r):
    r.headers['Cache-Control'] = 'no-store'; return r


# ---------------------------------------------------------------- access lock (2026-12-01)
# With --lock FILE every page and API call asks for the access password kept in that file (outside the repository), so that the
# server can sit behind a public address: anyone who reaches it could otherwise upload PDFs and spend the API budget. One shared
# password, a signed session cookie (a new signing key at every start, so a restart signs everyone out), and a growing wait after
# three wrong tries from one address. Without --lock nothing changes (local use). Everyone signed in sees the same documents.
# The password may be short (4 characters at least: the owner chose a 4-digit one), so wrong tries are also counted over all
# addresses: after 10 within an hour, one try a minute is let through, whoever it comes from. A guesser spread over many
# addresses then needs days for 10,000 codes; the price is that the owner waits too while someone is guessing.
LOCKED = {'pw': None, 'fails': {}, 'all': []}
# where the source of this service is published: it uses PyMuPDF (AGPL-3.0), so whoever uses it over a network is offered the source
SOURCE_URL = 'https://github.com/PLAUROS/interactive-pdf'
LOGIN_PAGE = '''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>움직이는 PDF</title><link rel="stylesheet" href="/ui.css"><style>
/* the same design as the service (ui.css, 2026-12-01): one card on the canvas, a capsule field and the view's one tinted action */
body{min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px}
form{width:min(380px,100%);display:flex;flex-direction:column;gap:12px;padding:36px 32px 28px;border-radius:32px;background:var(--panel);box-shadow:var(--paper-shadow)}
h1{font-size:var(--t-large);line-height:1.15;letter-spacing:var(--tr-title);font-weight:var(--w-bold);margin:0}
p{font-size:var(--t-call);letter-spacing:var(--tr-call);line-height:1.5;color:var(--label-2)}p.lead{margin:0 0 10px}
input{height:var(--h-big);padding:0 18px;border:0;border-radius:var(--r-cap);background:var(--fill);color:var(--label);font-size:var(--t-call);letter-spacing:.1em}
input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.err{color:var(--bad);font-size:var(--t-body);min-height:1.5em;margin:0}.fine{font-size:var(--t-cap);margin-top:6px;color:var(--label-2)}.fine a{color:inherit;text-decoration:underline;text-underline-offset:2px}
</style></head><body>
<form method="post" action="/login"><h1>움직이는 PDF</h1><p class="lead">접속 암호를 입력하면 열립니다.</p>
<input type="password" name="password" aria-label="접속 암호" autocomplete="current-password" autofocus required>
<button class="btn primary large wide" type="submit">들어가기</button><p class="err" role="alert">{{msg}}</p>
<p class="fine">올린 PDF의 쪽과 그림은 계산을 위해 Anthropic API로 전송됩니다. <a href="{{src}}" rel="noopener">소스 코드</a> (AGPL-3.0)</p></form></body></html>'''


def lock_with(path):
    """turns the lock on with the password in the file at path; the reason as text when the file cannot be used"""
    import datetime
    if not os.path.exists(path):
        return '접속 암호 파일이 없습니다: %s' % path
    pw = io.open(path, encoding='utf-8-sig').read().strip()
    if len(pw) < 4:
        return '접속 암호가 4자보다 짧습니다: %s' % path
    LOCKED['pw'] = hashlib.sha256(pw.encode('utf-8')).digest(); LOCKED['fails'].clear(); del LOCKED['all'][:]
    app.secret_key = os.urandom(32)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=True,
                      PERMANENT_SESSION_LIFETIME=datetime.timedelta(days=7))
    return None


@app.before_request
def gate():
    if LOCKED['pw'] and request.host.lower().startswith('www.'):                # one address: the cookie belongs to one host name
        return redirect('https://%s%s' % (request.host[4:], request.full_path.rstrip('?')), code=301)
    if not LOCKED['pw'] or session.get('in') or request.endpoint in ('login', 'ui_css', 'fonts'):
        return None
    if request.path.startswith('/api/'):
        return jsonify(error='접속 암호를 먼저 입력해야 합니다.'), 401
    return redirect('/login')


@app.route('/login', methods=['GET', 'POST'])
def login():
    import hmac, html
    if not LOCKED['pw'] or session.get('in'):
        return redirect('/')
    msg = ''; code = 200
    if request.method == 'POST':
        who = request.headers.get('CF-Connecting-IP') or request.remote_addr or '?'      # the visitor's address behind a Cloudflare tunnel
        n, until = LOCKED['fails'].get(who, (0, 0)); now = time.time()
        LOCKED['all'][:] = [t for t in LOCKED['all'] if now - t < 3600]
        if len(LOCKED['all']) >= 10 and now - LOCKED['all'][-1] < 60:               # many wrong tries lately, from anywhere
            until = max(until, LOCKED['all'][-1] + 60)
        if now < until:
            msg = '잠시 뒤에 다시 시도해 주세요(%d초).' % (until - now + 1); code = 429
        elif hmac.compare_digest(hashlib.sha256((request.form.get('password') or '').encode('utf-8')).digest(), LOCKED['pw']):
            LOCKED['fails'].pop(who, None); session.permanent = True; session['in'] = True
            return redirect('/')
        else:
            if len(LOCKED['fails']) > 5000:
                LOCKED['fails'].clear()
            n += 1; LOCKED['fails'][who] = (n, now + min(2 ** n, 900) if n >= 3 else 0)   # 8 s after the third wrong try, doubling to 15 min
            LOCKED['all'].append(now)
            msg = '암호가 맞지 않습니다.'; code = 401
    return LOGIN_PAGE.replace('{{msg}}', html.escape(msg)).replace('{{src}}', SOURCE_URL), code


@app.get('/logout')
def logout():
    session.clear(); return redirect('/login' if LOCKED['pw'] else '/')


@app.get('/')
def index():
    return send_from_directory(HERE, 'index.html')


@app.route('/ui.css')
def ui_css():                                                                   # the shared design tokens (코드/ui_tokens.css, 2026-11-29)
    return send_from_directory(CODE, 'ui_tokens.css', mimetype='text/css')


@app.route('/fonts/<path:name>')
def fonts(name):                                                                # Pretendard Variable (OFL), bundled in 코드/fonts
    r = send_from_directory(os.path.join(CODE, 'fonts'), name)
    r.headers['Cache-Control'] = 'public, max-age=31536000, immutable'; return r


@app.get('/api/status')
def status():
    return jsonify(spent=round(spent(), 4), cap=ARGS.cap, key=os.path.exists(ARGS.key), max_run=MAX_RUN_USD, queue=Q.qsize(), model=P2.MODEL, source=SOURCE_URL)


@app.get('/api/docs')
def docs():
    out = []
    for d in sorted(os.listdir(DOCS)) if os.path.isdir(DOCS) else []:
        f = os.path.join(DOCS, d, 'meta.json')
        if os.path.exists(f):
            out.append(json.load(io.open(f, encoding='utf-8')))
    return jsonify(sorted(out, key=lambda m: m.get('added', ''), reverse=True))


@app.post('/api/upload')
def upload():
    f = request.files.get('pdf')
    if f is None:
        return jsonify(error='PDF 파일이 없습니다.'), 400
    raw = f.read()
    try:
        doc = pymupdf.open(stream=raw, filetype='pdf')
    except Exception:
        return jsonify(error='PDF로 열 수 없는 파일입니다.'), 400
    if doc.needs_pass:
        return jsonify(error='암호가 걸린 PDF는 열 수 없습니다.'), 400
    d = hashlib.sha256(raw).hexdigest()[:16]; p = os.path.join(DOCS, d); os.makedirs(p, exist_ok=True)
    if not os.path.exists(os.path.join(p, 'doc.pdf')):
        io.open(os.path.join(p, 'doc.pdf'), 'wb').write(raw)
        meta = {'doc': d, 'name': os.path.basename(f.filename or 'doc.pdf'), 'pages': doc.page_count, 'added': time.strftime('%Y-%m-%d %H:%M:%S'),
                'sizes': [[round(pg.rect.width, 1), round(pg.rect.height, 1)] for pg in doc]}
        io.open(os.path.join(p, 'meta.json'), 'w', encoding='utf-8').write(json.dumps(meta, ensure_ascii=False))
    return jsonify(doc_meta(d))


@app.delete('/api/doc/<d>')
def delete_doc(d):
    """(2026-12-01) takes an uploaded PDF off the server with everything made from it: the file, its page pictures and every
    figure run of that document (result pages, pictures, records). Refused while one of its figures is waiting or running.
    What was spent on it stays in the spending record."""
    import gc, shutil
    p = doc_dir(d); mine = []
    for j in os.listdir(JOBS) if os.path.isdir(JOBS) else []:
        if not re.fullmatch(r'[0-9a-f]{12}', j):
            continue
        try:
            J = snapshot(LIVE[j]) if j in LIVE else _read_json(os.path.join(JOBS, j, 'job.json'))
        except (OSError, ValueError):
            continue
        if J.get('doc') == d:
            mine.append(J)
    if any(J.get('state') in ('queued', 'running') for J in mine):
        return jsonify(error='이 문서의 그림을 만드는 중이라 지금은 지울 수 없습니다.'), 409
    gc.collect()                                                                # a PDF opened for a page picture may still be held open
    for J in mine:
        shutil.rmtree(os.path.join(JOBS, J['id']), ignore_errors=True); LIVE.pop(J['id'], None)
    shutil.rmtree(p, ignore_errors=True)
    left = [x for x in [p] + [os.path.join(JOBS, J['id']) for J in mine] if os.path.exists(x)]
    if left:
        log_error('delete %s: %d folder(s) could not be removed' % (d, len(left)))
        return jsonify(error='일부 파일을 지우지 못했습니다. 잠시 뒤에 다시 시도해 주세요.'), 500
    return jsonify(deleted=d, jobs=len(mine))


@app.get('/api/doc/<d>/page/<int:n>.png')
def page_png(d, n):
    p = doc_dir(d); meta = doc_meta(d)
    if not 1 <= n <= meta['pages']:
        abort(404)
    s = request.args.get('s', '1.5'); s = {'0.3': 0.3, '1.5': 1.5, '2': 2.0}.get(s, 1.5)
    f = os.path.join(p, 'pages', '%d_%s.png' % (n, s))
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        pymupdf.open(os.path.join(p, 'doc.pdf'))[n - 1].get_pixmap(matrix=pymupdf.Matrix(s, s)).save(f)
    return send_file(f, mimetype='image/png')


@app.get('/api/doc/<d>/page/<int:n>/boxes')
def boxes(d, n):
    p = doc_dir(d); meta = doc_meta(d)
    if not 1 <= n <= meta['pages']:
        abort(404)
    page = pymupdf.open(os.path.join(p, 'doc.pdf'))[n - 1]
    return jsonify(w=page.rect.width, h=page.rect.height, boxes=page_boxes(page, os.path.join(doc_dir(d), 'boxes_%d.json' % n)), jobs=[j for j in jobs_of(d) if j['page'] == n])


def clean_rect(d, n, rect):
    meta = doc_meta(d)
    if not 1 <= n <= meta['pages'] or not isinstance(rect, list) or len(rect) != 4:
        abort(400)
    W, H = meta['sizes'][n - 1]
    x0, y0, x1, y1 = [float(v) for v in rect]
    x0, x1 = sorted((max(0.0, min(W, x0)), max(0.0, min(W, x1)))); y0, y1 = sorted((max(0.0, min(H, y0)), max(0.0, min(H, y1))))
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


@app.get('/api/doc/<d>/crop')
def crop(d):
    n = int(request.args['page']); rect = clean_rect(d, n, [request.args.get(k) for k in ('x0', 'y0', 'x1', 'y1')])
    if rect[2] - rect[0] < MIN_W or rect[3] - rect[1] < MIN_H:
        abort(400)
    pm = pymupdf.open(os.path.join(doc_dir(d), 'doc.pdf'))[n - 1].get_pixmap(matrix=pymupdf.Matrix(SCALE, SCALE), clip=pymupdf.Rect(*rect))
    return send_file(io.BytesIO(pm.tobytes('png')), mimetype='image/png')


def jobs_of(d):
    out = []
    for j in sorted(os.listdir(JOBS)) if os.path.isdir(JOBS) else []:
        f = os.path.join(JOBS, j, 'job.json')
        if j in LIVE or os.path.exists(f):
            try:
                J = snapshot(LIVE[j]) if j in LIVE else _read_json(f)
            except (OSError, ValueError):
                continue
            if J['doc'] == d:
                out.append({k: J.get(k) for k in ('id', 'page', 'rect', 'state', 'outcome', 'usd', 'created', 'meaning', 'parent', 'panels')})
    return sorted(out, key=lambda j: j['created'] or '', reverse=True)


@app.post('/api/run')
def run():
    b = request.get_json(force=True); d = b.get('doc'); doc_dir(d); n = int(b.get('page')); rect = clean_rect(d, n, b.get('rect'))
    meaning = bool(b.get('meaning', True)); again = bool(b.get('again', False))
    if rect[2] - rect[0] < MIN_W or rect[3] - rect[1] < MIN_H:
        return jsonify(error='영역이 너무 작습니다(가로 %d, 세로 %d 포인트 이상).' % (MIN_W, MIN_H)), 400
    j = job_id(d, n, rect, meaning); p = os.path.join(JOBS, j)
    if os.path.exists(os.path.join(p, 'job.json')) and not again:
        J = load_job(j)
        if J['state'] != 'error':
            return jsonify(id=j, cached=True)
    if not os.path.exists(ARGS.key):
        return jsonify(error='API 키 파일이 없습니다.'), 400
    if over_cap(spent() + MAX_RUN_USD * (Q.unfinished_tasks + 1)):                 # runs already waiting or running count at their most
        return jsonify(error='지출 상한에 닿을 수 있어 실행하지 않았습니다(지금 %.2f달러, 대기·실행 중 %d개, 상한 %.2f달러). 기다리거나 서버를 --cap 값을 올려 다시 켜야 합니다.' % (
            spent(), Q.unfinished_tasks, ARGS.cap)), 400
    if again and os.path.isdir(p):
        import shutil
        shutil.rmtree(p)
    J = new_job(d, n, rect, meaning); J['again'] = again; Q.put(J)
    return jsonify(id=j, cached=False)


@app.post('/api/job/<j>/explain')
def explain_job(j):
    """(2026-11-30) the explain view of a refused figure, made when the person asks for it (the result's button)"""
    J = load_job(j); o = J.get('outcome') or {}
    if J.get('state') != 'done' or not o.get('explain_offer'):
        return jsonify(error='이 그림은 짚어 보기를 만들 수 없습니다.'), 400
    if not os.path.exists(ARGS.key):
        return jsonify(error='API 키 파일이 없습니다.'), 400
    if over_cap(spent() + EXPLAIN_USD + MAX_RUN_USD * Q.unfinished_tasks):
        return jsonify(error='지출 상한에 닿을 수 있어 만들지 않았습니다(지금 %.2f달러, 상한 %.2f달러).' % (spent(), ARGS.cap)), 400
    J['explain_only'] = True; J['state'] = 'queued'; set_step(J, 'explain', 'waiting', lines=[]); save_job(J); Q.put(J)
    return jsonify(id=j)


@app.get('/api/job/<j>')
def job(j):
    J = load_job(j); J['queue_ahead'] = Q.qsize() if J['state'] == 'queued' else 0
    for pn in J.get('panels') or []:                                            # each panel's progress, for the parent's page
        try:
            S = load_job(pn['id'])
            now = next((s_['label'] for s_ in S['steps'] if s_['state'] == 'running'), None)
            pn.update(state=S['state'], usd=S.get('usd'), outcome=S.get('outcome'), now=now, error=S.get('error'))
        except Exception:
            pn.update(state='waiting')
    return jsonify(J)


@app.get('/api/job/<j>/file/<name>')
def job_file(j, name):
    if not re.fullmatch(r'[A-Za-z0-9_]+\.(png|html)', name):
        abort(404)
    f = os.path.join(job_dir(j), name)
    if not os.path.exists(f):
        abort(404)
    return send_file(f, mimetype='text/html' if name.endswith('.html') else 'image/png')


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8770); ap.add_argument('--cap', type=float, default=None, help='most the server may spend on model calls, in dollars; left out: no cap')
    ap.add_argument('--key', default=os.path.join(os.path.expanduser('~'), '.anthropic_key.txt'))
    ap.add_argument('--data', default=None, help='another data folder (for example the one replay_test.py filled)')
    ap.add_argument('--lock', default=None, help='a text file with the access password: the whole service then asks for it (for a server behind a public address)')
    ARGS = ap.parse_args()
    global DATA, DOCS, JOBS
    if ARGS.data:
        DATA = os.path.abspath(ARGS.data); DOCS = os.path.join(DATA, 'docs'); JOBS = os.path.join(DATA, 'jobs')
    os.makedirs(DOCS, exist_ok=True); os.makedirs(JOBS, exist_ok=True)
    for j in os.listdir(JOBS):                                                  # a run cut off by a restart is marked, not resumed (it may have been charged)
        f = os.path.join(JOBS, j, 'job.json')
        if os.path.exists(f):
            J = json.load(io.open(f, encoding='utf-8'))
            if J['state'] in ('queued', 'running'):
                J['state'] = 'error'; J['error'] = '서버가 다시 켜져 실행이 끊겼습니다. 다시 실행하면 처음부터 합니다.'; save_job(J)
    if ARGS.lock:                                                                # asked to be locked: never start unlocked instead
        why = lock_with(ARGS.lock)
        if why:
            sys.exit(why)
    threading.Thread(target=worker, args=(ARGS.key,), daemon=True).start()
    threading.Thread(target=warm_detector, daemon=True).start()
    print('http://127.0.0.1:%d  (%s, spent $%.4f, %s)' % (ARGS.port, 'no spending cap' if ARGS.cap is None else 'cap $%.2f' % ARGS.cap, spent(), 'locked: asks for the access password' if LOCKED['pw'] else 'no lock: local use only'), flush=True)
    app.run(host='127.0.0.1', port=ARGS.port, threaded=True, debug=False)


if __name__ == '__main__':
    main()
