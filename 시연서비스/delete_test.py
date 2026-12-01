# Free test of taking an uploaded PDF off the server and of running without a spending cap (2026-12-01): no model call, no key.
# A two-page PDF is made here, uploaded, a page picture is drawn from it (so the file has been opened), a finished and a running
# figure run are put beside it, and the document is deleted through the API.
# Usage (from 19_상호작용PDF): python -I -X utf8 시연서비스/delete_test.py <temp dir>
import io, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pymupdf
import server as SV


def a_pdf(text):
    d = pymupdf.open()
    for k in range(2):
        d.new_page(width=300, height=200).insert_text((40, 80), '%s, page %d' % (text, k + 1))
    return d.tobytes()


def a_job(j, doc, state):
    p = os.path.join(SV.JOBS, j); os.makedirs(p, exist_ok=True)
    io.open(os.path.join(p, 'job.json'), 'w', encoding='utf-8').write(json.dumps({'id': j, 'doc': doc, 'page': 1, 'rect': [0, 0, 100, 100], 'state': state, 'steps': [], 'created': '2026-12-01 00:00:00'}))
    io.open(os.path.join(p, 'view.html'), 'w', encoding='utf-8').write('<p>result</p>')
    return p


def main():
    tmp = sys.argv[1]
    SV.DATA = tmp; SV.DOCS = os.path.join(tmp, 'docs'); SV.JOBS = os.path.join(tmp, 'jobs'); os.makedirs(SV.DOCS, exist_ok=True); os.makedirs(SV.JOBS, exist_ok=True)

    class Args:
        cap = None; key = os.path.join(tmp, 'no-key.txt')
    SV.ARGS = Args; ok = []

    def check(name, cond):
        ok.append(bool(cond)); print('%-66s %s' % (name, 'ok' if cond else 'FAILED'))
    c = SV.app.test_client()
    st = c.get('/api/status').get_json()
    check('no cap: the status says so and nothing counts as over it', st['cap'] is None and not SV.over_cap(1e9))
    Args.cap = 3.0
    check('with a cap of 3 dollars: 2.9 is under, 3.1 is over', not SV.over_cap(2.9) and SV.over_cap(3.1) and c.get('/api/status').get_json()['cap'] == 3.0)
    Args.cap = None

    up = lambda raw, name: c.post('/api/upload', data={'pdf': (io.BytesIO(raw), name)}, content_type='multipart/form-data').get_json()
    first = a_pdf('first')                                                      # the document number is the hash of the file: the same bytes again later
    A = up(first, 'first.pdf')['doc']; B = up(a_pdf('second'), 'second.pdf')['doc']
    r = c.get('/api/doc/%s/page/1.png?s=0.3' % A); check('a page picture of the first document is drawn', r.status_code == 200 and len(r.data) > 100); r.close()
    ja = a_job('aaaaaaaaaaaa', A, 'done'); jb = a_job('bbbbbbbbbbbb', B, 'done')
    check('two documents are listed', len(c.get('/api/docs').get_json()) == 2)
    check('an unknown document answers 404', c.delete('/api/doc/0123456789abcdef').status_code == 404)
    check('a name that is not a document number answers 404', c.delete('/api/doc/..%2F..%2Fjobs').status_code == 404 and c.delete('/api/doc/xyz').status_code == 404)

    jr = a_job('cccccccccccc', A, 'running')
    r = c.delete('/api/doc/' + A); check('refused while a figure of it is running (409), nothing removed', r.status_code == 409 and os.path.isdir(os.path.join(SV.DOCS, A)) and os.path.isdir(ja))
    a_job('cccccccccccc', A, 'done')
    r = c.delete('/api/doc/' + A); check('deleted: answers with the document and its 2 runs', r.status_code == 200 and r.get_json() == {'deleted': A, 'jobs': 2})
    check('the PDF, its page pictures and its runs are gone from the disk', not os.path.exists(os.path.join(SV.DOCS, A)) and not os.path.exists(ja) and not os.path.exists(jr))
    check('the other document and its run are untouched', os.path.isfile(os.path.join(SV.DOCS, B, 'doc.pdf')) and os.path.isdir(jb))
    docs = c.get('/api/docs').get_json(); check('only the other document is listed', [d['doc'] for d in docs] == [B])
    check('its pages and results no longer answer', c.get('/api/doc/%s/page/1.png' % A).status_code == 404 and c.get('/api/job/aaaaaaaaaaaa/file/view.html').status_code == 404)
    check('deleting it again answers 404', c.delete('/api/doc/' + A).status_code == 404)
    r = up(first, 'first.pdf'); check('the same PDF can be uploaded again', r.get('doc') == A and r.get('pages') == 2)

    pw = os.path.join(tmp, 'pw.txt'); io.open(pw, 'w', encoding='utf-8').write('test-password-1\n'); SV.lock_with(pw)
    check('locked: deleting needs the password (401) and removes nothing', SV.app.test_client().delete('/api/doc/' + B, base_url='https://localhost').status_code == 401 and os.path.isdir(os.path.join(SV.DOCS, B)))
    print('%d of %d checks passed' % (sum(ok), len(ok)))


if __name__ == '__main__':
    main()
