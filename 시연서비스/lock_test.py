# Free test of the access lock of the service (2026-12-01): no model call, no key, a throwaway password made here.
# Without the lock everything answers as before; with it, pages go to /login and API calls answer 401 until the password is given,
# wrong tries are slowed down after the third, and signing out locks again.
# Usage (from 19_상호작용PDF): python -I -X utf8 시연서비스/lock_test.py <temp dir>
import io, os, secrets, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import server as SV


def main():
    tmp = sys.argv[1]
    SV.DATA = tmp; SV.DOCS = os.path.join(tmp, 'docs'); SV.JOBS = os.path.join(tmp, 'jobs'); os.makedirs(SV.DOCS, exist_ok=True); os.makedirs(SV.JOBS, exist_ok=True)

    class Args:
        cap = 3.0; key = os.path.join(tmp, 'no-key.txt')
    SV.ARGS = Args; ok = []

    def check(name, cond):
        ok.append(bool(cond)); print('%-62s %s' % (name, 'ok' if cond else 'FAILED'))
    c = SV.app.test_client()
    check('no lock: front page opens', c.get('/').status_code == 200)
    check('no lock: status answers', c.get('/api/status').status_code == 200)
    check('no lock: /login goes to the front page', c.get('/login').status_code == 302)

    check('a missing password file is refused', SV.lock_with(os.path.join(tmp, 'none.txt')) and not SV.LOCKED['pw'])
    short = os.path.join(tmp, 'short.txt'); io.open(short, 'w', encoding='utf-8').write('abc')
    check('a password under 4 characters is refused', SV.lock_with(short) and not SV.LOCKED['pw'])
    pw = secrets.token_urlsafe(12); f = os.path.join(tmp, 'pw.txt'); io.open(f, 'w', encoding='utf-8').write(pw + '\n')
    check('lock turned on from a password file', SV.lock_with(f) is None and SV.LOCKED['pw'])

    c = SV.app.test_client(); B = 'https://localhost'                           # the cookie is Secure: the public address is https
    r = c.get('/', base_url=B); check('locked: front page goes to /login', r.status_code == 302 and r.headers['Location'].endswith('/login'))
    check('locked: status answers 401', c.get('/api/status', base_url=B).status_code == 401)
    check('locked: document list answers 401', c.get('/api/docs', base_url=B).status_code == 401)
    check('locked: upload answers 401', c.post('/api/upload', base_url=B, data={}).status_code == 401)
    check('locked: run answers 401', c.post('/api/run', base_url=B, json={}).status_code == 401)
    check('locked: a job file answers 401', c.get('/api/job/abc/file/view.html', base_url=B).status_code == 401)
    r = c.get('/login', base_url=B); page = r.get_data(as_text=True)
    check('locked: /login shows the form', r.status_code == 200 and 'name="password"' in page)
    check('locked: the style sheet and the font still load', c.get('/ui.css', base_url=B).status_code == 200 and c.get('/fonts/LICENSE.txt', base_url=B).status_code == 200)
    r = c.post('/login', base_url=B, data={'password': 'wrong-password'}); check('wrong password: 401, not signed in', r.status_code == 401 and c.get('/api/status', base_url=B).status_code == 401)
    c.post('/login', base_url=B, data={'password': 'wrong-2'}); c.post('/login', base_url=B, data={'password': 'wrong-3'})
    r = c.post('/login', base_url=B, data={'password': pw}); check('after three wrong tries even the right password must wait (429)', r.status_code == 429)
    SV.LOCKED['fails'].clear()
    r = c.post('/login', base_url=B, data={'password': pw}); check('right password: signed in', r.status_code == 302 and c.get('/api/status', base_url=B).status_code == 200)
    ck = r.headers.get('Set-Cookie', ''); check('the cookie is HttpOnly, Secure and SameSite=Lax', all(x in ck for x in ('HttpOnly', 'Secure', 'SameSite=Lax')))
    check('signed in: front page opens', c.get('/', base_url=B).status_code == 200)
    check('the cookie is not sent over plain http', c.get('/api/status', base_url='http://pdf.example.test').status_code == 401)
    r = c.get('/api/status?x=1', base_url='https://www.example.test')
    check('the www address is sent on to the bare one (301)', r.status_code == 301 and r.headers['Location'] == 'https://example.test/api/status?x=1')
    c2 = SV.app.test_client(); check('another visitor is still locked out', c2.get('/api/status', base_url=B).status_code == 401)
    c.get('/logout', base_url=B); check('signing out locks again', c.get('/api/status', base_url=B).status_code == 401)
    # wrong tries from many addresses: after 10 within the hour the next try waits, whoever it comes from
    SV.LOCKED['fails'].clear(); del SV.LOCKED['all'][:]
    for k in range(10):
        SV.app.test_client().post('/login', base_url=B, data={'password': 'guess-%d' % k}, headers={'CF-Connecting-IP': '203.0.113.%d' % k})
    r = SV.app.test_client().post('/login', base_url=B, data={'password': pw}, headers={'CF-Connecting-IP': '198.51.100.7'})
    check('10 wrong tries from 10 addresses: a new address must wait too (429)', r.status_code == 429)
    SV.LOCKED['all'][:] = [t - 61 for t in SV.LOCKED['all']]
    r = SV.app.test_client().post('/login', base_url=B, data={'password': pw}, headers={'CF-Connecting-IP': '198.51.100.7'})
    check('a minute later one try is let through', r.status_code == 302)
    pin = os.path.join(tmp, 'pin.txt'); io.open(pin, 'w', encoding='utf-8').write('4821')
    check('a 4-character password is accepted', SV.lock_with(pin) is None)
    print('%d of %d checks passed' % (sum(ok), len(ok)))


if __name__ == '__main__':
    main()
