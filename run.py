"""Build the test set, ask every model about every message, cache to data/answers.jsonl."""
import json, os, random, re, time, urllib.request, urllib.error, collections
from concurrent.futures import ThreadPoolExecutor
KEY = os.environ['OPENROUTER_API_KEY']
BASE = 'https://openrouter.ai/api/v1'
DEFN = ('This is one line from the system log of a BlueGene/L supercomputer. '
        'An ALERT is a line reporting a failure that a system administrator should act on: '
        'a hardware or software fault that breaks a job, a node, a link or a service. '
        'NOT an alert: routine information, corrected errors, status changes, '
        'and diagnostic detail that only describes state.')
Q = 'Is this line an ALERT?'
GEN = {'haiku-5.5': ('anthropic/claude-haiku-5.5', {'enabled': False}),
       'gpt-6-luna': ('openai/gpt-6-luna', {'effort': 'none'}),
       'gpt-6-luna-think': ('openai/gpt-6-luna', {'effort': 'medium'}),
       'deepseek-flash': ('deepseek/deepseek-v4.1-flash', {'enabled': False})}
SYSTEMS = ['jev-1.13'] + list(GEN)

def build():
    rows = json.load(open('data/templates.json'))
    rnd = random.Random(7)
    pos, neg = [], {}
    for r in rows:
        tags = [k for k in r['labels'] if k != '-']
        if tags and '-' in r['labels']: continue
        r['tag'] = max(tags, key=r['labels'].get) if tags else '-'
        r['y'] = int(bool(tags))
        words = re.findall(r'[A-Za-z]{2,}', r['masked'].replace('<', ' '))
        r['group'] = r['tag'] if tags else r['level'] + ' ' + ' '.join(words[:3])
        if tags: pos.append(r)
        elif r['level'] in ('INFO', 'WARNING', 'SEVERE', 'ERROR', 'FAILURE', 'FATAL'):
            neg.setdefault(r['group'], []).append(r)
    one = [rnd.choice(v) for _, v in sorted(neg.items())]
    hard = [r for r in one if r['level'] not in ('INFO', 'WARNING')]
    easy = [r for r in one if r['level'] in ('INFO', 'WARNING')]
    print('distinct negative groups: hard', len(hard), 'easy', len(easy))
    rnd.shuffle(hard); rnd.shuffle(easy)
    data = pos + hard[:160] + easy[:160]
    for i, r in enumerate(data):
        r['id'] = i; r['text'] = f"{r['component']} {r['level']} {r['example']}"
    json.dump(data, open('data/testset.json', 'w'), indent=0)
    print('test set', len(data), 'alerts', len(pos), collections.Counter((r['level'], r['y']) for r in data))
    return data

def post(path, body):
    for a in range(5):
        t = time.time()
        try:
            rq = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                {'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
            with urllib.request.urlopen(rq, timeout=120) as f: d = json.load(f)
            if 'error' in d: raise ValueError(str(d['error'])[:200])
            return d, time.time() - t
        except urllib.error.HTTPError as e:
            err = f'{e.code} {e.read()[:200]}'
            if e.code in (400, 401, 402, 403, 404): break
        except Exception as e: err = repr(e)[:200]
        time.sleep(2 ** a)
    return {'fail': err}, 0

def ask(s, r):
    if s.startswith('jev'):
        d, t = post('/systemone', {'model': 'typesafe/' + s, 'state': r['text'],
            'questions': {'alert': {'type': 'noul', 'instructions': DEFN + ' ' + Q}}})
        p = d.get('answers', {}).get('alert', {}).get('noul')
    else:
        mid, rs = GEN[s]
        d, t = post('/chat/completions', {'model': mid, 'reasoning': rs, 'max_tokens': 3000, 'messages': [
            {'role': 'system', 'content': DEFN + ' ' + Q + ' Reply with JSON only: {"p": x} where x is your probability from 0.00 to 1.00 that it is an ALERT.'},
            {'role': 'user', 'content': r['text']}]})
        txt = ((d.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        m = re.search(r'"?p"?\s*:\s*([01]?\.?\d+)', txt)
        p = float(m.group(1)) if m else None
    return {'s': s, 'id': r['id'], 'p': p, 't': round(t, 3), 'cost': (d.get('usage') or {}).get('cost'), 'fail': d.get('fail')}

if __name__ == '__main__':
    data = build()
    path = 'data/answers.jsonl'
    done = set()
    if os.path.exists(path):
        done = {(a['s'], a['id']) for a in map(json.loads, open(path)) if a['p'] is not None}
    with open(path, 'a') as out:
        for s in SYSTEMS:
            todo = [r for r in data if (s, r['id']) not in done]
            t = time.time(); bad = 0; cost = 0
            with ThreadPoolExecutor(8) as ex:
                for a in ex.map(lambda r: ask(s, r), todo):
                    out.write(json.dumps(a) + '\n'); cost += a['cost'] or 0
                    if a['p'] is None:
                        bad += 1
                        if bad == 1: print('  first failure:', a['fail'])
            out.flush()
            print(f'{s}: {len(todo)} asked, {bad} bad, ${cost:.4f}, {time.time()-t:.0f}s', flush=True)
