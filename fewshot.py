"""Same 12 worked examples for System One and generative models; examples never come from the tested fold."""
import json, random, collections, run
from concurrent.futures import ThreadPoolExecutor
data = json.load(open('data/testset.json'))
rnd = random.Random(3); fold = {}
for y in (1, 0):
    size = collections.Counter(r['group'] for r in data if r['y'] == y)
    gs = sorted(size); rnd.shuffle(gs); gs.sort(key=lambda g: -size[g]); load = [0] * 5
    for g in gs:
        k = load.index(min(load)); fold[(y, g)] = k; load[k] += size[g]
shots = {}
for k in range(5):
    r2 = random.Random(100 + k); ex = []
    for y in (1, 0):
        pool = [r for r in data if r['y'] == y and fold[(y, r['group'])] != k and (y or r['level'] == 'FATAL' or r['id'] % 3 == 0)]
        r2.shuffle(pool); seen = set()
        for r in pool:
            if r['group'] not in seen and len(seen) < 6: seen.add(r['group']); ex.append(r)
    r2.shuffle(ex)
    shots[k] = ' Examples: ' + ' '.join(f"[{'ALERT' if r['y'] else 'NOT ALERT'}] {r['text'][:160]}" for r in ex) + ' End of examples. '
base = run.DEFN
def go(s, r):
    return run.ask_with(s, r, base + shots[fold[(r['y'], r['group'])]])
def ask_with(s, r, defn):
    if s.startswith('jev'):
        d, t = run.post('/systemone', {'model': 'typesafe/' + s, 'state': r['text'], 'questions': {'alert': {'type': 'noul', 'instructions': defn + ' ' + run.Q}}})
        p = d.get('answers', {}).get('alert', {}).get('noul')
    else:
        mid, rs = run.GEN[s]
        d, t = run.post('/chat/completions', {'model': mid, 'reasoning': rs, 'max_tokens': 3000, 'messages': [
            {'role': 'system', 'content': defn + ' ' + run.Q + ' Reply with JSON only: {"p": x} where x is your probability from 0.00 to 1.00 that it is an ALERT.'},
            {'role': 'user', 'content': r['text']}]})
        txt = ((d.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        m = run.re.search(r'"?p"?\s*:\s*([01]?\.?\d+)', txt); p = float(m.group(1)) if m else None
    return {'s': s + ' 12-shot', 'id': r['id'], 'p': p, 't': round(t, 3), 'cost': (d.get('usage') or {}).get('cost'), 'fail': d.get('fail')}
run.ask_with = ask_with
with open('data/answers.jsonl', 'a') as out:
    for s in ('jev-1.13', 'haiku-5.5', 'gpt-6-luna', 'gpt-6-luna-think'):
        with ThreadPoolExecutor(8) as ex: A = list(ex.map(lambda r: go(s, r), data))
        for a in A: out.write(json.dumps(a) + '\n')
        print(s, 'bad', sum(a['p'] is None for a in A), 'cost', round(sum(a['cost'] or 0 for a in A), 4), flush=True)
