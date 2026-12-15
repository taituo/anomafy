"""Compare keyword, System One and generative scores. Anything learned is learned on other folds."""
import json, re, collections, random
import numpy as np
data = json.load(open('data/testset.json'))
Y = np.array([r['y'] for r in data]); N = len(Y)
ans = collections.defaultdict(dict)
for a in map(json.loads, open('data/answers.jsonl')):
    if a['p'] is not None and 0 <= a['p'] <= 1: ans[a['s']][a['id']] = a
# folds: one whole alert category (or message family) always stays in one fold
rnd = random.Random(3); fold = {}
for y in (1, 0):
    size = collections.Counter(r['group'] for r in data if r['y'] == y)
    gs = sorted(size); rnd.shuffle(gs); gs.sort(key=lambda g: -size[g]); load = [0] * 5
    for g in gs:
        k = load.index(min(load)); fold[(y, g)] = k; load[k] += size[g]
F = np.array([fold[(r['y'], r['group'])] for r in data])
tok = [set(re.findall(r'[a-z]{3,}', r['masked'].lower())) | {'LEVEL=' + r['level'], 'COMP=' + r['component']} for r in data]
logit = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
sig = lambda z: 1 / (1 + np.exp(-z))

def nb_fit(idx):
    c = [collections.Counter(), collections.Counter()]; n = [0, 0]
    for i in idx:
        n[Y[i]] += 1; c[Y[i]].update(tok[i])
    w = {t: np.log((c[1][t] + .5) / (n[1] + 1)) - np.log((c[0][t] + .5) / (n[0] + 1)) for t in set(c[0]) | set(c[1]) if c[0][t] + c[1][t] >= 2}
    return w, np.log(n[1] / n[0])
def nb_p(m, idx): return sig(np.array([m[1] + sum(m[0].get(t, 0) for t in tok[i]) for i in idx]))
def nb_oof(idx, f):
    out = np.zeros(N)
    for k in set(f[idx]):
        te = idx[f[idx] == k]; out[te] = nb_p(nb_fit(idx[f[idx] != k]), te)
    return out
def lr_fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1])
    for _ in range(3000): w -= .1 * (Z.T @ (sig(Z @ w) - y) / len(y) + .01 * np.r_[0, w[1:]])
    return lambda X: sig(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)
def stack(cols):
    out = np.zeros(N)
    for k in range(5):
        tr, te = np.where(F != k)[0], np.where(F == k)[0]
        inner = nb_oof(tr, F); full = inner.copy(); full[te] = nb_p(nb_fit(tr), te)
        X = np.c_[tuple(logit(c) for c in cols) + (logit(full),)]
        out[te] = lr_fit(X[tr], Y[tr])(X[te])
    return out
rank = lambda s: np.array([(s < v).sum() + ((s == v).sum() + 1) / 2 for v in s])
def auroc(y, s):
    r = rank(s); p = y.sum(); return (r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))
def ap(y, s):
    out = 0; prev = 0
    for v in np.unique(s)[::-1]:
        m = s >= v; rec = y[m].sum() / y.sum(); out += (rec - prev) * y[m].mean(); prev = rec
    return out
def prf(y, h):
    tp = (y & h).sum(); p = tp / max(h.sum(), 1); r = tp / y.sum(); return p, r, 2 * p * r / max(p + r, 1e-9)
def tuned(s):
    h = np.zeros(N, int); ts = []
    for k in range(5):
        tr = F != k; c = np.unique(s[tr]); t = max(c, key=lambda v: prf(Y[tr], (s[tr] >= v).astype(int))[2])
        h[F == k] = s[F == k] >= t; ts.append(round(float(t), 2))
    return h, ts
def ece(y, s):
    b = np.minimum((s * 10).astype(int), 9); return sum((b == k).mean() * abs(y[b == k].mean() - s[b == k].mean()) for k in set(b))
WORDS = re.compile(r'fatal|panic|error|fail|terminat|sever|timed? ?out|refus|interrupt|abort|unable|cannot|lost', re.I)
S = {'level is FATAL/FAILURE': np.array([r['level'] in ('FATAL', 'FAILURE') for r in data], float),
     'fixed keyword list': np.array([bool(WORDS.search(r['example'])) for r in data], float),
     'learned keywords': nb_oof(np.arange(N), F)}
for s, d in ans.items():
    if len(d) >= .98 * N: S[s] = np.array([d[i]['p'] if i in d else .5 for i in range(N)], float)
    else: print('incomplete', s, len(d))
if 'jev-1.13' in S: S['jev + keywords'] = stack([S['jev-1.13']])
if 'jev-1.13 12-shot' in S: S['jev 12-shot + keywords'] = stack([S['jev-1.13 12-shot']])
for g in ('haiku-5.5', 'gpt-6-luna', 'haiku-5.5 12-shot'):
    if g in S: S[g + ' + keywords'] = stack([S[g]])
if 'haiku-5.5' in S: S['jev + haiku + keywords'] = stack([S['jev-1.13'], S['haiku-5.5']])
rng = np.random.default_rng(0); G = collections.defaultdict(list); [G[(r['y'], r['group'])].append(i) for i, r in enumerate(data)]; G = [np.array(v) for v in G.values()]; B = [np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]) for _ in range(500)]
print(f'{"system":26}{"AUROC":>7}{"AP":>6} {"AP 95%":>12} |F1@.5 |tuned P    R    F1 |ECE  |p50 s  $/1k')
boot = {}; res = {}
for n, s in S.items():
    boot[n] = np.array([ap(Y[b], s[b]) for b in B]); lo, hi = np.percentile(boot[n], [2.5, 97.5])
    f5 = prf(Y, (s >= .5).astype(int))[2]; h, ts = tuned(s); p, r, f = prf(Y, h); a = ans.get(n)
    lat = np.median([x['t'] for x in a.values()]) if a else 0; cost = np.mean([x['cost'] or 0 for x in a.values()]) * 1000 if a else 0
    res[n] = dict(auroc=float(auroc(Y, s)), ap=float(ap(Y, s)), lo=float(lo), hi=float(hi), f1_05=float(f5), p=float(p), r=float(r), f1=float(f), ece=float(ece(Y, s)), p50=float(lat), per1k=float(cost), thresholds=ts)
    print(f'{n:26}{auroc(Y,s):7.3f}{ap(Y,s):6.3f} {lo:.2f}-{hi:.2f}    | {f5:.2f} | {p:.2f} {r:.2f} {f:.2f} |{ece(Y,s):.3f}| {lat:.2f} {cost:.4f}  {ts}')
print('\ngate: share of normal lines dropped while keeping every alert / 95% of alerts')
for n, s in S.items():
    c = [np.quantile(s[Y == 1], q, method='lower') for q in (0, .05)]; print(f'  {n:26} {100*(s[Y==0] < c[0]).mean():4.0f}%  {100*(s[Y==0] < c[1]).mean():4.0f}%')
print('\npaired AP difference (95% interval)')
for a, b in [('jev-1.13', g) for g in S if g in ('haiku-5.5', 'gpt-6-luna', 'gpt-6-luna-think', 'deepseek-flash', 'learned keywords', 'haiku-5.5 12-shot', 'gpt-6-luna-think 12-shot')] + [('jev-1.13 12-shot', g) for g in S if g.endswith('12-shot') or g == 'jev-1.13'] + [('jev 12-shot + keywords', g) for g in S if 'keywords' in g] + [('jev + keywords', g) for g in S if g in ('jev-1.13', 'learned keywords', 'haiku-5.5', 'gpt-6-luna-think', 'haiku-5.5 + keywords')]:
    if a in S: d = boot[a] - boot[b]; print(f'  {a} minus {b}: {res[a]["ap"]-res[b]["ap"]:+.3f} [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]')
s = S['jev-1.13']; b = np.minimum((s * 10).astype(int), 9)
print('\njev buckets'); [print(f'  {k/10:.1f}-{k/10+.1:.1f}: n={int((b==k).sum()):3d} real alerts={int(Y[b==k].sum()):3d} {100*Y[b==k].mean():4.0f}%') for k in range(10) if (b == k).any()]
print('\njev misses (lowest alerts)'); [print(f'  {s[i]:.2f} {data[i]["tag"]:9} {data[i]["text"][:95]}') for i in sorted(np.where(Y == 1)[0], key=lambda i: s[i])[:8]]
print('\njev false alarms'); [print(f'  {s[i]:.2f} {data[i]["text"][:105]}') for i in sorted(np.where(Y == 0)[0], key=lambda i: -s[i])[:10]]
w = nb_fit(np.arange(N))[0]; o = sorted(w, key=w.get)
print('\nvocabulary for alert:', ', '.join(o[::-1][:18])); print('vocabulary against:', ', '.join(o[:14]))
json.dump(res, open('data/results.json', 'w'), indent=1)
