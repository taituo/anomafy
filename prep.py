"""Stream BGL.zip -> one row per distinct masked message (no unpacking to disk)."""
import zipfile, re, json, collections, io
MASKS = [
    (re.compile(r'\d+\.\d+\.\d+\.\d+(:\d+)?'), '<IP>'),
    (re.compile(r'(?:/[\w.\-+]+){2,}/?'), '<PATH>'),
    (re.compile(r'\bR\d\d-[\w:\-]+'), '<NODE>'),
    (re.compile(r'0x[0-9a-fA-F]+'), '<HEX>'),
    (re.compile(r'\b(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{6,}\b'), '<HEX>'),
    (re.compile(r'\d+'), '<N>'),
]
def mask(s):
    for rx, r in MASKS: s = rx.sub(r, s)
    s = re.sub(r'(<N>[\s,.:]*){2,}', '<N> ', s)
    return ' '.join(s.split())
g = {}
n = 0
with zipfile.ZipFile('data/BGL.zip') as z, z.open('BGL.log') as f:
    for line in io.TextIOWrapper(f, 'utf-8', 'replace'):
        p = line.rstrip('\n').split(' ', 9)
        if len(p) < 10: continue
        n += 1
        lab, typ, comp, lvl, msg = p[0], p[6], p[7], p[8], p[9]
        k = (comp, lvl, mask(msg))
        e = g.get(k)
        if e is None: e = g[k] = {'ex': msg[:400], 'labels': collections.Counter()}
        e['labels'][lab] += 1
rows = []
for (c, l, m), e in g.items():
    rows.append({'component': c, 'level': l, 'masked': m, 'example': e['ex'],
                 'count': sum(e['labels'].values()), 'labels': dict(e['labels'])})
json.dump(rows, open('data/templates.json', 'w'))
pos = [r for r in rows if any(k != '-' for k in r['labels'])]
mixed = [r for r in pos if '-' in r['labels']]
print('lines', n, 'templates', len(rows), 'alert', len(pos), 'mixed', len(mixed))
cats = collections.Counter()
for r in pos:
    cats[max((k for k in r['labels'] if k != '-'), key=r['labels'].get)] += 1
print(len(cats), 'categories', cats)
print(collections.Counter((r['level'], r in pos) for r in rows))
