"""Experiment 2: which kind of alert? Flat list vs tree vs keywords vs generative, plus missing-category test."""
import json, re, collections, os, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import run
T = {
 'job_connection': ('The connection between a running job and the control system broke', {
   'APPREAD': ('stream_unreadable', 'control stream could not be read, no further cause given'),
   'APPRES': ('stream_reset', 'the other end reset the control stream'),
   'APPSEV': ('stream_severed', 'the link carrying the control stream was cut'),
   'APPTO': ('stream_timeout', 'control stream gave no answer in time')}),
 'job_start': ('A job could not be set up or started', {
   'APPALLOC': ('start_out_of_memory', 'setup failed because memory could not be reserved'),
   'APPBUSY': ('start_device_busy', 'setup failed because a device or resource was in use'),
   'APPCHILD': ('start_no_child_process', 'setup failed because an expected child process did not exist'),
   'APPOUT': ('start_io_error', 'setup failed on a file input or output error'),
   'APPUNAV': ('start_resource_unavailable', 'setup failed because a resource was briefly not available')}),
 'processor_memory': ('Fault in a processor, cache, memory chip or address translation', {
   'KERNDTLB': ('data_tlb', 'address translation fault on a data access'),
   'KERNTLBE': ('instruction_tlb', 'address translation fault on an instruction fetch'),
   'KERNSTOR': ('data_storage_interrupt', 'illegal or protected memory access by a program'),
   'KERNPROG': ('program_interrupt', 'illegal or trapped instruction in a program'),
   'KERNFLOAT': ('floating_point', 'floating point unit could not be used'),
   'KERNMC': ('machine_check', 'processor machine check: hardware detected parity, cache or bus fault'),
   'KERNBIT': ('memory_bit_steering', 'spare memory bit could not be switched in'),
   'MMCS': ('cache_internal', 'internal error in a cache level, not reported as a machine check')}),
 'network': ('Fault in the links or packets between nodes', {
   'APPTORUS': ('torus_uncorrectable', 'uncorrectable fault on the torus network'),
   'KERNREC': ('tree_bad_packet', 'wrong or out of range packet received on the tree network'),
   'KERNEXT': ('tree_no_target', 'tree network packet arrived that nobody was waiting for'),
   'KERNNOETH': ('ethernet_down', 'ethernet has no link'),
   'LINKBLL': ('port_clear_failed', 'a switch port could not be cleared'),
   'LINKDISC': ('port_disconnected', 'a switch port is not connected'),
   'LINKIAP': ('link_training_receive', 'receiving side of link training (initial alignment) failed'),
   'LINKPAP': ('link_parity_alignment', 'parity alignment of a link failed')}),
 'runtime_stopped': ('The node kernel or runtime itself stopped', {
   'KERNTERM': ('kernel_terminated', 'kernel ended itself and gave a reason code'),
   'KERNRTSA': ('runtime_assertion', 'internal consistency check in the runtime failed'),
   'KERNRTSP': ('runtime_panic', 'runtime system panicked and stopped'),
   'KERNPAN': ('kernel_panic', 'operating system kernel panicked'),
   'KERNMICRO': ('boot_loader', 'first stage boot loader failed its check')}),
 'file_system': ('A file system could not be mounted', {
   'KERNMNT': ('mount_failed', 'a file system mount failed, type not named'),
   'KERNMNTF': ('lustre_mount_failed', 'a Lustre file system mount failed')}),
 'power': ('Power was lost or a power part failed', {
   'KERNPOW': ('power_off', 'a node or card was powered off'),
   'KERNSERV': ('power_good_lost', 'power good signal dropped and service may be needed'),
   'MONPOW': ('power_module', 'a power supply module is missing or faulty')}),
 'control_software': ('A management or monitoring program failed, not the compute node', {
   'KERNCON': ('hardware_link_timeout', 'control program lost contact with hardware after a timeout'),
   'KERNSOCK': ('hardware_link_closed', 'control program found its socket to hardware closed'),
   'MASABNORM': ('server_crashed', 'a management server was killed by a signal'),
   'MASNORM': ('server_exited', 'a management server exited by itself with a code'),
   'MONILL': ('monitor_bad_state', 'monitor program hit an illegal state'),
   'MONNULL': ('monitor_null_pointer', 'monitor program hit a null pointer while saving data')})}
LEAF = {tag: (s, d, a) for a, (_, kids) in T.items() for tag, (s, d) in kids.items()}
AREA = {s: a for s, d, a in LEAF.values()}; DESC = {s: d for s, d, a in LEAF.values()}
NONE = 'none_of_these'
ND = 'the fault does not match any of the other options'
data = [r for r in json.load(open('data/testset.json')) if r['y']]
for r in data: r['leaf'], _, r['area'] = LEAF[r['tag']]
CTX = 'This is an alert line from the system log of a BlueGene/L supercomputer. '
def opts(skip=None, area=None): return {**{s: DESC[s] for s in DESC if s != skip and (area is None or AREA[s] == area)}, NONE: ND}
def ch(q, c): return {'type': 'choice', 'instructions': CTX + q, 'criteria': c}
def jev(r, skip=None):
    q = {'flat': ch('Which fault does it report?', opts(skip)), 'area': ch('Which area is the fault in?', {**{a: v[0] for a, v in T.items()}, NONE: ND})}
    for a in T: q['in_' + a] = ch(f'Assume the fault is in this area: {T[a][0]}. Which fault does it report?', opts(skip, a))
    d, t = run.post('/systemone', {'model': 'typesafe/jev-1.13', 'state': r['text'], 'questions': q})
    return {'s': 'jev', 'id': r['id'], 'skip': bool(skip), 'a': {k: v['probabilities'] for k, v in d['answers'].items()} if 'answers' in d else None, 't': t, 'cost': (d.get('usage') or {}).get('cost'), 'fail': d.get('fail')}
def gen(s, r, skip=None):
    mid, rs = run.GEN[s]; o = opts(skip)
    sysm = CTX + 'Which fault does it report? Options:\n' + '\n'.join(f'- {k}: {v}' for k, v in o.items()) + '\nReply with JSON only: {"choice": "option", "p": x} where x is your probability from 0.00 to 1.00 that the choice is right.'
    d, t = run.post('/chat/completions', {'model': mid, 'reasoning': rs, 'max_tokens': 3000, 'messages': [{'role': 'system', 'content': sysm}, {'role': 'user', 'content': r['text']}]})
    x = ((d.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
    c = re.search(r'"choice"\s*:\s*"([^"]+)"', x); p = re.search(r'"p"\s*:\s*([01](?:\.\d+)?)', x)
    return {'s': s, 'id': r['id'], 'skip': bool(skip), 'a': {'flat': {c.group(1): float(p.group(1)) if p else .5}} if c else None, 't': t, 'cost': (d.get('usage') or {}).get('cost'), 'fail': d.get('fail')}
P = 'data/tree_answers.jsonl'
if not os.path.exists(P):
    with open(P, 'w') as f:
        for s in ('jev', 'haiku-5.5', 'gpt-6-luna-think'):
            for miss in (False, True):
                with ThreadPoolExecutor(8) as ex: A = list(ex.map(lambda r: (jev(r, r['leaf'] if miss else None) if s == 'jev' else gen(s, r, r['leaf'] if miss else None)), data))
                for a in A: f.write(json.dumps(a) + '\n')
                print(s, 'missing' if miss else 'full', 'bad', sum(a['a'] is None for a in A), 'cost', round(sum(a['cost'] or 0 for a in A), 4), 'p50', round(float(np.median([a['t'] for a in A])), 2), flush=True)
ans = {(a['s'], a['skip'], a['id']): a['a'] for a in map(json.loads, open(P))}
stem = lambda s: {w[:5] for w in re.findall(r'[a-z]{3,}', s.lower().replace('_', ' '))}
def kw(r, vocab):
    df = collections.Counter(w for v in vocab.values() for w in v); m = stem(r['masked'])
    sc = {k: sum(math.log(1 + len(vocab) / df[w]) for w in v & m) / math.sqrt(len(v)) for k, v in vocab.items()}
    b = max(sc, key=sc.get); return b if sc[b] > 0 else NONE
base = {s: stem(s + ' ' + d) for s, d in DESC.items()}
def kwl(r):
    v = {k: set(x) for k, x in base.items()}
    for o in data:
        if o['id'] != r['id']: v[o['leaf']] |= stem(o['masked'])
    return kw(r, v)
top = lambda d: max(d, key=d.get)
def flat(s, r, sk=False): a = ans[(s, sk, r['id'])]; return (top(a['flat']), max(a['flat'].values())) if a else (NONE, 0)
def tree(r, sk=False):
    a = ans[('jev', sk, r['id'])]; A = top(a['area']); pa = a['area'][A]
    if A == NONE: return NONE, pa, NONE, pa
    L = top(a['in_' + A]); return L, pa * a['in_' + A][L], A, pa
pred = {'keywords from descriptions': [kw(r, base) for r in data], 'keywords + other labelled lines': [kwl(r) for r in data],
        'jev flat': [flat('jev', r)[0] for r in data], 'jev tree': [tree(r)[0] for r in data],
        'haiku flat': [flat('haiku-5.5', r)[0] for r in data], 'luna reasoning flat': [flat('gpt-6-luna-think', r)[0] for r in data]}
tags = sorted({r['tag'] for r in data}); ix = {t: [i for i, r in enumerate(data) if r['tag'] == t] for t in tags}; rng = np.random.default_rng(0)
BS = [rng.choice(len(tags), len(tags)) for _ in range(2000)]
mac = {}
print(f'\n{"system":34} lines right  per-category (95%)      area right')
for n, p in pred.items():
    ok = np.array([x == r['leaf'] for x, r in zip(p, data)]); ar = np.array([AREA.get(x) == r['area'] for x, r in zip(p, data)])
    mac[n] = np.array([ok[ix[t]].mean() for t in tags]); b = [mac[n][j].mean() for j in BS]
    print(f'{n:34} {100*ok.mean():5.0f}%      {100*mac[n].mean():3.0f}% ({100*np.percentile(b,2.5):.0f}-{100*np.percentile(b,97.5):.0f})           {100*ar.mean():3.0f}%')
for a, b in (('jev flat', 'jev tree'), ('jev flat', 'haiku flat'), ('jev flat', 'luna reasoning flat'), ('jev flat', 'keywords + other labelled lines')):
    d = [(mac[a] - mac[b])[j].mean() for j in BS]; print(f'  {a} minus {b}: {100*(mac[a]-mac[b]).mean():+.0f} points [{100*np.percentile(d,2.5):+.0f}, {100*np.percentile(d,97.5):+.0f}]')
l1 = [top(ans[('jev', False, r['id'])]['area']) for r in data]
roll = []
for r in data:
    c = collections.Counter()
    for k, v in ans[('jev', False, r['id'])]['flat'].items(): c[AREA.get(k, NONE)] += v
    roll.append(top(c))
print('area: asked directly', round(100 * np.mean([x == r['area'] for x, r in zip(l1, data)])), '% | added up from flat leaves', round(100 * np.mean([x == r['area'] for x, r in zip(roll, data)])), '%')
print('\nstop at the deepest level with path >= 0.5')
for sk in (False, True):
    c = collections.Counter()
    for r in data:
        L, p, A, pa = tree(r, sk)
        c['exact' if p >= .5 and L == r['leaf'] else 'WRONG leaf' if p >= .5 and L != NONE else 'right area only' if pa >= .5 and A == r['area'] else 'wrong area' if pa >= .5 and A != NONE else 'no answer'] += 1
    print('  ', 'correct leaf removed' if sk else 'all leaves present', dict(c))
print('\ncorrect leaf removed: what the flat question answers')
for s in ('jev', 'haiku-5.5', 'gpt-6-luna-think'):
    x = [flat(s, r, True) for r in data]; w = [p for k, p in x if k != NONE]
    print(f'   {s:18} says none {100*np.mean([k == NONE for k, _ in x]):3.0f}%   wrong with p>=0.8 {100*np.mean([k != NONE and p >= .8 for k, p in x]):3.0f}%')
for s in ('jev', 'haiku-5.5', 'gpt-6-luna-think'):
    x = [(flat(s, r)[1], flat(s, r)[0] == r['leaf']) for r in data]; hi = [o for p, o in x if p >= .8]; lo = [o for p, o in x if p < .8]
    print(f'   {s:18} p>=0.8: {len(hi)} lines, {100*np.mean(hi or [0]):.0f}% right | p<0.8: {len(lo)} lines, {100*np.mean(lo or [0]):.0f}% right')
print('\njev flat mistakes'); [print(f'   {max(ans[("jev",False,r["id"])]["flat"].values()):.2f} {r["leaf"]} -> {x} | {r["masked"][:70]}') for x, r in zip(pred['jev flat'], data) if x != r['leaf']]
