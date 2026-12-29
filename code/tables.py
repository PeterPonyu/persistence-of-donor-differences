"""All numbers and tables of the paper from the stored results:  python tables.py  ->  results/summary/numbers.json and results/summary/tables/*.csv

Donors are the unit.  Where donors were processed together in many batches (T cells, endoderm, nerve cells), every comparison is repeated with the batch as the unit."""
import glob, json, math, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import answers as A
import collect as C
import core

T = os.path.join(core.SUMMARY, 'tables'); N = {}
SCORES = ['energy', 'wasserstein', 'expression', 'composition']
BASE = dict(clock='even', width=256, steps=10000, n_pcs=30, sigma=0.0, lr=0.001)
OTHER = {'10 axes': dict(n_pcs=10), '50 axes': dict(n_pcs=50), 'days': dict(clock='days'), 'logarithm': dict(clock='log'), '64 units': dict(width=64), '512 units': dict(width=512),
         '3,000 steps': dict(steps=3000), 'learning rate 0.0003': dict(lr=0.0003), 'added noise 0.1': dict(sigma=0.1)}


def save(t, name): t.to_csv(os.path.join(T, name + '.csv'), index=False)


def batch_of(d):
    """Batch of every donor, only for the studies with many batches."""
    return {k: v for c in C.POPS[d] for k, v in C.batches(d, c)['batch'].items()} if d in C.MANY and C.batches(d, C.POPS[d][0]) else {}


LAB = {d: batch_of(d) for d in C.SETS}


def put(key, x, lab=None):
    """Store the summary of one logarithm per donor (and per batch) and return it as a table row."""
    x = x.replace([np.inf, -np.inf], np.nan).dropna(); s = C.summary(x); row = {}
    for a, b in (('donors', 'n'), ('ratio', 'ratio'), ('low', 'low'), ('high', 'high'), ('p', 'p'), ('wilcoxon', 'wilcoxon'), ('lower', 'lower_in')):
        if s.get(b) is not None: row[a] = s[b]
    if s['n'] <= 3: row.pop('p', 0); row.pop('wilcoxon', 0); row.pop('low', 0); row.pop('high', 0)          # three donors are shown one by one
    row['smallest'], row['largest'] = math.exp(x.min()), math.exp(x.max())
    if lab:
        q = C.summary(x.groupby([lab[k] for k in x.index]).mean())
        row.update({'batch.' + a: q[b] for a, b in (('donors', 'n'), ('ratio', 'ratio'), ('low', 'low'), ('high', 'high'), ('p', 'p'), ('lower', 'lower_in')) if b in q})
    N.update({f'{key}.{a}': b for a, b in row.items()}); return row


def compare(t, key, method, ref, score='energy'):
    g = t[t.method.isin([method, ref])].dropna(subset=[score]); d = t.dataset.iloc[0]
    if set(g.method) != {method, ref}: return None
    s = g.pivot_table(index=['population', 'donor', 'source', 'target'], columns='method', values=score).dropna().groupby(['population', 'donor']).sum()
    if score == 'composition': s = s[(s > 1e-9).all(axis=1)]                                           # NK cells have a single published state
    x = np.log(s[method] / s[ref]).groupby('donor').mean(); return x, put(key, x, LAB[d])


def comparisons(t):
    rows, donors, single = [], [], []
    for (d, task), g in t.groupby(['dataset', 'task']):
        ref = C.REF[task]; methods = [m for m in g.method.unique() if m != 'observed']
        for score in SCORES:
            for a, b in dict.fromkeys([(m, ref) for m in methods if m != ref] + [(C.MAIN, m) for m in methods if m not in (C.MAIN, ref)] + ([(m, 'mixture') for m in methods if m in C.OWN or m.startswith('mixture with')] + [(m, 'average shift') for m in C.TOOLS if m in methods] if task == 'donor' else [])):
                if score != 'energy' and a != C.MAIN and not (score == 'wasserstein' and a in C.TOOLS): continue
                r = compare(g, f'{d}.{task}.{score}.{a}/{b}', a, b, score)
                if r is None: continue
                rows.append(dict(dataset=d, task=task, score=score, method=a, reference=b, **r[1]))
                if score == 'energy' and a == C.MAIN and b == ref: donors += [dict(dataset=d, task=task, donor=k, ratio=math.exp(v), batch=LAB[d].get(k)) for k, v in r[0].items()]
        for c, u in g.groupby('population'):
            for a, b in ((C.MAIN, ref), ('mixture', ref)):
                r = compare(u, f'{d}.{c}.{task}.{a}/{b}', a, b)
                if r: single.append(dict(dataset=d, population=c, task=task, method=a, reference=b, **r[1]))
    A = pd.DataFrame(rows); save(A, 'all_comparisons'); save(pd.DataFrame(donors), 'by_donor'); save(pd.DataFrame(single), 'by_population')
    M = A[(A.method == C.MAIN) & (A.score == 'energy') & (A.reference == A.task.map(C.REF))].copy()
    for sets in (C.FOUND[1:], C.TESTED, C.PROSPECTIVE):                                                # three families of tests, in the order in which the data were analysed; no test with three donors
        k = M.dataset.isin(sets); w = M['batch.p'].where(M['batch.p'].notna(), M.p)
        if k.any(): M.loc[k, 'holm'], M.loc[k, 'batch.holm'] = C.holm(M.p[k].to_numpy(float)), C.holm(w[k].to_numpy(float))
    save(M, 'main_comparisons')
    for r in M.to_dict('records'): N.update({f"main.{r['dataset']}.{r['task']}.{a}": b for a, b in r.items() if a not in ('dataset', 'task', 'score', 'method', 'reference') and pd.notna(b)})


def steps(t):
    s = C.steps(t); s['over'] = s.persistence - s.even; rows = []
    for d in C.SETS:
        for c in C.POPS[d]:
            J = C.described(d, c)
            if J is None: continue
            ch = pd.DataFrame(J['change']).groupby(['a', 'b']).energy.mean(); di = pd.DataFrame(J['differ']).groupby('day').energy.mean()
            rows += [dict(dataset=d, population=c, source=a, target=b, change=v, differ=di[b]) for (a, b), v in ch.items()]
    s = s.merge(pd.DataFrame(rows), on=['dataset', 'population', 'source', 'target'], how='left'); own = s.over > 0
    for m in [m for m in C.OWN if m in s]:
        g = s.dropna(subset=[m]); better = g[m] < 1; lasts = g.over > 0
        for key, k in (('all', g.dataset.isin(C.SETS)), ('found', g.dataset.isin(C.FOUND)), ('tested', g.dataset.isin(C.TESTED)), ('prospective', g.dataset.isin(C.PROSPECTIVE)), *((d, g.dataset == d) for d in C.SETS)):
            if k.any(): N.update({f'rule.{m}.{key}.{a}': int(v) for a, v in dict(n=k.sum(), right=(k & (better == lasts)).sum(), above=(k & lasts).sum(), above_better=(k & lasts & better).sum(), below=(k & ~lasts).sum(), below_worse=(k & ~lasts & ~better).sum()).items()})
            far = g.over.abs() >= .1
            for w, z in (('near', k & ~far), ('far', k & far)): N.update({f'rule.{m}.{key}.{w}.n': int(z.sum()), f'rule.{m}.{key}.{w}.right': int((z & (better == lasts)).sum())})      # closer to break-even than 0.1 or not
            if k.sum() > 4: N[f'rule.{m}.{key}.rho'] = float(spearmanr(g.over[k], g[m][k])[0])
    N.update({f'below.{m}': N[f'rule.{m}.all.below'] - N[f'rule.{m}.all.below_worse'] for m in C.OWN if m in s}); N['below.tools'] = max(N.get('below.' + m, 0) for m in C.TOOLS)      # steps below break-even in which own cells were better after all
    s['right'] = own == (s[C.MAIN] < 1); save(s, 'by_step')
    for d, g in s.groupby('dataset'): N.update({f'steps.{d}.change': float(g.change.mean()), f'steps.{d}.differ': float(g.differ.mean()), f'steps.{d}.persistence': float(g.persistence.mean())})
    for r in s.to_dict('records'): k = f"steps.{r['dataset']}.{r['population']}.{r['source']}-{r['target']}"; N.update({k + '.error': r[C.MAIN], k + '.persistence': r['persistence'], k + '.even': r['even']})


def checks():
    k = C.check(); k['right'] = (k.expected < 1) == (k.seen < 1); k['choose'] = np.where(k.expected < 1, k['shift'], k.others); k['pick'] = np.where(k.expected < 1, k.flow, k.others); save(k, 'check'); v = {}
    for d, g in k.groupby('dataset'):
        N.update({f'check.{d}.n': len(g), f'check.{d}.right': int(g.right.sum()), f'check.{d}.share': float(g.right.mean())}); s = g.groupby(['population', 'donor'])[['others', 'shift', 'flow', 'choose', 'pick', 'mixture', 'mixed']].sum()
        v[d] = {m: math.exp(np.log(s[m] / s.others).groupby('donor').mean().mean()) for m in s}
    v = pd.DataFrame(v).T; over = v.div(v.min(axis=1), axis=0); save(v.rename_axis('dataset').reset_index(), 'strategies')
    for m in v: N[f'strategy.{m}.worst'] = float(over[m].max()); N.update({f'strategy.{m}.{d}': float(v[m][d]) for d in v.index})
    more = v.mixture / v[['others', 'shift']].min(axis=1) - 1; N['mixture.excess'] = float(more.max()); N['mixture.both'] = int((more < 0).sum()); N.update({f'mixture.{d}.excess': float(x) for d, x in more.items()})
    grid, E, keep = C.mixing(); save(keep, 'mixture_shares')
    for d, g in keep.groupby('dataset'): N[f'mixture.{d}.share'] = float(g.weight.mean())


def far_ahead():
    f = C.ahead(); f = f[f.method.isin(['other donors', 'average shift', C.MAIN, 'mixture: average shift'])]; s = f.groupby(['dataset', 'population', 'source', 'target', 'method']).energy.sum().unstack(); r = s.div(s['other donors'], axis=0).drop(columns='other donors')
    r['share of own cells'] = f.groupby(['dataset', 'population', 'source', 'target']).weight.mean(); save(r.reset_index(), 'further_ahead')


def without_network():
    """Hidden time: the better of the average shift and the mix of neighbors against the best of all predictors, largest excess over the data sets."""
    out = []
    for d in C.SETS: v = {k.split('.energy.')[1].split('/')[0]: x for k, x in N.items() if k.startswith(f'{d}.time.energy.') and k.endswith('/average shift.ratio')} | {'average shift': 1.}; out.append(min(1., v['mix of neighbours']) / min(v.values()) - 1); N[f'simple.time.{d}'] = out[-1]
    N['simple.time.excess'] = max(out)


def gaps(t):
    g = pd.concat([t[t.task == 'time'], C.records('gap')]); rows = []
    for (d, n), u in g.groupby(['dataset', 'gap']):
        u = u.assign(target=u.target.astype(str) + '|' + u.held.astype(str))
        for m in ('mix of neighbours', 'paired interpolation', C.MAIN): rows.append(dict(dataset=d, hidden=n, method=m, reference='average shift', **put(f'gap.{d}.{n}.{m}', C.ratios(u, m, 'average shift')[0], LAB[d])))
    save(pd.DataFrame(rows), 'longer_gaps')


def total(t, by):
    """Error of every donor added over its samples."""
    return t.groupby([*by, 'method', 'donor']).energy.sum()


def donor_number(t):
    """Heart cells: 1 to 18 training donors, and the formula for the other donors (equation 2)."""
    q = pd.concat([C.records('curve', keys=('dataset', 'population', 'task', 'held', 'train_donors', 'subset')), t[(t.dataset == 'cardiac') & (t.task == 'donor')].assign(train_donors=18, subset=0)])
    q = q.groupby(['train_donors', 'method', 'donor', 'target']).energy.mean().reset_index(); save(q, 'donor_number'); s = total(q, ['train_donors'])
    for n in sorted(q.train_donors.unique()):
        for m in ('other donors', C.MAIN, 'mixture', 'average shift'): N[f'curve.{n}.{m}'] = float(s[n, m].mean())
        for m in (C.MAIN, 'mixture'): put(f'curve.{n}.{m}/other donors', np.log(s[n, m] / s[n, 'other donors']))
    rows = []
    for r in C.load('main'):
        if r['task'] != 'donor': continue
        for p in r['pools']:
            B = np.array(p['between']); K = len(B); inner = np.diag(B); pair = float((2 * B - inner[:, None] - inner[None])[~np.eye(K, dtype=bool)].mean()) if K > 1 else np.nan
            for h, x in p['targets'].items(): rows.append(dict(dataset=r['dataset'], population=r['population'], donor=h, target=p['day'], donors=K, one=float((2 * np.array(x['cross']) - inner - x['own']).mean()), pair=pair))
    f = pd.DataFrame(rows); seen = set(map(tuple, t[(t.task == 'donor')][['dataset', 'population', 'donor', 'target']].to_numpy())); f = f[[k in seen for k in zip(f.dataset, f.population, f.donor, f.target)]]; f['all'] = f.one - (f.donors - 1) / (2 * f.donors) * f.pair; save(f, 'averaging')
    c = f[f.dataset == 'cardiac']
    for k in (1, 4, 18): N[f'formula.{k}'] = float((c.one - (np.minimum(k, c.donors) - 1) / (2 * np.minimum(k, c.donors)) * c.pair).groupby(c.donor).sum().mean())
    N['formula.limit'] = float((c.one - c.pair / 2).groupby(c.donor).sum().mean()); e = t[(t.task == 'donor') & (t.method == 'other donors')].merge(f, on=['dataset', 'population', 'donor', 'target']); e = e[~e.dataset.isin(C.MANY)]
    print('formula against the exact score of the other donors: largest difference', float((e.energy - e['all']).abs().max()))


def donors_and_cells():
    """Naive T cells: number of training donors and of cells per sample."""
    q = C.records('size', keys=('dataset', 'population', 'task', 'held', 'train_donors', 'cells_per_sample')); q['donors'] = np.where(q.train_donors <= 64, q.train_donors, 999); s = total(q, ['donors', 'cells_per_sample']); rows = []
    for n in sorted(q.donors.unique()):
        for c in sorted(q.cells_per_sample.unique()):
            for m in (C.MAIN, 'mixture'): rows.append(dict(training_donors='all' if n == 999 else n, cells=c, method=m, reference='other donors', error=math.exp(np.log(s[n, c, m]).mean()), **put(f'size.{n}.{c}.{m}', np.log(s[n, c, m] / s[n, c, 'other donors']), LAB['tcell'])))
    x = np.log(s[4, 400, C.MAIN] / s[4, 400, 'other donors']) - np.log(s[999, 400, C.MAIN] / s[999, 400, 'other donors']); put('size.few against all', x, LAB['tcell'])
    r = pd.DataFrame(rows); save(r, 'donors_and_cells'); v = r[r.method == 'mixture'].ratio; N['size.mixture.lowest'], N['size.mixture.highest'] = float(v.min()), float(v.max()); N['gain.low'], N['gain.high'] = 1 - float(v.max()), 1 - float(v.min())


def same_batch(t):
    """Donors of the same batch as a prediction: beside the main analysis, and with networks that were trained on them."""
    rows = []; main = t[t.task == 'donor']
    for d in ('cardiac', 'vaccine', *C.MANY):
        if C.batches(d, C.POPS[d][0]) is None: continue
        q = pd.concat([C.with_batch(C.batches(d, c), main).assign(population=c) for c in C.POPS[d]]); b = [C.batches(d, c)['between'] for c in C.POPS[d]]; v = [x['share'] for y in b for x in y]
        N[f'batches.{d}.low'], N[f'batches.{d}.high'], N[f'batches.{d}.chance'] = min(v), max(v), float(np.mean([x['chance'] for y in b for x in y])); N[f'batches.{d}.mean'] = float(np.mean(v))
        for m, word in (('flow ot', 'flow'), ('average shift', 'shift'), ('near_shift', 'near'), ('half', 'half'), ('other donors', 'others')):
            s = q.dropna(subset=[m, 'same']).groupby(['population', 'donor'])[[m, 'same']].sum(); rows.append(dict(dataset=d, training='main analysis', method={'near_shift': 'batch shift', 'half': 'half batch shift, half batch mates'}.get(m, m), reference='batch mates', **put(f'same.{d}.{word}', np.log(s[m] / s.same).groupby('donor').mean(), LAB[d])))
    w = C.records('within'); save(w.drop(columns=['gap', 'weight'], errors='ignore'), 'same_batch_errors'); done = [d for d in C.MANY if (w.dataset == d).any()]
    for d in done:
        g = w[w.dataset == d]
        for m in sorted(set(g.method) - {'batch mates', 'observed'}): rows.append(dict(dataset=d, training='with batch mates', method=m, reference='batch mates', **put(f'within.{d}.{m}/batch mates', C.ratios(g, m, 'batch mates')[0], LAB[d])))
        for a, b in (('flow ot+batch', 'flow ot'), ('flow ot+donor', 'flow ot'), ('flow ot', 'other donors'), ('batch mates', 'other donors'), ('half flow ot+batch, half batch mates', 'half batch shift, half batch mates')):
            rows.append(dict(dataset=d, training='with batch mates', method=a, reference=b, **put(f'within.{d}.{a}/{b}', C.ratios(g, a, b)[0], LAB[d])))
    for sets in (C.TESTED, C.PROSPECTIVE):                                                                # two families of tests, as in the main comparisons
        tests = [f'within.{d}.{m}/batch mates.batch' for d in done if d in sets for m in ('flow ot', 'flow ot+batch')]
        if tests: N.update({k + '.holm': float(p) for k, p in zip(tests, C.holm(np.array([N[k + '.p'] for k in tests])))})
    right = n = 0; inside = []
    for d in done:
        for c in C.POPS[d]:
            for k in C.batches(d, c)['persistence']:
                p = w[(w.dataset == d) & (w.population == c) & (w.source == k['a']) & (w.target == k['b'])].pivot_table(index='donor', columns='method', values='energy')[['flow ot+batch', 'batch mates']].dropna().sum(); n += 1
                even, ratio = k['before'] / (2 * k['after']), p['flow ot+batch'] / p['batch mates']; good = (k['persistence'] > even) == (ratio < 1); right += good
                inside.append(dict(dataset=d, population=c, source=k['a'], target=k['b'], donors=k['donors'], persistence=k['persistence'], even=even, ratio=ratio, right=good))
    N['within.steps'], N['within.steps.right'] = n, int(right); tested = [r['right'] for r in inside if r['dataset'] in C.TESTED]; N['within.steps.tested'], N['within.steps.tested.right'] = len(tested), int(sum(tested)); save(pd.DataFrame(rows), 'same_batch'); save(pd.DataFrame(inside), 'steps_within_batches')
    save(pd.DataFrame([dict(dataset=d, population=c, **k) for d in ('cardiac', 'vaccine', *C.MANY) for c in C.POPS[d] if C.batches(d, c) for k in C.batches(d, c)['between']]), 'between_batches')


def repeated(t):
    """Other settings, the second network, and the analyses without some genes or volunteers."""
    q = C.records('settings', keys=('dataset', 'population', 'task', 'held', 'gap', *BASE)); rows = []
    whole = lambda g, d: set(g.population) == set(C.POPS[d])
    for name, change in OTHER.items():
        g = q[np.logical_and.reduce([q[a] == b for a, b in {**BASE, **change}.items()])]
        for (d, task), u in g.groupby(['dataset', 'task']):
            if whole(u, d): rows.append(dict(analysis=name, dataset=d, task=task, method=C.MAIN, reference=C.REF[task], **compare(u, f'settings.{d}.{task}.{name}', C.MAIN, C.REF[task])[1]))
    for name, tag in (('without sex, HLA and receptor genes', 'control'), ('without two volunteers', 'without')):
        for (d, task), u in C.records(tag).groupby(['dataset', 'task']): rows.append(dict(analysis=name, dataset=d, task=task, method=C.MAIN, reference=C.REF[task], **compare(u, f'{tag}.{d}.{task}', C.MAIN, C.REF[task])[1]))
    S = pd.DataFrame(rows); save(S, 'settings')
    for (d, task), g in S[S.analysis.isin(list(OTHER))].groupby(['dataset', 'task']): N[f'settings.{d}.{task}.lowest'], N[f'settings.{d}.{task}.highest'] = float(g.ratio.min()), float(g.ratio.max())
    p = C.records('population'); save(p.drop(columns=['gap', 'weight'], errors='ignore'), 'second_network_errors'); both = pd.concat([t, p[p.method.isin(['flow population', 'mixture with flow population'])]]); rows = []
    for (d, task), u in both.groupby(['dataset', 'task']):
        for m in [m for m in u.method.unique() if m not in ('observed', 'flow population', 'mixture with flow population')]: rows.append(dict(dataset=d, task=task, method='flow population', reference=m, **compare(u, f'second.{d}.{task}.{m}', 'flow population', m)[1]))
    save(pd.DataFrame(rows), 'second_network')


def small():
    """Training donors, simulated donors, paired cells, calibration, cell states of the heart cells, genes."""
    rows = [dict(dataset=r['dataset'], task=r['task'], donor=x['donor'], population=r['population'], held=r['held'], source=x['source'], target=x['target'], method=x['method'], energy=x['energy']) for tag in ('main', 'population') for r in C.load(tag) for x in r['fits']]
    f = pd.DataFrame(rows).groupby(['dataset', 'task', 'population', 'held', 'donor', 'source', 'target', 'method']).energy.mean().unstack().groupby(['dataset', 'task']).sum(); f = f.div(f['no change'], axis=0).drop(columns='no change'); save(f.reset_index(), 'training_fit')
    N.update({f'fit.{d}.{k}.{m}': float(v) for (d, k), r in f.iterrows() for m, v in r.items()})
    v = pd.DataFrame([dict(task=r['task'], knob=r['knob'], seed=r['seed'], method=m, energy=np.mean([x[m] for x in r['records']])) for r in C.load('simulation') for m in r['records'][0]]); save(v, 'simulation'); N.update({f'sim.{a}.{b:g}.{c}': float(x) for (a, b, c), x in v.groupby(['task', 'knob', 'method']).energy.mean().items()})
    c = C.records('calibration', keys=('dataset', 'population', 'task', 'held', 'width', 'steps', 'lr', 'sigma')); rows = []
    for (task, *k), g in c.groupby(['task', 'width', 'steps', 'lr', 'sigma']): rows.append(dict(task=task, width=k[0], steps=k[1], lr=k[2], sigma=k[3], **put(f'calibration.{task}.' + '.'.join(f'{x:g}' for x in k), C.ratios(g, C.MAIN, C.REF[task])[0])))
    save(pd.DataFrame(rows), 'calibration'); r = pd.DataFrame(rows)
    for task, g in r.groupby('task'): N[f'calibration.{task}.lowest'], N[f'calibration.{task}.highest'] = float(g.ratio.min()), float(g.ratio.max())
    q = pd.DataFrame([x for g in C.load('paired') for x in g]); t = C.records('main'); t = t[(t.task == 'donor') & (t.method == C.MAIN)][['dataset', 'population', 'donor', 'source', 'target', 'energy']].rename(columns={'energy': 'flow'}); q = q.merge(t, on=['dataset', 'population', 'donor', 'source', 'target']); rows = []
    N['paired.distinct.low'], N['paired.distinct.high'] = float(q.distinct.min()), float(q.distinct.max())
    for d, g in q.groupby('dataset'):
        s = g.groupby(['population', 'donor'])[['flow'] + [k for k in g if k.startswith('cells ')]].sum()
        for k in s.columns[1:]: rows.append(dict(cells=int(k[6:]), dataset=d, method=C.MAIN, reference='paired cells', **put(f'paired.{d}.{k[6:]}', np.log(s.flow / s[k]).groupby('donor').mean())))
    save(pd.DataFrame(rows), 'paired_cells'); rows = []
    for r in C.load('main'):
        if r['dataset'] == 'cardiac' and r['task'] == 'donor': rows += [dict(donor=x['donor'], target=x['target'], method=x['method'], **dict(zip(r['states'], x['mix'])), **{'gene ' + g: v for g, v in zip(r['markers'], x['markers'])}) for x in r['records']]
    h = pd.DataFrame(rows).groupby(['donor', 'target', 'method']).mean(); save(h.reset_index(), 'heart_states_and_genes')
    for s in ('CM', 'CF'):
        o = h[s].unstack().xs(15, level='target'); N[f'state.{s}.low'], N[f'state.{s}.high'] = float(o.observed.min()), float(o.observed.max())
        for m in o: N[f'state.{s}.{m}.off'] = float((o[m] - o.observed).abs().mean())
    t = C.records('main'); t = t[t.task == 'donor'].dropna(subset=['genes']); g = t.groupby(['dataset', 'method', 'population', 'donor']).genes.mean().groupby(['dataset', 'method', 'donor']).mean().groupby(['dataset', 'method']).mean(); N.update({f'genes.{d}.{m}': float(v) for (d, m), v in g.items()})
    t = C.records('main'); t = t[(t.task == 'donor') & ~t.population.isin(['NK cells', 'ciliated cells'])]; g = t.groupby(['dataset', 'method', 'donor', 'population']).composition.mean().groupby(['dataset', 'method', 'donor']).mean().groupby(['dataset', 'method']).mean(); N.update({f'wrong.{d}.{m}': float(v) for (d, m), v in g.items() if np.isfinite(v)})      # Figure 6f
    rows = []
    for d in C.SETS:
        q = [C.lasting(d, c) for c in C.POPS[d]]
        if None in q: continue
        for c, r in zip(C.POPS[d], q):
            whole = sum(np.sum(v) for v in r['groups'].values())
            for k, l in zip(r['persistence'], r['without']['fixed']): assert (k['a'], k['b']) == (l['a'], l['b']); rows.append(dict(dataset=d, population=c, source=k['a'], target=k['b'], donors=k['donors'], persistence=k['persistence'], without=l['persistence'], **{'share ' + g: float(np.sum(v) / whole) for g, v in r['groups'].items()}))
        N[f'lasting.{d}.all'] = float(np.mean([k['persistence'] for r in q for k in r['persistence']])); N[f'lasting.{d}.fixed'] = float(np.mean([k['persistence'] for r in q for k in r['without']['fixed']]))
    save(pd.DataFrame(rows), 'lasting_differences')
    F = json.load(open(os.path.join(core.SUMMARY, 'facts.json'))); N.update({f'facts.{d}.{k}': v for d, r in F.items() for k, v in r.items() if isinstance(v, int)})


def answers():
    """Cell states and genes of new donors (Figure 6): nerve cells, interferon response in the nose, vaccine response of monocytes."""
    way = ['observed', 'flow ot', 'mixture', 'average shift', 'other donors']; rows = []
    for d, day, s in (('nerve', 52, 'DA'),):
        M, names = A.mixes(d, day, way); who = [k for m, k in M if m == 'observed']
        if not who: continue
        rows += [dict(line=k, day=day, method=m, **dict(zip(names, M[m, k]))) for m in way for k in who]; at = names.index(s); seen = np.array([M['observed', k][at] for k in who]); N[f'state.{s}.low'], N[f'state.{s}.high'], N[f'state.{s}.n'] = float(seen.min()), float(seen.max()), len(who)
        for m in way[1:]: v = np.array([M[m, k][at] for k in who]); N[f'state.{s}.{m}.off'], N[f'state.{s}.{m}.r'] = float(np.abs(v - seen).mean()), float(np.corrcoef(v, seen)[0, 1])
        save(pd.DataFrame(rows), 'neuron_states')
    Q, rows = A.rise('nose', 'ciliated-cells'), []
    if Q:
        for m in way:
            if m in Q: rows += [dict(volunteer=d, course=next(k for k, v in A.COURSE.items() if d in v), day=t, method=m, change=x) for t, r in Q[m].iterrows() for d, x in r.items() if np.isfinite(x)]
        q = pd.DataFrame(rows); save(q, 'interferon_nose'); w = q.pivot_table(index=['volunteer', 'course', 'day'], columns='method', values='change')
        for m in way[1:]: N[f'interferon.{m}.r'] = float(np.corrcoef(w[m], w.observed)[0, 1])
        z = w.xs(5, level='day') > .5; N['interferon.rise'] = int(z.observed.sum()); N.update({f'interferon.{m}.{a}': int(v.sum()) for m in way[1:] for a, v in (('called', z[m]), ('hit', z[m] & z.observed))})      # volunteers with a strong rise from day 3 to day 5, and those for whom it was predicted
    found = A.vaccine()
    if found: save(pd.DataFrame([dict(dataset=d, volunteer=v, method=m, **{g: r['change'][m][i, list(r['genes']).index(g)] for g in found[1]}) for d, r in found[0].items() for m in way if m in r['change'] for i, v in enumerate(r['who'])]), 'vaccine_genes')


def main():
    os.makedirs(T, exist_ok=True); t = C.everything(); save(t.drop(columns=['gap']), 'errors_by_sample'); comparisons(t); steps(t); t = C.records('main')
    without_network(); checks(); far_ahead(); gaps(t); donor_number(t); donors_and_cells(); same_batch(t); repeated(t); small(); answers()
    out = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in N.items()}; json.dump(out, open(os.path.join(core.SUMMARY, 'numbers.json'), 'w'), indent=0); print(len(out), 'numbers')


if __name__ == '__main__': main()
