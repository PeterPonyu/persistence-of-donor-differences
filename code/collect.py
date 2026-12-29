"""Read the result files into tables and compute the statistics of the paper.

One row of `records` is one prediction for one target sample.  The donor is the unit: a donor's errors are summed over the
target samples, two predictors are compared by the ratio, and logarithms of ratios are averaged over cell populations and then over donors."""
import glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats
import core
from lists import CELLS as POPS

SETS = ['wound', 'cardiac', 'tcell', 'endoderm', 'blood', 'vaccine', 'nose', 'trial', 'nerve']
FOUND, TESTED, PROSPECTIVE = ['wound', 'cardiac', 'blood'], ['tcell', 'endoderm', 'vaccine'], ['nose', 'trial', 'nerve']      # where the rule of persistence was found, tested, and tested with expectations that were fixed first
MANY = ['tcell', 'endoderm', 'nerve']                                                                     # many batches: every comparison is repeated with the batch as the unit
NAME = {'wound': 'Wounds', 'cardiac': 'Heart cells', 'tcell': 'T cells', 'endoderm': 'Endoderm', 'blood': 'Blood 1', 'vaccine': 'Blood 2', 'nose': 'Nose', 'trial': 'Blood 3', 'nerve': 'Nerve cells'}
REF = {'time': 'average shift', 'donor': 'other donors'}; MAIN = 'flow ot'
_read = {}


def files(tag): return sorted(glob.glob(os.path.join(core.RESULTS, tag, '*.json')))


def load(tag):
    """All result files of one kind of run."""
    if tag not in _read: _read[tag] = [json.load(open(f)) for f in files(tag)]
    return _read[tag]


def records(tag, keys=('dataset', 'population', 'task', 'held', 'gap')):
    """Predictions; flows are averaged over their random starts."""
    out = []
    for r in load(tag):
        t = pd.DataFrame([{k: v for k, v in x.items() if k not in ('mix', 'markers')} for x in r['records']])
        for k in keys: t[k] = r.get(k, 1 if k == 'gap' else None)
        out.append(t)
    if not out: return pd.DataFrame(columns=['dataset', 'population', 'task', 'held', 'gap', 'donor', 'source', 'target', 'method', 'energy'])
    t = pd.concat(out, ignore_index=True); score = [c for c in ('energy', 'wasserstein', 'expression', 'composition', 'genes', 'weight') if c in t]
    if 'genes' in t: t['genes'] = t['genes'].astype(float)
    return t.groupby([*keys, 'donor', 'source', 'target', 'method'], sort=True, dropna=False)[score].mean().reset_index()


TOOLS = {'moscot': 'moscot', 'scnode': 'scNODE', 'mioflow': 'MIOFlow', 'prescient': 'PRESCIENT'}


def tools():
    """Predictions of the published tools (published.py) in the form of records(); the simple predictors that were repeated as a check are left out.
    A tool counts for a question and data set once it has run on all of its tests."""
    key = ['dataset', 'population', 'task', 'held']; tests = lambda t: {k: set(g.itertuples(index=False, name=None)) for k, g in t[key].drop_duplicates().groupby(key[:3:2])}; whole = tests(records('main')); out = []
    for k in TOOLS:
        if files('published/' + k):
            t = records('published/' + k); done = [d for d, x in tests(t).items() if x >= whole[d]]; out.append(t[[d in done for d in zip(t.dataset, t.task)]])
    t = pd.concat(out, ignore_index=True); return t[t.method.str.contains('|'.join(TOOLS))]


def everything():
    """The main analysis, the second kind of network and the published tools, one row per prediction."""
    p = records('population'); return pd.concat([records('main'), p[p.method.isin(['flow population', 'mixture with flow population'])], tools()], ignore_index=True)


def ahead(tag='main'):
    """Predictions for every later sample of a new donor: errors of own-cell predictions, of the other donors, and of their mixture."""
    out = []
    for r in load(tag):
        for b in r.get('ahead', []):
            w, base = b['weight'], dict(dataset=r['dataset'], population=r['population'], donor=b['donor'], source=b['source'], target=b['target'], weight=b['weight'])
            out.append(dict(base, method='other donors', seed=-1, energy=b['others']))
            for p in b['parts']:
                out.append(dict(base, method=p['method'], seed=p['seed'], energy=p['energy'])); out.append(dict(base, method='mixture: ' + p['method'], seed=p['seed'], energy=w * p['energy'] + (1 - w) * b['others'] - w * (1 - w) * p['far']))
    t = pd.DataFrame(out); return t.groupby(['dataset', 'population', 'donor', 'source', 'target', 'method'])[['energy', 'weight']].mean().reset_index()


def ratios(t, method, ref, score='energy'):
    """Logarithm of the error ratio for every donor (mean over the cell populations) and for every donor and population."""
    p = t[t.method.isin([method, ref])].pivot_table(index=['population', 'donor', 'target'] + (['source'] if 'source' in t else []), columns='method', values=score).dropna()
    s = p.groupby(['population', 'donor']).sum(); one = np.log(s[method] / s[ref]); return one.groupby('donor').mean(), one


def summary(x):
    """Mean ratio with its 95% interval and the tests over donors."""
    x = np.asarray(x, float); n = len(x); m = x.mean(); out = dict(n=n, ratio=math.exp(m), lower_in=int((x < 0).sum()))
    if n > 2:
        h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / math.sqrt(n); out.update(low=math.exp(m - h), high=math.exp(m + h), p=float(stats.ttest_1samp(x, 0).pvalue), wilcoxon=float(stats.wilcoxon(x).pvalue) if n > 4 else None)
    return out


def holm(p):
    """Holm's correction."""
    o = np.argsort(p); m = len(p); q = np.maximum.accumulate([(m - i) * p[k] for i, k in enumerate(o)]); out = np.empty(m); out[o] = np.minimum(q, 1); return out


def described(dataset, population):
    p = os.path.join(core.RESULTS, 'describe', f'{dataset}_{population}'.replace(' ', '-') + '.json'); return json.load(open(p)) if os.path.exists(p) else None


def lasting(dataset, population):
    """Places of the donors on the main axes of their differences, and the part of every gene in the lasting differences (lasting.py)."""
    p = os.path.join(core.RESULTS, 'lasting', f'{dataset}_{population}'.replace(' ', '-') + '.json'); return json.load(open(p)) if os.path.exists(p) else None


def batches(dataset, population):
    """Donors that were processed together (batches.py)."""
    p = os.path.join(core.RESULTS, 'batches', f'{dataset}_{population}'.replace(' ', '-') + '.json'); return json.load(open(p)) if os.path.exists(p) else None


def with_batch(r, t):
    """One row per new donor and step: errors of the main analysis next to those of the donors of the same batch, and of half own cells and half cells of these donors."""
    g = t[(t.dataset == r['dataset']) & (t.population == r['population'])].groupby(['donor', 'source', 'target', 'method']).energy.mean().unstack().reset_index(); m = pd.DataFrame(r['records']).merge(g, on=['donor', 'source', 'target'])
    return m.assign(half=.5 * m.near_shift + .5 * m.same - .25 * m.apart)


OWN = ['no change', 'average shift', 'paired shift', 'linear map', MAIN, 'flow population', 'scnode', 'mioflow', 'prescient']      # predictors that start from the donor's own cells


def steps(t):
    """One row per population and step between samples: how long donor differences last, the break-even value, and the error of the predictors that start from the donor's own cells, relative to the other donors."""
    t = t[t.task == 'donor']; out = []
    for d in SETS:
        for c in POPS[d]:
            q = described(d, c); g = t[(t.dataset == d) & (t.population == c)]
            if q is None or not len(g): continue
            for k in q['persistence']:
                p = g[(g.source == k['a']) & (g.target == k['b'])].pivot_table(index='donor', columns='method', values='energy'); r = {}
                for m in OWN:
                    if m in p: v = p[[m, 'other donors']].dropna(); r[m] = float(v[m].sum() / v['other donors'].sum())
                if len(p): out.append(dict(dataset=d, population=c, source=k['a'], target=k['b'], donors=len(p), persistence=k['persistence'], even=k['before'] / (2 * k['after']), **r))
    return pd.DataFrame(out)


def check(tag='main', method=MAIN):
    """One row per new donor and step: what the training donors, each hidden in turn, say about the better predictor, without a network, and what then happened."""
    out = []
    for r in load(tag):
        if r['task'] != 'donor' or 'checks' not in r: continue
        tests = {(c['source'], c['target']): np.array(list(c['donors'].values())) for c in r['checks'] if len(c['donors'])}; e = {}
        for x in r['records']: e.setdefault((x['donor'], x['source'], x['target']), {}).setdefault(x['method'], []).append(x['energy'])
        for (donor, a, b), m in e.items():
            if (a, b) not in tests or method not in m: continue
            c = tests[a, b]; own, others = np.mean(m[method]), np.mean(m['other donors']); say = float(c[:, 0].sum() / c[:, 1].sum())
            out.append(dict(dataset=r['dataset'], population=r['population'], donor=donor, source=a, target=b, expected=say, seen=float(own / others), flow=float(own), others=float(others), shift=float(np.mean(m['average shift'])),
                            mixture=float(np.mean(m['mixture'])) if 'mixture' in m else np.nan, mixed=float(np.mean(m['mixture with ' + method])) if 'mixture with ' + method in m else np.nan))
    return pd.DataFrame(out)


def mixing(tag='main', method='average shift', grid=np.linspace(0, 1, 101)):
    """Error of the mixture for every share of own cells, next step only: one row per population, donor and target, one column per share; and the share that was learned."""
    rows, keep = [], []
    for r in load(tag):
        last = {}
        for b in r.get('ahead', []):
            if (b['donor'], b['target']) not in last or b['source'] > last[b['donor'], b['target']]['source']: last[b['donor'], b['target']] = b
        for b in last.values():
            p = [x for x in b['parts'] if x['method'] == method]
            if p: a, f = np.mean([x['energy'] for x in p]), np.mean([x['far'] for x in p]); rows.append(grid * a + (1 - grid) * b['others'] - grid * (1 - grid) * f); keep.append(dict(dataset=r['dataset'], population=r['population'], donor=b['donor'], source=b['source'], target=b['target'], weight=b['weight']))
    return grid, np.array(rows), pd.DataFrame(keep)


if __name__ == '__main__':
    t = records('main'); print(t.groupby(['dataset', 'task']).held.nunique())
    for (d, k), g in t.groupby(['dataset', 'task']):
        x, _ = ratios(g, MAIN, REF[k]); print(d, k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in summary(x).items()})
        for m in sorted(set(g.method) - {'observed', REF[k]}):
            y, _ = ratios(g, m, REF[k]); s = summary(y); print('     %-28s / %s %.2f (%.2f-%.2f) n=%d' % (m, REF[k], s['ratio'], s.get('low', 0), s.get('high', 0), s['n']))
