"""What the predictions say about cell states and genes of a new donor: the values of Figure 6, used by the figure and by tables.py."""
import os
import numpy as np, pandas as pd
import collect as C
import core

INTERFERON = ['ISG15', 'IFI6', 'IFI44L', 'IFIT1', 'IFIT3', 'MX1']
COURSE = {'sustained': [f'V{k:02d}' for k in range(1, 7)], 'transient': [f'V{k:02d}' for k in range(7, 10)], 'abortive': [f'V{k:02d}' for k in range(10, 17)]}      # as published
VACCINE = (('blood', 22), ('vaccine', 4))                                 # the sample a day after the second dose


def mixes(dataset, day, methods):
    """Shares of the cell states of every donor at one time: {(predictor, donor): shares} (mean over the random starts) and the names of the states."""
    out, names = {}, []
    for r in C.load('main'):
        if r['task'] != 'donor' or r['dataset'] != dataset: continue
        for m in methods:
            rows = [x for x in r['records'] if x['method'] == m and x['target'] == day and x.get('gap', 1) == 1]
            for d in sorted({x['donor'] for x in rows}): out[m, d] = np.mean([x['mix'] for x in rows if x['donor'] == d], 0)
        names = r['states']
    return out, names


def changes(dataset, name):
    """Stored changes of all genes since the sample before (changes.py): genes, table of rows, values; None if they are not there."""
    p = os.path.join(core.RESULTS, 'changes', f'{dataset}_{name}.npz')
    if not os.path.exists(p): return None
    f = np.load(p); return f['genes'], pd.DataFrame(f['index'], columns=['donor', 'before', 'day', 'method']), f['change']


def rise(dataset, name, genes=INTERFERON):
    """Mean change of a group of genes since the sample before: {predictor: table of days and donors}."""
    f = changes(dataset, name)
    if f is None: return None
    i = f[1].assign(rise=np.nanmean(f[2][:, [k for k, g in enumerate(f[0]) if g in genes]].astype(float), 1), day=f[1].day.astype(int)); return {m: g.pivot_table(index='day', columns='donor', values='rise') for m, g in i.groupby('method')}


def response(dataset, name, day):
    """Observed and predicted change of every gene at one time: genes, donors, {predictor: donor x gene}."""
    f = changes(dataset, name)
    if f is None: return None
    i = f[1][f[1].day == str(day)]; who = sorted(set(i.donor))
    return dict(genes=f[0], who=who, change={m: f[2][g.assign(row=g.index).set_index('donor').row.loc[who].to_numpy()].astype(float) for m, g in i.groupby('method')})


def vaccine(up=8, down=3):
    """Monocytes a day after the second dose: the responses in both studies and the genes that change most, in the same direction, in both."""
    R = {d: response(d, 'monocytes', day) for d, day in VACCINE}
    if not all(R.values()): return None
    mean = {d: pd.Series(np.nanmean(r['change']['observed'], 0), r['genes'])[np.isfinite(r['change']['observed']).all(0)] for d, r in R.items()}; both = pd.DataFrame({d: v / v.abs().max() for d, v in mean.items()}).dropna()
    rank = both.mean(axis=1)[np.sign(both).abs().sum(axis=1) == 2].sort_values(); return R, [*rank.index[::-1][:up], *rank.index[:down][::-1]]
