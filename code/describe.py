"""What the data look like before any prediction: size of change, donor differences, marker genes, cell-state mix."""
import json, os, sys
import numpy as np, pandas as pd, torch
import core
from core import Population, space, energy, spread

MARKERS = {'wound__fibroblasts': ['COL1A1', 'COL3A1', 'POSTN', 'MMP1', 'MMP3', 'CXCL8', 'IL6', 'ACTA2', 'TNC', 'FN1', 'MT2A', 'APOD', 'CXCL12', 'IL24'],
           'wound__keratinocytes': ['KRT6A', 'KRT16', 'KRT17', 'KRT1', 'KRT10', 'MKI67', 'S100A8', 'MMP1'],
           'wound__myeloid': ['IL1B', 'CXCL8', 'CD163', 'SPP1', 'CD207', 'S100A8', 'APOE'], 'wound__lymphoid': ['CD69', 'GZMB', 'IFNG', 'IL7R', 'HSPA1A'],
           'cardiac__all cells': ['POU5F1', 'L1TD1', 'MIXL1', 'EOMES', 'MESP1', 'ISL1', 'HAND1', 'TNNT2', 'MYH6', 'MYL7', 'COL3A1', 'COL1A1', 'NKX2-5', 'TTN'],
           'blood__monocytes': ['ISG15', 'IFI44L', 'IFI6', 'IFITM3', 'WARS', 'GBP1', 'S100A8', 'HLA-DRA', 'FCGR3A', 'CXCL10'],
           'blood__T cells': ['ISG15', 'IFI44L', 'CCR7', 'GZMK', 'MKI67'], 'blood__NK cells': ['ISG15', 'IFI44L', 'GNLY', 'FCGR3A', 'XCL1'],
           'blood__B cells': ['ISG15', 'IFI44L', 'MS4A1', 'CD27', 'IGHM'],
           'endoderm__all cells': ['POU5F1', 'NANOG', 'SOX2', 'T', 'MIXL1', 'EOMES', 'LEFTY1', 'CER1', 'GATA6', 'SOX17', 'CXCR4', 'FOXA2']}
for name in ('naive', 'memory'): MARKERS['tcell__' + name] = ['CCR7', 'SELL', 'TCF7', 'IL7R', 'CD69', 'IL2RA', 'MYC', 'NME1', 'TNFRSF4', 'LTA', 'IL2', 'IFNG', 'CCL3', 'GZMB', 'MKI67', 'TOP2A', 'CCNB1', 'HLA-DRA', 'S100A4']
for name in ('monocytes', 'T cells', 'NK cells', 'B cells'): MARKERS['vaccine__' + name] = MARKERS['trial__' + name] = MARKERS['blood__' + name]
for name in ('ciliated cells', 'secretory cells', 'lymphocytes'): MARKERS['nose__' + name] = ['ISG15', 'IFI6', 'IFI44L', 'IFIT1', 'IFIT3', 'MX1', 'CXCL10', 'CXCL11', 'IFITM3', 'STAT1', 'S100A8', 'HLA-DRA', 'FOXJ1', 'MUC5AC', 'SCGB1A1', 'GZMB', 'MKI67']
MARKERS['nerve__all cells'] = ['MKI67', 'SOX2', 'FOXA2', 'LMX1A', 'OTX2', 'CORIN', 'STMN2', 'DCX', 'TH', 'NR4A2', 'SLC6A3', 'TPH2', 'GATA3', 'GFAP', 'S100B', 'TTR']


def main(dataset, name):
    pop = Population(dataset, name); s = space(pop, set(pop.rows)); z = s['z']; Z = lambda k: z[pop.rows[k]]
    own = {k: spread(Z(k)) for k in pop.rows}; rng = np.random.default_rng(0)
    change = [dict(donor=d, a=pop.days[i], b=pop.days[i + 1], energy=energy([Z((d, i))], Z((d, i + 1)), None, own[d, i + 1]))
              for d in pop.donors for i in range(len(pop.days) - 1) if pop.has(d, i) and pop.has(d, i + 1)]
    differ = [dict(day=pop.days[i], a=a, b=b, energy=energy([Z((a, i))], Z((b, i)), None, own[b, i]))
              for i in range(len(pop.days)) for n, a in enumerate(pop.donors) for b in pop.donors[n + 1:] if pop.has(a, i) and pop.has(b, i)]
    mean = {k: Z(k).mean(0) for k in pop.rows}; keep = []
    for i in range(len(pop.days) - 1):                             # does a donor's difference from the others last until the next sample?
        both = [d for d in pop.donors if pop.has(d, i) and pop.has(d, i + 1)]
        rest = lambda d, t: np.mean([mean[e, t] for e in both if e != d], 0)
        u, v = (np.array([mean[d, t] - rest(d, t) for d in both]) for t in (i, i + 1))
        size = lambda x: float(np.sqrt((x ** 2).sum() / len(both)))
        keep.append(dict(a=pop.days[i], b=pop.days[i + 1], donors=len(both), persistence=float((u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum())), before=size(u), after=size(v)))
    genes = [g for g in MARKERS.get(f'{dataset}__{name}', []) if g in set(pop.genes)]; at = [int(np.flatnonzero(pop.genes == g)[0]) for g in genes]
    level = [dict(donor=str(d), day=pop.days[int(t)], gene=g, level=float(pop.sums['one'][k, c] / pop.sums['n'][k]))
             for k, (d, t) in enumerate(zip(pop.sums['donor'], pop.sums['time'])) for g, c in zip(genes, at)]
    mix = pd.crosstab([pd.Series(pop.donor, name='donor'), pd.Series(pop.day, name='day')], pd.Series(pop.state, name='state')).stack().rename('cells').reset_index()
    show = np.sort(np.concatenate([rng.permutation(r)[:120] for r in pop.rows.values()]))
    folder = os.path.join(core.RESULTS, 'describe'); os.makedirs(folder, exist_ok=True); stem = os.path.join(folder, f'{dataset}_{name}'.replace(' ', '-'))
    json.dump(dict(dataset=dataset, population=name, days=pop.days, donors=pop.donors, explained=s['explained'],
                   cells={f'{d}|{pop.days[i]}': int(len(r)) for (d, i), r in pop.rows.items()}, change=change, differ=differ, persistence=keep,
                   level=level, mix=mix.astype({'day': int, 'cells': int}).to_dict('records')), open(stem + '.json', 'w'))
    np.savez_compressed(stem + '.npz', z=z[show][:, :6], donor=pop.donor[show], day=pop.day[show], state=pop.state[show])
    print(dataset, name, 'explained %.2f' % s['explained'], 'change %.2f' % np.mean([c['energy'] for c in change]),
          'donor difference %.2f' % np.mean([c['energy'] for c in differ]), 'persistence', [round(k['persistence'], 2) for k in keep], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1); main(*json.loads(sys.argv[1]))
