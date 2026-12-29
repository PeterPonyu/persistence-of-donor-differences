"""Which genes keep donors apart from one sample to the next:  python lasting.py '["wound", "fibroblasts"]'

The persistence of donor differences (describe.py) is a sum over donors of products of two vectors: the donor's difference from the
others before and after a step.  On the axes of the study it is also a sum over the 2,000 genes, so every gene has its part in it.
The persistence is calculated again without the genes that differ between people for good, and without the 100 genes with the largest parts."""
import json, os, sys
import numpy as np, torch
import core
from core import Population, space, FIXED


def steps(pop, z):
    """For every step the donors seen before and after, and their differences from the mean of the others at both times."""
    mean = {k: z[r].mean(0).astype(float) for k, r in pop.rows.items()}; out = []
    for i in range(len(pop.days) - 1):
        both = [d for d in pop.donors if pop.has(d, i) and pop.has(d, i + 1)]; n = len(both)
        if n > 1: out.append((i, both, *((x - x.mean(0)) * n / (n - 1) for x in (np.array([mean[d, t] for d in both]) for t in (i, i + 1)))))
    return out, mean


def persistence(pop, found):
    size = lambda x: float(np.sqrt((x ** 2).sum() / len(x)))
    return [dict(a=pop.days[i], b=pop.days[i + 1], donors=len(who), persistence=float((u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum())), before=size(u), after=size(v)) for i, who, u, v in found]


def main(dataset, name):
    pop = Population(dataset, name); s = space(pop, set(pop.rows)); found, mean = steps(pop, s['z']); genes = pop.genes[s['pick']].astype(str)
    part = np.array([((u @ s['load'].T) * (v @ s['load'].T)).sum(0) / len(who) for _, who, u, v in found])               # step x gene; the sum over genes is the numerator of the persistence
    size = np.array([[(x ** 2).sum() / len(x) for x in (u, v)] for _, _, u, v in found]); weigh = part / np.sqrt(size.prod(1))[:, None]; total = weigh.mean(0); order = np.argsort(-total)
    group = np.array([next((k for k in FIXED if FIXED[k].match(g)), 'other') for g in genes])
    off = {}                                                                                                                # positions of the donors on the main axes of their differences
    for t in range(len(pop.days)):
        who = [d for d in pop.donors if pop.has(d, t)]; m = np.array([mean[d, t] for d in who]); off.update({(d, t): v for d, v in zip(who, m - m.mean(0))})
    _, var, axes = np.linalg.svd(np.array(list(off.values())), full_matrices=False)
    again = {}
    for word, drop in (('fixed', list(FIXED)), ('fixed and top 100', list(FIXED) + genes[order][[k == 'other' for k in group[order]]][:100].tolist())):
        z = space(pop, set(pop.rows), drop=drop)['z']; again[word] = persistence(pop, steps(pop, z)[0])
    out = dict(dataset=dataset, population=name, days=pop.days, donors=pop.donors, persistence=persistence(pop, found), without=again, groups={k: [round(float(v), 5) for v in weigh[:, group == k].sum(1)] for k in (*FIXED, 'other')},
               genes=[dict(gene=genes[g], group=group[g], part=round(float(total[g]), 6)) for g in order[:300]], cumulative=[round(float(v), 5) for v in np.cumsum(total[order])],
               axes=(var[:4] ** 2 / (var ** 2).sum()).round(4).tolist(), places=[dict(donor=d, day=pop.days[t], at=np.round(axes[:4] @ v, 4).tolist()) for (d, t), v in off.items()])
    folder = os.path.join(core.RESULTS, 'lasting'); os.makedirs(folder, exist_ok=True); json.dump(out, open(os.path.join(folder, f'{dataset}_{name}'.replace(' ', '-') + '.json'), 'w'))
    show = lambda p: [round(k['persistence'], 2) for k in p]; print(dataset, name, 'persistence', show(out['persistence']), 'without', {k: show(v) for k, v in again.items()}, 'genes', [g['gene'] for g in out['genes'][:12]], flush=True)


if __name__ == '__main__': torch.set_num_threads(1); main(*json.loads(sys.argv[1]))
