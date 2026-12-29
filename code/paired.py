"""How the paired-cells predictor for a new donor depends on the number of similar cells:  python paired.py '{"dataset": ..., "name": ..., "held": ...}'

Main version (run.py): the 15 most similar of 4,096 pairs drawn from the optimal transport plan.  A cell can be drawn
several times, so these 15 pairs come from only a few different cells.  Here the shift is averaged over 1 to 50
different cells instead; the shift of a training cell is the average over its partners in the plan."""
import json, os, sys
import numpy as np, ot, torch
from sklearn.neighbors import NearestNeighbors
import core
from core import Population, space, energy, spread, transport_pairs

COUNTS = (1, 3, 5, 15, 50)


def main(dataset, name, held):
    pop = Population(dataset, name); z = space(pop, {k for k in pop.rows if k[0] != held})['z']; Z = lambda d, i: z[pop.rows[d, i]]; out = []
    rng = np.random.default_rng([20261224, pop.donors.index(held)])
    for i in range(len(pop.days) - 1):
        if not (pop.has(held, i) and pop.has(held, i + 1)): continue
        src, tgt = Z(held, i), Z(held, i + 1); own = spread(tgt); both = [e for e in pop.donors if e != held and pop.has(e, i) and pop.has(e, i + 1)]
        shift = {k: 0 for k in COUNTS}; drawn, distinct = 0, []
        for e in both:
            a, b = Z(e, i), Z(e, i + 1)
            plan = ot.emd(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)), ot.dist(a.astype(float), b.astype(float)), numItermax=1_000_000)
            step = plan @ b / plan.sum(1, keepdims=True) - a; near = NearestNeighbors(n_neighbors=min(max(COUNTS), len(a)), algorithm='brute').fit(a).kneighbors(src, return_distance=False)
            for k in COUNTS: shift[k] = shift[k] + step[near[:, :k]].mean(1) / len(both)
            p, q = transport_pairs(a, b, 4096, rng); at = NearestNeighbors(n_neighbors=15, algorithm='brute').fit(a[p]).kneighbors(src, return_distance=False)
            distinct.append(np.mean([len(set(r)) for r in p[at]])); drawn = drawn + (b[q] - a[p])[at].mean(1) / len(both)
        out.append(dict(dataset=dataset, population=name, donor=held, source=pop.days[i], target=pop.days[i + 1], distinct=float(np.mean(distinct)), drawn=energy([src + drawn], tgt, None, own),
                        **{f'cells {k}': energy([src + shift[k]], tgt, None, own) for k in COUNTS}))
    folder = os.path.join(core.RESULTS, 'paired'); os.makedirs(folder, exist_ok=True)
    json.dump(out, open(os.path.join(folder, f'{dataset}_{name}_{held}.json'.replace(' ', '-')), 'w')); print('paired', dataset, name, held, len(out), 'steps', flush=True)


if __name__ == '__main__': torch.set_num_threads(1); main(**json.loads(sys.argv[1]))
