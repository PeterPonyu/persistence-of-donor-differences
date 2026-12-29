"""What the overview figures show of one population: cells on the common axes, the flow learned from all samples, marker genes, distances between samples.

python atlas.py '["cardiac", "all cells"]'      (no prediction is scored here, so no sample is hidden)"""
import json, os, sys, time
import numpy as np, torch
import core
from core import Population, space, energy, spread, train_fields, move
from describe import MARKERS
from run import clock


def main(dataset, name, show=300, limit=45000):
    t = time.time(); pop = Population(dataset, name); s = space(pop, set(pop.rows)); z = s['z']; rng = np.random.default_rng([5, len(pop.donor)]); at = clock(pop, 'even')
    keys = sorted(pop.rows); n = min(show, max(40, limit // len(keys))); pick = {k: np.sort(rng.permutation(pop.rows[k])[:n]) for k in keys}; rows = np.concatenate([pick[k] for k in keys])
    donors = sorted({d for d, _ in keys}); some = donors if len(donors) <= 40 else sorted(rng.permutation(donors)[:40].tolist())        # 40 donors are enough to draw the flow
    pairs = [(d, a, b) for d in some for a, b in zip(*(lambda v: (v, v[1:]))([i for i in range(len(pop.days)) if pop.has(d, i)]))]
    fit = train_fields([z[pop.rows[d, a]] for d, a, _ in pairs], [z[pop.rows[d, b]] for d, _, b in pairs], [(at[a], at[b]) for _, a, b in pairs], [z[pop.rows[d, a]].mean(0) for d, a, _ in pairs], ('ot',), (0,), 256, 10000, seed=7)
    x = torch.tensor(z[rows] / fit['scale'], dtype=torch.float32)[None]; when = torch.tensor(np.minimum(at[pop.time[rows]], at[-1]), dtype=torch.float32)[None, :, None]
    with torch.no_grad(): speed = fit['net'](x, when, torch.zeros_like(x))[0].numpy() * fit['scale']                                     # direction and speed at every shown cell, at its own time
    first = np.concatenate([pick[k][:12] for k in keys if k[1] == 0]); first = np.sort(rng.permutation(first)[:240]); path = [z[first]]; steps = np.linspace(0, 1, 61)
    for a, b in zip(steps, steps[1:]): path.append(move(fit, path[-1], z[first].mean(0), float(a), float(b), 2)[0])
    genes = [g for g in MARKERS[f'{dataset}__{name}'] if g in set(pop.genes)]; index = [int(np.flatnonzero(pop.genes == g)[0]) for g in genes]; level = np.asarray(pop.expression(index)[rows].todense(), np.float32)
    small = {k: z[v[:150]] for k, v in pick.items()}; own = {k: spread(v) for k, v in small.items()}; D = np.zeros((len(keys), len(keys)), np.float32)
    many = len(keys) > 260
    for i, a in enumerate(keys):
        for j, b in enumerate(keys[:i]):
            D[i, j] = D[j, i] = 2 * spread(small[a][:60 if many else 150], small[b][:60 if many else 150]) - own[a] - own[b]
    out = os.path.join(core.RESULTS, 'atlas'); os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f'{dataset}_{name}'.replace(' ', '-') + '.npz'), z=z[rows].astype(np.float32), v=speed.astype(np.float32), donor=pop.donor[rows], day=pop.day[rows], state=pop.state[rows], path=np.array(path, np.float32),
                        genes=np.array(genes), level=level, sample_donor=np.array([k[0] for k in keys]), sample_day=np.array([pop.days[k[1]] for k in keys]), distance=D, days=np.array(pop.days), explained=s['explained'])
    print(dataset, name, len(rows), 'cells', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1); main(*json.loads(sys.argv[1]))
