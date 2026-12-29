"""Positive control: simulated donors for whom we know how much the starting cells reveal about the target.

Hidden donor.  Every donor has its own mixture of four cell states, and every state moves in its own direction.
`redrawn` is the share of a donor's mixture that is drawn anew before the second sample: 0 means that the
starting cells determine the target mixture, 1 means that they say nothing about it.

Hidden time.  Three sampling times, the middle one is hidden.  `specific` is the share of the movement that
differs between cell states: 0 means that all cells move together, 1 that every state goes its own way.
"""
import json, os, sys, time
import numpy as np, torch
import core
from core import energy, spread, train_fields, move, transport_pairs

DIM, STATES, CELLS, TRAIN, TEST = 30, 4, 500, 10, 20


def world(rng):
    scale = 3 / np.sqrt(np.arange(1, DIM + 1))                                  # leading axes vary most, as in real data
    return rng.normal(size=(STATES, DIM)) * scale, rng.normal(size=(STATES, DIM)) * scale


def cells(rng, mix, centres, n=CELLS):
    s = rng.choice(STATES, n, p=mix); return centres[s] + rng.normal(size=(n, DIM)), s


def donor_task(redrawn, seed, steps, width):
    rng = np.random.default_rng([1, seed]); centres, shift = world(rng); a, b = [], []
    for _ in range(TRAIN + TEST):
        first, new = rng.dirichlet(np.ones(STATES)), rng.dirichlet(np.ones(STATES))
        a.append(cells(rng, first, centres)[0]); y, s = cells(rng, (1 - redrawn) * first + redrawn * new, centres); b.append(y + shift[s])
    a, b = [np.float32(v) for v in a], [np.float32(v) for v in b]
    fit = train_fields(a[:TRAIN], b[:TRAIN], [(0., 1.)] * TRAIN, [v.mean(0) for v in a[:TRAIN]], ('ot',), (0,), width, steps, seed=seed)
    mean_shift = np.mean([q.mean(0) - p.mean(0) for p, q in zip(a[:TRAIN], b[:TRAIN])], 0); out = []
    for d in range(TRAIN, TRAIN + TEST):
        s = spread(b[d]); out.append({'no change': energy([a[d]], b[d], None, s), 'average shift': energy([a[d] + mean_shift], b[d], None, s),
                                      'other donors': energy(b[:TRAIN], b[d], None, s), 'flow ot': energy([move(fit, a[d], a[d].mean(0), 0., 1.)[0]], b[d], None, s)})
    return out


def time_task(specific, seed, steps, width):
    rng = np.random.default_rng([2, seed]); centres, shift = world(rng); shift = specific * shift + (1 - specific) * shift.mean(0)
    v = [[], [], []]
    for _ in range(TRAIN):
        mix = rng.dirichlet(np.ones(STATES))
        for i in range(3): x, s = cells(rng, mix, centres); v[i].append(np.float32(x + i / 2 * shift[s]))
    fit = train_fields(v[0], v[2], [(0., 1.)] * TRAIN, [x.mean(0) for x in v[0]], ('ot',), (0,), width, steps, seed=seed); out = []
    for a, m, b in zip(*v):
        s = spread(m); p, q = transport_pairs(a, b, 4 * len(a), rng)
        out.append({'no change': energy([a], m, None, s), 'average shift': energy([a + (b.mean(0) - a.mean(0)) / 2], m, None, s),
                    'mix of neighbours': energy([a, b], m, None, s), 'paired interpolation': energy([(a[p] + b[q]) / 2], m, None, s),
                    'flow ot': energy([move(fit, a, a.mean(0), 0., .5)[0]], m, None, s)})
    return out


if __name__ == '__main__':
    torch.set_num_threads(1); j = json.loads(sys.argv[1]); t = time.time()
    r = {'donor': donor_task, 'time': time_task}[j['task']](j['knob'], j['seed'], j.get('steps', 10000), j.get('width', 256))
    folder = os.path.join(core.RESULTS, 'simulation'); os.makedirs(folder, exist_ok=True)
    json.dump(dict(j, records=r), open(os.path.join(folder, f"{j['task']}_{j['knob']}_{j['seed']}.json"), 'w'))
    print('simulation', j['task'], j['knob'], j['seed'], round(time.time() - t, 1), 's', {k: round(float(np.mean([x[k] for x in r])), 3) for k in r[0]}, flush=True)
