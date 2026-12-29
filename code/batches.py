"""Do donors also differ when they were processed in the same batch?  No network is trained:  python batches.py '["endoderm", "all cells"]'

1. Persistence of donor differences as in describe.py, but every donor is compared with the other donors of its own batch only.
2. The other donors of the same batch as a prediction for a new donor, on the axes of the main analysis (run.py, tag main), and the new donor's own cells moved by the average shift
   of all training donors (as in the main analysis) or of the donors of the same batch; and the distance between the two, which gives the error of every mixture."""
import json, os, sys
import numpy as np, torch
import core
from core import Population, space, energy, spread


def labels(dataset):
    """Batch of every donor (written by prepare.py)."""
    path = lambda word: os.path.join(core.WORK, f'{dataset}__{word}.json')
    return json.load(open(path('batches'))) if os.path.exists(path('batches')) else json.load(open(path('groups')))['batch']


def between(pop, mean, batch):
    """Part of the differences between donors that lies between batches at every time, and the part expected by chance."""
    out = []
    for i, day in enumerate(pop.days):
        who = [d for d in pop.donors if pop.has(d, i)]; x = np.array([mean[d, i] for d in who]); b = np.array([batch[d] for d in who]); x = x - x.mean(0); middle = np.array([x[b == v].mean(0) for v in b])
        out.append(dict(day=day, donors=len(who), batches=len(set(b)), share=float((middle ** 2).sum() / (x ** 2).sum()), chance=(len(set(b)) - 1) / (len(who) - 1)))
    return out


def persistence(pop, mean, batch):
    out = []
    for i in range(len(pop.days) - 1):
        both = [d for d in pop.donors if pop.has(d, i) and pop.has(d, i + 1)]; peers = {d: [e for e in both if e != d and batch[e] == batch[d]] for d in both}; who = [d for d in both if peers[d]]
        if len(who) < 2: continue
        u, v = (np.array([mean[d, t] - np.mean([mean[e, t] for e in peers[d]], 0) for d in who]) for t in (i, i + 1)); size = lambda x: float(np.sqrt((x ** 2).sum() / len(x)))
        out.append(dict(a=pop.days[i], b=pop.days[i + 1], donors=len(who), persistence=float((u * v).sum() / np.sqrt((u ** 2).sum() * (v ** 2).sum())), before=size(u), after=size(v)))
    return out


def errors(pop, batch, hidden):
    """Errors for the hidden donors; the axes come from the other donors, as in run.py."""
    z = space(pop, {k for k in pop.rows if k[0] not in hidden})['z']; Z = lambda d, i: z[pop.rows[d, i]]; out = []; middle = {k: z[r].mean(0) for k, r in pop.rows.items()}
    for h in hidden:
        for i in range(len(pop.days) - 1):
            j = i + 1; peers = [e for e in pop.donors if e != h and batch[e] == batch[h] and pop.has(e, j)]; train = [e for e in pop.donors if e not in hidden and pop.has(e, i) and pop.has(e, j)]
            if not (pop.has(h, i) and pop.has(h, j) and peers and train): continue
            tgt, src = Z(h, j), Z(h, i); own = spread(tgt); shift = lambda who: np.mean([middle[e, j] - middle[e, i] for e in who], 0); near = [e for e in peers if pop.has(e, i)]
            pool = [Z(e, j) for e in peers]; one = dict(donor=h, source=pop.days[i], target=pop.days[j], peers=len(peers), same=energy(pool, tgt, None, own), shift=energy([src + shift(train)], tgt, None, own))
            if near: moved = src + shift(near); one.update(near_shift=energy([moved], tgt, None, own), apart=energy(pool, moved, None, spread(src)))      # with share w of own cells the error is w near_shift + (1 - w) same - w (1 - w) apart
            out.append(one)
    return out


def main(dataset, name):
    from lists import folds
    pop = Population(dataset, name); batch = labels(dataset); s = space(pop, set(pop.rows)); mean = {k: s['z'][r].mean(0).astype(float) for k, r in pop.rows.items()}; records = []
    for f in folds((dataset,), ('donor',)):
        if f['name'] == name: records += errors(pop, batch, [h for h in ([f['held']] if isinstance(f['held'], str) else f['held']) if h in pop.donors])
    folder = os.path.join(core.RESULTS, 'batches'); os.makedirs(folder, exist_ok=True)
    json.dump(dict(dataset=dataset, population=name, batch={d: batch[d] for d in pop.donors}, between=between(pop, mean, batch), persistence=persistence(pop, mean, batch), records=records), open(os.path.join(folder, f'{dataset}_{name}'.replace(' ', '-') + '.json'), 'w'), indent=1)
    print(dataset, name, len(records), 'steps of new donors', [round(p['persistence'], 2) for p in persistence(pop, mean, batch)], flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1); main(*json.loads(sys.argv[1]))
