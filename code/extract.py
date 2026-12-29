"""Cut the cells of a few donors out of a large result file, first ten axes only, and the predicted and observed changes of average expression, for the example panels of the figures.

python extract.py main cardiac_all-cells_time_7 NA18499,NA18858   ->  results/examples/cardiac_all-cells_time_7.npz"""
import os, sys
import numpy as np
import core

if __name__ == '__main__':
    tag, stem, who = sys.argv[1], sys.argv[2], sys.argv[3].split(','); f = np.load(os.path.join(core.RESULTS, tag, stem + '.npz')); out = {}
    dataset, name, task = stem.split('_')[:3]; pop = core.Population(dataset, name.replace('-', ' ')); load, centre = f['load'], f['centre']; pick = [int(np.flatnonzero(pop.genes == g)[0]) for g in f['genes']]; full = pop.expression(pick)
    level = {}; middle = {}
    for d in who:
        for i, day in enumerate(pop.days):
            if pop.has(d, i): r = pop.rows[d, i]; z = np.asarray(full[r] @ load) - centre @ load; out[f'{d}|{day}|sample'] = z[:, :10].astype(np.float32); level[d, day] = np.asarray(full[r].mean(0)).ravel(); middle[d, day] = z.mean(0)      # the observed samples on the same axes
    for k in f.files:
        if '|' not in k or k.split('|')[0] not in who: continue
        d, day, method = k.split('|'); day = int(day); out[k] = f[k][:, :10].astype(np.float32); before = [v for v in pop.days if (d, v) in level and v < day][-1]
        step = level[d, day] - level[d, before] if method == 'observed' else load @ (f[k].mean(0) - middle[d, before]); out['change|' + k] = step.astype(np.float32)
    folder = os.path.join(core.RESULTS, 'examples'); os.makedirs(folder, exist_ok=True); np.savez_compressed(os.path.join(folder, stem + '.npz'), genes=f['genes'], **out); print(stem, len(out), 'groups')
