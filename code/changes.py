"""Observed and predicted changes of the average expression of every new donor, all 2,000 genes:  python changes.py '["blood", "monocytes"]'

Reads the cells stored by the main runs.  One row per donor, time and predictor; a gene that is not among the 2,000 genes of a run is missing in its rows."""
import glob, json, os, sys
import numpy as np
import core

KEEP = ('observed', 'average shift', 'most similar donor', 'other donors', 'mixture', 'flow ot')


def main(dataset, name):
    pop = core.Population(dataset, name); place = {str(g): k for k, g in enumerate(pop.genes)}; stem = f'{dataset}_{name}'.replace(' ', '-'); rows, index = [], []
    for path in sorted(glob.glob(os.path.join(core.RESULTS, 'main', stem + '_donor_*.npz'))):
        f = np.load(path); load, centre, pick = f['load'], f['centre'], [place[str(g)] for g in f['genes']]; full = pop.expression(pick); keys = [k for k in f.files if '|' in k]; level, middle = {}, {}
        for d in {k.split('|')[0] for k in keys}:
            for i, day in enumerate(pop.days):
                if pop.has(d, i): level[d, day] = np.asarray(full[pop.rows[d, i]].mean(0)).ravel(); middle[d, day] = np.asarray(level[d, day] @ load) - centre @ load
        for k in keys:
            d, day, method = k.split('|'); day = int(day)
            if method not in KEEP: continue
            before = max(v for v in pop.days if (d, v) in level and v < day); v = np.full(len(pop.genes), np.nan, np.float32)
            v[pick] = level[d, day] - level[d, before] if method == 'observed' else load @ (f[k].mean(0) - middle[d, before]); rows.append(v); index.append((d, str(before), str(day), method))
    rows = np.array(rows); used = np.flatnonzero(np.isfinite(rows).any(0)); folder = os.path.join(core.RESULTS, 'changes'); os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, stem + '.npz'), genes=pop.genes[used].astype(str), index=np.array(index), change=rows[:, used].astype(np.float16)); print(dataset, name, len(index), 'rows', len(used), 'genes', flush=True)


if __name__ == '__main__': main(*json.loads(sys.argv[1]))
