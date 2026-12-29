"""Log-normalise the counts of one population and store them gene by gene, with per-sample sums,
so that a fold reads only the genes it needs:  python store.py wound__fibroblasts      (the largest population needs about 10 GB of memory)"""
import os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
import core

base = os.path.join(core.WORK, sys.argv[1]); f = np.load(base + '__counts.npz'); t = pd.read_csv(base + '__cells.csv.gz'); start, gap, value, genes = (f[k] for k in ('start', 'gap', 'value', 'genes')); n, G = len(t), len(genes); B = max(1, int(1e7 * n / len(gap)))      # B cells per block, about ten million entries
days = sorted(int(v) for v in set(t.day)); key = list(zip(t.donor.astype(str), np.searchsorted(days, t.day).tolist())); names = sorted(set(key)); at = {k: i for i, k in enumerate(names)}; sample = np.array([at[k] for k in key])
scale = (1e4 / t.counts_per_cell.to_numpy(np.float64)).astype(np.float32)


def block(a):
    """Entries of the cells a to a + B: their place in the file, their number per cell, and their genes."""
    s = start[a:a + B + 1]; k = slice(s[0], s[-1]); size = np.diff(s); total = np.cumsum(gap[k].astype(np.int64)); before = np.concatenate([[0], total])[s[:-1] - s[0]]
    return k, size, (total - np.repeat(before, size)).astype(np.int32)


indptr = np.concatenate([[0], np.cumsum(sum(np.bincount(block(a)[2], minlength=G) for a in range(0, n, B)))]); free = indptr[:-1].copy(); data, indices = np.empty(indptr[-1], np.float32), np.empty(indptr[-1], np.int32); one, two = np.zeros(len(names) * G), np.zeros(len(names) * G)
for a in range(0, n, B):
    k, size, g = block(a); x = np.log1p(value[k].astype(np.float32) * np.repeat(scale[a:a + B], size)); v = np.expm1(x.astype(np.float64)); i = np.repeat(sample[a:a + B], size) * G + g; np.add.at(one, i, v); np.add.at(two, i, v ** 2)
    c = sp.csr_matrix((x, g, np.concatenate([[0], np.cumsum(size)])), shape=(len(size), G)).tocsc(); many = np.diff(c.indptr); to = np.repeat(free - c.indptr[:-1], many) + np.arange(c.nnz); data[to] = c.data; indices[to] = c.indices + a; free += many
np.savez(base + '__sums.npz', donor=[k[0] for k in names], time=[k[1] for k in names], n=np.bincount(sample), one=one.reshape(-1, G), two=two.reshape(-1, G)); np.save(base + '__genes.npy', genes)
for part, v in (('data', data), ('indices', indices), ('indptr', indptr)): np.save(f'{base}__{part}.npy', v)
print(sys.argv[1], (n, G), len(names), 'samples', flush=True)
