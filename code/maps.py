"""Two-dimensional maps for the overview figure: UMAP of the shown cells and the direction of the flow on the map.

python maps.py cardiac_all-cells ...      The arrows are projected as in RNA velocity plots: a cell points to those of its neighbours that lie in the direction of its flow."""
import os, sys, time
import numpy as np
import core
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors


def project(z, v, e, k=60, sharp=12):
    """Direction on the map for every cell."""
    near = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z, return_distance=False)[:, 1:]; d = z[near] - z[:, None]; n = np.linalg.norm
    cos = (d * v[:, None]).sum(-1) / (n(d, axis=-1) * n(v, axis=-1)[:, None] + 1e-9); p = np.exp(sharp * cos); p /= p.sum(1, keepdims=True); u = e[near] - e[:, None]; u /= n(u, axis=-1, keepdims=True) + 1e-9
    return ((p - 1 / k)[..., None] * u).sum(1) * n(v, axis=-1)[:, None]


def gather(e, reach=.3, gap=.35):
    """Groups of cells that lie apart are moved towards the largest group, without turning them: distances between separate groups have no meaning on such a map."""
    for _ in range(3):
        n, g = connected_components(NearestNeighbors(radius=reach).fit(e).radius_neighbors_graph(e), directed=False); size = np.bincount(g); main = cKDTree(e[g == size.argmax()])
        for k in np.argsort(-size)[1:]:
            d, i = main.query(e[g == k]); a = d.argmin()
            if d[a] > gap: v = main.data[i[a]] - e[g == k][a]; e[g == k] += v * (1 - gap / d[a])
    return e


def main(stem):
    import umap
    t = time.time(); path = os.path.join(core.RESULTS, 'atlas', stem); f = np.load(path + '.npz'); z = f['z']
    few = len(z) < 6000                                                       # small populations: more neighbours, so that the map stays in one piece
    e = umap.UMAP(n_neighbors=60 if few else 30, min_dist=.45 if few else .35, spread=1.1, random_state=3, n_jobs=1, init='pca').fit_transform(z); e = gather((e - np.median(e, 0)) / e.std()); e = (e - e.mean(0)) / e.std()
    late = np.corrcoef(e[:, 0], f['day'])[0, 1]                                                          # time runs from left to right where it can
    if late < 0: e[:, 0] *= -1
    np.savez_compressed(path + '_map.npz', xy=e.astype(np.float32), uv=project(z, f['v'], e).astype(np.float32)); print(stem, len(z), round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    for s in sys.argv[1:]: main(s)
