"""Building blocks: data access, expression space, scores, simple predictors, flow models."""
import math, os, re
import numpy as np, pandas as pd, scipy.sparse as sp, torch, ot
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, RESULTS = os.path.join(ROOT, 'work'), os.path.join(ROOT, 'results'); SUMMARY = os.path.join(RESULTS, 'summary')      # SUMMARY: numbers and tables of the paper
POPULATIONS = [('wound', 'fibroblasts'), ('wound', 'keratinocytes'), ('wound', 'myeloid'), ('wound', 'lymphoid'),
               ('cardiac', 'all cells'),
               ('tcell', 'naive'), ('tcell', 'memory'), ('endoderm', 'all cells'),
               ('blood', 'monocytes'), ('blood', 'T cells'), ('blood', 'NK cells'), ('blood', 'B cells'),
               ('vaccine', 'monocytes'), ('vaccine', 'T cells'), ('vaccine', 'NK cells'), ('vaccine', 'B cells'),
               ('trial', 'monocytes'), ('trial', 'T cells'), ('trial', 'NK cells'), ('trial', 'B cells'), ('nose', 'ciliated cells'), ('nose', 'secretory cells'), ('nose', 'lymphocytes'), ('nerve', 'all cells')]
N_GENES, N_PCS = 2000, 30
# genes that differ between people for good: active in one sex only, HLA genes, and the genes of antibodies and T-cell receptors
FIXED = {'sex': re.compile(r'^(XIST|TSIX|SRY|RPS4Y\d|ZFY(-AS1)?|DDX3Y|EIF1AY|KDM5D|UTY|USP9Y|TMSB4Y|NLGN4Y(-AS1)?|TXLNGY|TTTY\d+\w*|LINC00278|LINC00279|PRKY|PRORY|BCORP1|PCDH11Y|TBL1Y|AMELY|TGIF2LY|VCY\w*|HSFY\d\w*|RBMY\w+|DAZ\d|CDY\d\w*|BPY2\w*|XKRY\d?|TSPY\d|GYG2P1|FAM41AY\d|ANOS2P|ARSEP1|STSP1|OFD1P\d+Y|USP12PY)$'),
         'HLA': re.compile(r'^HLA-'),
         'receptor': re.compile(r'^(IGH(M|D|E|GP|G[1-4]P?|A[12]|EP\d|[VDJ]\S*)|IGK(C|[VJ]\S*)|IGL(C\S*|[VJ]\S*|L\S+)|JCHAIN|TR[AG](C\d?|[VJ]\S*)|TR[BD](C\d?|[VDJ]\S*))$')}


# ---------------------------------------------------------------- data
class Population:
    def __init__(self, dataset, name):
        base = os.path.join(WORK, f'{dataset}__{name}')
        self.dataset, self.name = dataset, name
        self.part = {k: np.load(f'{base}__{k}.npy', mmap_mode='r') for k in ('data', 'indices', 'indptr')}      # gene by gene
        self.sums = dict(np.load(base + '__sums.npz'))
        self.genes = np.load(base + '__genes.npy')
        t = pd.read_csv(base + '__cells.csv.gz')
        self.donor, self.day, self.state = t.donor.to_numpy(str), t.day.to_numpy(), t.state.to_numpy(str)
        self.donors, self.days = sorted(set(self.donor)), sorted(int(v) for v in set(self.day))
        self.time = np.searchsorted(self.days, self.day)            # 0, 1, 2, ... in sampling order
        self.rows = {(d, i): r for (d, i), r in pd.Series(np.arange(len(t))).groupby([self.donor, self.time]).indices.items()}

    def has(self, d, i): return (d, i) in self.rows

    def expression(self, genes):
        """Log-normalised expression of the chosen genes in all cells (cells x genes)."""
        at = self.part['indptr']; cut = [slice(int(at[g]), int(at[g + 1])) for g in genes]
        ptr = np.concatenate([[0], np.cumsum([c.stop - c.start for c in cut])])
        return sp.csc_matrix((np.concatenate([self.part['data'][c] for c in cut]), np.concatenate([self.part['indices'][c] for c in cut]), ptr),
                             shape=(len(self.donor), len(genes))).tocsr()


def space(pop, samples, n_genes=N_GENES, n_pcs=N_PCS, drop=()):
    """Variable genes and principal components learned from the training samples only.
    drop: genes that are not used, as names or as groups listed in FIXED.

    Gene choice: normalised dispersion within 20 bins of mean expression (Seurat, as in Scanpy).
    Returns coordinates of all cells, plus what is needed to go back to genes.
    """
    use = [k for k, s in enumerate(zip(pop.sums['donor'], pop.sums['time'])) if tuple([str(s[0]), int(s[1])]) in samples]
    n = int(pop.sums['n'][use].sum()); mean = pop.sums['one'][use].sum(0) / n
    var = (pop.sums['two'][use].sum(0) / n - mean ** 2) * n / (n - 1)
    ok = mean > 0
    disp = np.full(len(mean), np.nan); disp[ok] = np.log(np.maximum(var[ok] / mean[ok], 1e-12))
    m = np.log1p(mean)
    bins = pd.cut(pd.Series(m[ok]), 20, labels=False).to_numpy()
    g = pd.DataFrame({'b': bins, 'd': disp[ok]}).groupby('b').d
    mu, sd = g.transform('mean').to_numpy(), g.transform('std').to_numpy()
    lone = ~np.isfinite(sd) | (sd == 0); sd = np.where(lone, mu, sd); mu = np.where(lone, 0, mu)
    score = np.full(len(mean), -np.inf); score[ok] = (disp[ok] - mu) / sd
    if len(drop): names = set(drop); score[[g in names or any(FIXED[k].match(g) for k in names & set(FIXED)) for g in map(str, pop.genes)]] = -np.inf
    pick = np.sort(np.argsort(-score, kind='stable')[:n_genes])
    full = pop.expression(pick); y = full[np.sort(np.concatenate([pop.rows[k] for k in samples]))]
    centre = np.asarray(y.mean(0)).ravel().astype(np.float64)
    cov = np.zeros((n_genes, n_genes))
    for a in range(0, n, 8192):
        b = y[a:a + 8192].toarray().astype(np.float32) - centre.astype(np.float32); cov += b.T @ b
    val, vec = np.linalg.eigh(cov / (n - 1)); load = vec[:, ::-1][:, :n_pcs]
    load *= np.sign(load[np.abs(load).argmax(0), np.arange(n_pcs)])
    z = np.asarray(full @ load) - centre @ load
    return dict(z=z.astype(np.float32), load=load, centre=centre, pick=pick, full=full,
                explained=float(val[::-1][:n_pcs].sum() / val.sum()))


# ---------------------------------------------------------------- scores
def spread(a, b=None):
    """Mean distance between cells of a and cells of b (self-pairs left out when b is missing)."""
    a = torch.as_tensor(a, dtype=torch.float64)
    if b is None: return float(torch.pdist(a).mean())
    return float(torch.cdist(a, torch.as_tensor(b, dtype=torch.float64)).mean())


def energy(parts, target, weights=None, target_spread=None, within=None):
    """Energy distance between a prediction and the observed cells (unbiased estimate).

    A prediction is a list of cell groups with weights, so that a pool of several donors
    is scored exactly, with no random draws.  `within`: mean distance within the prediction, if already known."""
    k = len(parts); w = np.full(k, 1 / k) if weights is None else np.asarray(weights, float)
    cross = sum(w[i] * spread(parts[i], target) for i in range(k))
    if within is None: within = sum(w[i] ** 2 * spread(parts[i]) + sum(2 * w[i] * w[j] * spread(parts[i], parts[j]) for j in range(i)) for i in range(k))
    return 2 * cross - within - (spread(target) if target_spread is None else target_spread)


def draw(parts, weights, n, rng):
    """n cells from a weighted list of groups."""
    k = len(parts); w = np.full(k, 1 / k) if weights is None else np.asarray(weights, float)
    take = rng.multinomial(n, w)
    return np.concatenate([p[rng.integers(0, len(p), t)] if t > len(p) else p[rng.permutation(len(p))[:t]] for p, t in zip(parts, take) if t])


def wasserstein(parts, target, weights, rng, n=500):
    n = min(n, len(target)); a, b = draw(parts, weights, n, rng), target[rng.permutation(len(target))[:n]]
    return float(ot.emd2(np.full(n, 1 / n), np.full(n, 1 / n), ot.dist(a.astype(float), b.astype(float), metric='euclidean'), numItermax=1_000_000))


class States:
    """Published cell-state labels transferred by the 15 nearest training cells."""
    def __init__(self, z, labels, k=15):
        self.names, self.y = np.unique(labels, return_inverse=True); self.kept = {}
        self.k, self.nn = min(k, len(z)), NearestNeighbors(n_neighbors=min(k, len(z)), algorithm='brute').fit(z)

    def count(self, p):
        """Number of cells in every state."""
        votes = self.y[self.nn.kneighbors(p, return_distance=False)]
        return np.bincount(np.apply_along_axis(np.bincount, 1, votes, minlength=len(self.names)).argmax(1), minlength=len(self.names))

    def keep(self, parts):
        """Count groups of cells once that are used in many predictions (the other donors)."""
        self.kept.update({id(p): self.count(p) for p in parts})

    def mix(self, parts, weights=None):
        k = len(parts); w = np.full(k, 1 / k) if weights is None else np.asarray(weights, float); out = 0
        for wi, p in zip(w, parts): out = out + wi * (self.kept[id(p)] if id(p) in self.kept else self.count(p)) / len(p)
        return out


# ---------------------------------------------------------------- flow models
class Fields(torch.nn.Module):
    """M velocity networks trained side by side; each has its own weights and its own random draws."""
    def __init__(self, m, dim, width, seed, layers=3, freqs=4):
        super().__init__()
        g = torch.Generator().manual_seed(seed); self.freqs = freqs
        sizes = [2 * dim + 1 + 2 * freqs] + [width] * layers + [dim]
        self.w = torch.nn.ParameterList(); self.b = torch.nn.ParameterList()
        for a, c in zip(sizes, sizes[1:]):
            s = 1 / math.sqrt(a)                                   # PyTorch's default for linear layers
            self.w.append(torch.nn.Parameter((torch.rand(m, a, c, generator=g) * 2 - 1) * s))
            self.b.append(torch.nn.Parameter((torch.rand(m, 1, c, generator=g) * 2 - 1) * s))

    def forward(self, x, t, c):
        f = torch.arange(1, self.freqs + 1, dtype=x.dtype) * math.pi * t
        h = torch.cat([x, c, t, torch.sin(f), torch.cos(f)], -1)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.w) - 1: h = torch.nn.functional.silu(h)
        return h


def transport_pairs(a, b, n, rng):
    """n pairs of cells drawn from the optimal transport plan between two samples."""
    plan = ot.emd(np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b)),
                  ot.dist(a.astype(float), b.astype(float)), numItermax=1_000_000)
    i, j = np.nonzero(plan); p = plan[i, j]; k = rng.choice(len(i), n, p=p / p.sum())
    return i[k], j[k]


def train_fields(steps_from, steps_to, times, contexts, kinds, seeds, width=256, steps=6000, batch=256, lr=1e-3, seed=0,
                 sigma=0.0):
    """Conditional flow matching on pairs of consecutive samples of the same donor.

    kinds: 'random' pairs cells at random, 'ot' pairs them by optimal transport,
    'ot+donor' also tells the network the average of the donor's starting cells,
    'ot+batch' the second row of `contexts` instead: the same average over the donors of its lab batch.
    """
    dim = steps_from[0].shape[1]; P = len(times); rng = np.random.default_rng(seed)
    scale = float(np.concatenate(steps_from + steps_to).std())
    A = torch.tensor(np.concatenate(steps_from) / scale); B = torch.tensor(np.concatenate(steps_to) / scale)
    na = torch.tensor([len(a) for a in steps_from]); nb = torch.tensor([len(b) for b in steps_to])
    oa = torch.cat([torch.zeros(1, dtype=torch.long), na.cumsum(0)[:-1]]); ob = torch.cat([torch.zeros(1, dtype=torch.long), nb.cumsum(0)[:-1]])
    T = torch.tensor(np.asarray(times), dtype=torch.float32); C = torch.tensor(np.asarray(contexts) / scale, dtype=torch.float32); C = C[None] if C.dim() == 2 else C
    L = 4096
    if any(k.startswith('ot') for k in kinds):
        ij = [transport_pairs(a, b, L, rng) for a, b in zip(steps_from, steps_to)]
        I = torch.tensor(np.stack([i for i, _ in ij])); J = torch.tensor(np.stack([j for _, j in ij]))
    models = [(k, s) for k in kinds for s in seeds]; M = len(models)
    is_ot = torch.tensor([k.startswith('ot') for k, _ in models]); knows = torch.tensor([k.endswith(('donor', 'batch')) for k, _ in models], dtype=torch.float32); which = torch.tensor([int(k.endswith('batch')) for k, _ in models])
    net = Fields(M, dim, width, seed + 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr); g = torch.Generator().manual_seed(seed + 2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01)
    for step in range(1, steps + 1):
        p = torch.randint(0, P, (M, batch), generator=g)
        ia, ib = (torch.rand(M, batch, generator=g) * na[p]).long(), (torch.rand(M, batch, generator=g) * nb[p]).long()
        if is_ot.any():
            q = torch.randint(0, L, (M, batch), generator=g)
            ia, ib = torch.where(is_ot[:, None], I[p, q], ia), torch.where(is_ot[:, None], J[p, q], ib)
        x0, x1 = A[oa[p] + ia], B[ob[p] + ib]; t0, t1 = T[p, 0:1].reshape(M, batch, 1), T[p, 1:2].reshape(M, batch, 1)
        u = torch.rand(M, batch, 1, generator=g)
        xt = x0 + u * (x1 - x0)
        if sigma: xt = xt + sigma * torch.randn(xt.shape, generator=g)
        out = net(xt, t0 + u * (t1 - t0), C[which[:, None], p] * knows[:, None, None])
        loss = ((out - (x1 - x0) / (t1 - t0)) ** 2).mean((1, 2)).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return dict(net=net, models=models, scale=scale, knows=knows, which=which)


def train_populations(steps_from, steps_to, times, contexts, seeds, width=256, steps=2000, lr=1e-3, seed=0, groups=4, batch=128, inner=3):
    """A second kind of network, of the same size but trained without pairs of cells.

    It moves random cells of one sample to the time of the next sample, and the energy distance between the moved
    cells and random cells of that next sample is made as small as possible."""
    dim = steps_from[0].shape[1]; P = len(times); scale = float(np.concatenate(steps_from + steps_to).std())
    A = torch.tensor(np.concatenate(steps_from) / scale); B = torch.tensor(np.concatenate(steps_to) / scale)
    na = torch.tensor([len(a) for a in steps_from]); nb = torch.tensor([len(b) for b in steps_to])
    oa = torch.cat([torch.zeros(1, dtype=torch.long), na.cumsum(0)[:-1]]); ob = torch.cat([torch.zeros(1, dtype=torch.long), nb.cumsum(0)[:-1]])
    T = torch.tensor(np.asarray(times), dtype=torch.float32); models = [('population', s) for s in seeds]; M = len(models)
    net = Fields(M, dim, width, seed + 1); opt = torch.optim.Adam(net.parameters(), lr=lr); g = torch.Generator().manual_seed(seed + 2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01); N = groups * batch; none = torch.zeros(M, N, dim)
    dist = lambda a, b: torch.sqrt(torch.clamp((a ** 2).sum(-1)[:, :, None] + (b ** 2).sum(-1)[:, None] - 2 * a @ b.transpose(1, 2), min=0) + 1e-6)
    for step in range(1, steps + 1):
        p = torch.randint(0, P, (M, groups), generator=g)
        ia, ib = ((torch.rand(M, groups, batch, generator=g) * n[p][..., None]).long() + o[p][..., None] for n, o in ((na, oa), (nb, ob)))
        x, y = A[ia].reshape(M, N, dim), B[ib].reshape(M * groups, batch, dim)
        t = T[p, 0].repeat_interleave(batch, 1)[..., None]; h = (T[p, 1] - T[p, 0]).repeat_interleave(batch, 1)[..., None] / inner
        for k in range(inner): x = x + h * net(x + h / 2 * net(x, t + k * h, none), t + (k + .5) * h, none)               # midpoint rule
        x = x.reshape(M * groups, batch, dim); own = dist(x, x); own = own.sum((1, 2)) - own.diagonal(dim1=1, dim2=2).sum(1)
        loss = (2 * dist(x, y).mean((1, 2)) - own / (batch * (batch - 1))).sum() / groups                                  # the third term of the distance does not depend on the network
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return dict(net=net, models=models, scale=scale, knows=torch.zeros(M))


@torch.no_grad()
def move(fit, cells, context, t0, t1, n=20):
    """Follow the learned velocities from time t0 to t1 (fourth-order Runge-Kutta, n steps); one set of cells per network, or the same for all.
    context: the average of the donor's starting cells, or two rows with this average and that of its batch."""
    M = len(fit['models']); x = torch.tensor(cells / fit['scale'], dtype=torch.float32).expand(M, -1, -1)
    c = torch.tensor(np.atleast_2d(context) / fit['scale'], dtype=torch.float32); c = c[fit['which']] if len(c) > 1 else c.expand(M, -1)
    c = c[:, None].expand(M, x.shape[1], -1) * fit['knows'][:, None, None]
    h = (t1 - t0) / n; f = lambda y, s: fit['net'](y, torch.full((M, x.shape[1], 1), s), c)
    for k in range(n):
        s = t0 + k * h
        a = f(x, s); b = f(x + h / 2 * a, s + h / 2); d = f(x + h / 2 * b, s + h / 2); e = f(x + h * d, s + h)
        x = x + h / 6 * (a + 2 * b + 2 * d + e)
    return x.numpy() * fit['scale']
