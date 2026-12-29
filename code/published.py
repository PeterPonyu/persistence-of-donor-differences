"""Run a published tool on one fold of the main analysis (run.py) and score it in the same way.

python published.py '{"tool": "scnode", "dataset": "wound", "name": "fibroblasts", "task": "donor", "held": "PWH26"}'

tool: moscot (hidden times only), scnode, mioflow, prescient.  The tools are used with their own code; TOOLS is the folder that holds them.
Every trained tool sees the cells of the training donors, pooled at every sampling time, and starts from the donor's own cells at the last sample before the predicted one."""
import argparse, contextlib, io, json, os, subprocess, sys, tempfile, time, types
import numpy as np, torch
import core
from core import Population, space, spread, States
from describe import MARKERS
from run import clock, few, score, name_of, hash_, Pool, MANY, FEW_CELLS

TOOLS = os.environ.get('TOOLS', os.path.join(core.ROOT, '.work', 'tools')); CAP = 5000                       # CAP: training cells per sampling time
MOSCOT = os.environ.get('MOSCOT', 'python')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def even(groups, cap, rng):
    """At most cap cells in all, the same number from every group where possible; in random order."""
    left, room, take = len(groups), cap, {}
    for k in sorted(range(len(groups)), key=lambda k: len(groups[k])): take[k] = min(len(groups[k]), room // left); room -= take[k]; left -= 1
    return rng.permutation(np.concatenate([rng.permutation(g)[:take[k]] for k, g in enumerate(groups)]))


def absent(*names):
    """Empty stand-ins for libraries that a tool imports but does not need for the calls made here."""
    for m in names:
        try: __import__(m)
        except ImportError: sys.modules[m] = types.ModuleType(m); sys.modules[m].AnnoyIndex = None


# ---------------------------------------------------------------- the tools: fit(cells per time) -> function(starting cells, from, to), times counted in samples
def scnode(genes, axes, seed, layers=(50, 50), encoder=None, decoder=None, steps=1000):
    """scNODE (Zhang et al. 2024): expression of 2,000 genes in, expression out.  Training as in the authors' benchmark script."""
    sys.path.insert(0, os.path.join(TOOLS, 'scNODE'))
    absent('scanpy', 'natsort')                                                                           # needed only to read the authors' files
    from optim.running import constructscNODEModel, scNODETrainWithPreTrain
    torch.distributions.Distribution.set_default_validate_args(False)                                     # a width of exactly 0 stops PyTorch's check of an object that the training does not use
    net = constructscNODEModel(genes[0].shape[1], latent_dim=50, enc_latent_list=encoder and list(encoder), dec_latent_list=decoder and list(decoder), drift_latent_size=list(layers), latent_enc_act='none', latent_dec_act='relu', drift_act='relu', ode_method='euler')
    net = scNODETrainWithPreTrain([torch.FloatTensor(g) for g in genes], torch.FloatTensor(axes['at']), net, latent_coeff=1.0, epochs=10, iters=steps // 10, batch_size=32, lr=1e-3, pretrain_iters=200, pretrain_lr=1e-3)[0].eval()

    def predict(start, a, b):
        with torch.no_grad(): return net.predict(torch.FloatTensor(start['genes']), torch.FloatTensor([a, b]), n_cells=2 * len(start['genes']) - 1)[2][:, 1].numpy()      # every cell twice (one of them once)
    return lambda start, a, b: (predict(start, a, b) - axes['centre']) @ axes['load']


def mioflow(cells, axes, seed, epochs=100):
    """MIOFlow 0.1.14 (Huguet et al. 2022) on the principal components, without its optional autoencoder."""
    for p in ('site', os.path.join('mioflow-pkg', 'x')): sys.path.append(os.path.join(TOOLS, p))
    absent('phate')                                                                                        # needed only by the autoencoder
    import pandas as pd
    from torchdiffeq import odeint
    from mioflow.mioflow import MIOFlow
    n = min(map(len, cells)); x = np.concatenate(cells); a = types.SimpleNamespace(obsm={'X_pca': x}, obs=pd.DataFrame({'day': np.repeat(axes['at'], [len(c) for c in cells])}), varm={}, n_obs=len(x), n_vars=x.shape[1])      # the parts of an AnnData object that the tool reads
    m = MIOFlow(a, obs_time_key='day', n_epochs=epochs, sample_size=500, use_cuda=DEVICE == 'cuda', debug_level='error', exp_dir=tempfile.gettempdir()).fit(); order = {t: k for k, t in enumerate(axes['at'])}

    def place(t):                                                                                         # the tool numbers the samples that it sees 0, 1, 2, ...
        if t in order: return float(order[t])
        lo, hi = max(v for v in order if v < t), min(v for v in order if v > t); return order[lo] + (t - lo) / (hi - lo)

    def predict(start, a_, b_):
        with torch.no_grad(): return odeint(m.ode_model, torch.tensor((start['cells'] - m.mean_vals) / m.std_vals, dtype=torch.float32, device=m.device), torch.tensor([place(a_), place(b_)], device=m.device))[1].cpu().numpy() * m.std_vals + m.mean_vals
    return predict


def prescient(genes, axes, seed, own_axes=True, cells=None, epochs=2500):
    """PRESCIENT 0.1.0 (Yeo et al. 2021), all growth rates equal.  own_axes: 50 components of the standardised genes, as its data preparation makes them; otherwise the components of this study."""
    sys.path.insert(0, os.path.join(TOOLS, 'prescient-0.1.0'))
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    if own_axes: scale = StandardScaler().fit(np.concatenate(genes)); pca = PCA(50, random_state=seed).fit(scale.transform(np.concatenate(genes))); into = lambda s: pca.transform(scale.transform(s['genes'])); back = lambda z: (scale.inverse_transform(pca.inverse_transform(z)) - axes['centre']) @ axes['load']; xs = [into(dict(genes=g)) for g in genes]
    else: into = lambda s: s['cells']; back = lambda z: z; xs = cells
    absent('annoy', 'pyreadr', 'umap', 'scanpy', 'anndata')                                                    # imported by commands that are not used here
    load = torch.load; torch.load = lambda *a, **k: load(*a, **{'weights_only': False, **k})
    import prescient.commands.train_model as tm, prescient.train as pt
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, 'data.pt'); T = len(xs); torch.save(dict(xp=[torch.tensor(x, dtype=torch.float32) for x in xs], y=list(range(T)), w=[np.zeros(len(x)) for x in xs]), f)
        args = tm.create_parser().parse_args(['-i', f, '--out_dir', tmp, '--gpu', '0', '--seed', str(seed), '--weight_name', 'equal', '--train_epochs', str(epochs), '--save', str(epochs)]); pt.run(args, tm.train_init)
        d = next(p for p, _, q in os.walk(tmp) if 'config.pt' in q); c = types.SimpleNamespace(**torch.load(os.path.join(d, 'config.pt'))); net = pt.AutoGenerator(c)
        net.load_state_dict(torch.load(os.path.join(d, f'train.epoch_{epochs:06d}.pt'), map_location=DEVICE)['model_state_dict']); net.to(DEVICE)
    torch.load = load; order = {t: k for k, t in enumerate(axes['at'])}

    def place(t):
        if t in order: return order[t]
        lo, hi = max(v for v in order if v < t), min(v for v in order if v > t); return order[lo] + (t - lo) / (hi - lo)

    def predict(start, a, b):
        x = torch.tensor(into(start), dtype=torch.float32, device=DEVICE); g = torch.Generator(DEVICE).manual_seed(seed)
        for _ in range(int(round((place(b) - place(a)) / c.train_dt))): x = net._step(x, dt=c.train_dt, z=torch.randn(x.shape, generator=g, device=DEVICE) * c.train_sd).detach()
        return back(x.cpu().numpy())
    return predict


def moscot(cases, iterations=None):
    """Cells halfway between the coupled cells of two samples of one donor."""
    with tempfile.TemporaryDirectory() as tmp:
        i, o = os.path.join(tmp, 'in.npz'), os.path.join(tmp, 'out.npz'); np.savez(i, **{f'{n}{k}': v for k, c in enumerate(cases) for n, v in zip('ab', c)})
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'LD_LIBRARY_PATH')}; subprocess.run([MOSCOT, '-B', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moscot_pairs.py'), i, o, *([str(iterations)] if iterations else [])], check=True, env=dict(env, JAX_PLATFORMS='cpu'), stderr=subprocess.DEVNULL)
        f = np.load(o); return [f[f'c{k}'].astype(np.float32) for k in range(len(cases))], [bool(f[f'ok{k}']) for k in range(len(cases))]


# ---------------------------------------------------------------- one fold
def run(tool, dataset, name, task, held, label=None, seeds=(0, 1, 2), setting=None, tag='published', cap=CAP):
    t0 = time.time(); setting = setting or {}; pop = Population(dataset, name); T = len(pop.days); at = clock(pop, 'even'); hidden = [held] if isinstance(held, str) else held; hidden = [h for h in hidden if h in pop.donors] if task == 'donor' else hidden
    donors = [d for d in pop.donors if not (task == 'donor' and d in hidden)]; seen = lambda d, i: pop.has(d, i) and d in donors and not (task == 'time' and i == held)
    sp_ = space(pop, {k for k in pop.rows if seen(*k)}); z = sp_['z']; Z = lambda d, i: z[pop.rows[d, i]]; samples = [k for k in pop.rows if seen(*k)]; rng = np.random.default_rng([20261228, abs(hash_(f'{dataset}{name}{task}{held}'))])
    ref = np.sort(np.concatenate([few(pop.rows[k], FEW_CELLS if len(samples) <= 150 else 20000 // len(samples), *k) for k in samples])); states = States(z[ref], pop.state[ref]); chosen = pop.genes[sp_['pick']].tolist()
    markers = [g for g in MARKERS[f'{dataset}__{name}'] if g in chosen]; level = lambda d, i: np.asarray(sp_['full'][pop.rows[d, i]].mean(0)).ravel(); times = [i for i in range(T) if any(seen(d, i) for d in donors)]
    axes = dict(at=[float(i) for i in times], centre=sp_['centre'], load=sp_['load']); begin = lambda d, i: dict(cells=Z(d, i), genes=np.asarray(sp_['full'][pop.rows[d, i]].todense(), np.float32))

    def context(d, i, j):
        src, tgt = Z(d, i), Z(d, j); mean = level(d, j)
        return dict(spread=spread(tgt), states=states, load=sp_['load'], centre=sp_['centre'], markers=[chosen.index(g) for g in markers], mean=mean, mix=states.mix([tgt]), start=sp_['centre'] + sp_['load'] @ src.mean(0), before=level(d, i))
    if task == 'time': cases = [(d, held - 1, held, held + 1) for d in pop.donors if all(pop.has(d, t) for t in (held - 1, held, held + 1))]
    else: cases = [(h, i, i + 1, None) for h in hidden for i in range(T - 1) if pop.has(h, i) and pop.has(h, i + 1) and any(pop.has(e, i) and pop.has(e, i + 1) for e in donors)]
    records = []; book = lambda d, i, j, method, parts, w=None, seed=-1, within=None, **more: records.append(dict(donor=d, source=pop.days[i], target=pop.days[j], method=method, seed=seed, **score(parts, w, Z(d, j), ctx[d, i, j], rng, within), **more))
    ctx = {(d, i, j): context(d, i, j) for d, i, j, _ in cases}; pools = {}; note = {}
    def pool_at(j):
        if j not in pools: o = [e for e in donors if pop.has(e, j)]; pools[j] = Pool(o, [few(Z(e, j), FEW_CELLS, e, j) if len(o) > MANY else Z(e, j) for e in o]); states.keep(pools[j].cells)
        return pools[j]
    stored = json.load(open(os.path.join(core.RESULTS, 'main', name_of(dataset, name, task, label or str(held if task == 'donor' else pop.days[held]), 'main', 'even', 256, 10000, 30, None, 0, 0.0, 1e-3, 1, None) + '.json')))['records']
    share = {(r['donor'], r['source'], r['target']): r['weight'] for r in stored if r['method'] == 'mixture'}
    for d, i, j, k in cases:                                                                              # two simple predictors again, to compare with the stored values
        if task == 'time': book(d, i, j, 'average shift', [Z(d, i) + (at[j] - at[i]) / (at[k] - at[i]) * (Z(d, k).mean(0) - Z(d, i).mean(0))]); book(d, i, j, 'mix of neighbours', [Z(d, i), Z(d, k)], [.5, .5])
        else:
            both = [e for e in donors if pop.has(e, i) and pop.has(e, j)]; P = pool_at(j); book(d, i, j, 'average shift', [Z(d, i) + np.mean([Z(e, j).mean(0) - Z(e, i).mean(0) for e in both], 0)]); book(d, i, j, 'other donors', P.cells, within=P.within)
    old = {(r['donor'], r['source'], r['target'], r['method']): r['energy'] for r in stored}; gap = max(abs(r['energy'] - old[r['donor'], r['source'], r['target'], r['method']]) for r in records); t1 = time.time()
    if tool == 'moscot':
        made, ok = moscot([(Z(d, i), Z(d, k)) for d, i, j, k in cases], **setting); note['converged'] = ok
        for (d, i, j, _), c in zip(cases, made): book(d, i, j, 'moscot', [c])
    else:
        rows = [even([pop.rows[d, i] for d in donors if seen(d, i)], cap, rng) for i in times]; cells = [z[r] for r in rows]; note['cells'] = [len(r) for r in rows]; genes = [np.asarray(sp_['full'][r].todense(), np.float32) for r in rows] if tool != 'mioflow' else None
        for s in seeds:
            np.random.seed(s); torch.manual_seed(s)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                go = scnode(genes, axes, s, **setting) if tool == 'scnode' else mioflow(cells, axes, s, **setting) if tool == 'mioflow' else prescient(genes, axes, s, cells=cells, **setting)
            for d, i, j, _ in cases:
                c = np.asarray(go(begin(d, i), float(i), float(j)), np.float32); assert np.isfinite(c).all(); book(d, i, j, tool, [c], seed=s)
                if task == 'donor': w = share[d, pop.days[i], pop.days[j]]; parts, ws, within = pool_at(j).mixed_with(c, w); book(d, i, j, 'mixture with ' + tool, parts, ws, seed=s, within=within, weight=w)
    out = dict(tool=tool, setting=setting, dataset=dataset, population=name, task=task, held=label or str(held if task == 'donor' else pop.days[held]), gap=1, tag=tag, train_donors=len(donors), largest_difference=gap, **note, seconds_fit=round(time.time() - t1, 1), seconds=round(time.time() - t0, 1), records=records)
    folder = os.path.join(core.RESULTS, tag, tool); os.makedirs(folder, exist_ok=True); stem = os.path.join(folder, file_of(tool, dataset, name, task, out['held'], setting)); json.dump(out, open(stem + '.part', 'w')); os.replace(stem + '.part', stem); return out


def file_of(tool, dataset, name, task, held, setting): return f'{dataset}_{name}_{task}_{held}'.replace(' ', '-') + ''.join('_' + str(k) + str(v).replace(' ', '') for k, v in sorted((setting or {}).items())) + '.json'


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('job'); j = json.loads(a.parse_args().job); torch.set_num_threads(int(os.environ.get('THREADS', 1)))
    held = j.get('label') or str(j['held'] if j['task'] == 'donor' else Population(j['dataset'], j['name']).days[j['held']])
    if os.path.exists(os.path.join(core.RESULTS, j.get('tag', 'published'), j['tool'], file_of(j['tool'], j['dataset'], j['name'], j['task'], held, j.get('setting')))): print('exists'); sys.exit()
    r = run(**j); e = {}
    for x in r['records']: e.setdefault(x['method'], []).append(x['energy'])
    print(r['tool'], r['dataset'], r['population'], r['task'], r['held'], r['setting'], {k: round(float(np.mean(v)), 4) for k, v in e.items()}, 'simple predictors differ by', f"{r['largest_difference']:.1e}", 'seconds', r['seconds_fit'], r['seconds'], flush=True)
