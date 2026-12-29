"""Run one test: hide sampling times from everybody (task 'time') or hide donors (task 'donor'), train, predict and score.

python run.py '{"dataset": "wound", "name": "fibroblasts", "task": "donor", "held": "PWH26"}'"""
import argparse, inspect, json, os, sys, time
import numpy as np, torch
from sklearn.neighbors import NearestNeighbors
import core
from core import Population, space, energy, spread, wasserstein, States, train_fields, train_populations, move, transport_pairs
from describe import MARKERS
from batches import labels

MANY, FEW_CELLS, INNER = 30, 200, 300        # with more than MANY other donors, FEW_CELLS cells of each are used; INNER: cells per sample for the weight of the mixture


def clock(pop, kind):
    """Position of every sampling time on the 0-1 axis used by the predictors."""
    d = np.asarray(pop.days, float)
    v = {'even': np.arange(len(d)), 'log': np.log1p(d), 'days': d}[kind].astype(float)
    return (v - v[0]) / (v[-1] - v[0])


def few(cells, n, *key):
    """At most n random cells; the same ones for the same key."""
    if len(cells) <= n: return cells
    return cells[np.sort(np.random.default_rng([11, *(abs(hash_(str(k))) for k in key)]).permutation(len(cells))[:n])]


def score(parts, weights, target, ctx, rng, within=None):
    """All scores of one prediction. `ctx` holds what is shared by the predictions for one target."""
    w = np.full(len(parts), 1 / len(parts)) if weights is None else np.asarray(weights, float)
    level = ctx['centre'] + ctx['load'] @ sum(wi * p.mean(0) for wi, p in zip(w, parts))      # predicted average expression, 2,000 genes
    mix = ctx['states'].mix(parts, w); step = level - ctx['start']; true = ctx['mean'] - ctx['before']
    return dict(energy=energy(parts, target, w, ctx['spread'], within), wasserstein=wasserstein(parts, target, w, rng),
                expression=float(np.sqrt(np.mean((level - ctx['mean']) ** 2))), composition=float(np.abs(mix - ctx['mix']).sum() / 2),
                genes=float(np.corrcoef(step, true)[0, 1]) if np.abs(step).max() > 1e-6 else None,
                mix=[round(float(v), 4) for v in mix], markers=[round(float(v), 4) for v in level[ctx['markers']]])


def partners(a, b, rng):
    """One cell of b for every cell of a, drawn from the optimal transport plan."""
    p, q = transport_pairs(a, b, 60 * len(a), rng); first = np.full(len(a), -1); first[p[::-1]] = q[::-1]
    miss = np.flatnonzero(first < 0)
    if len(miss): first[miss] = NearestNeighbors(n_neighbors=1, algorithm='brute').fit(b).kneighbors(a[miss], return_distance=False)[:, 0]
    return first


def pairs_of(samples, rng):
    """Matched pairs of cells of every training donor: starting cells and their changes."""
    out = []
    for a, b in samples:
        p, q = transport_pairs(a, b, 4096, rng); out.append((a[p], b[q] - a[p]))
    return out


def nearest_shift(cells, matched, k=15):
    """Average change of the k nearest training cells; donors count equally."""
    return sum(d[NearestNeighbors(n_neighbors=k, algorithm='brute').fit(a).kneighbors(cells, return_distance=False)].mean(1) / len(matched) for a, d in matched)


def linear_map(matched, penalty=0.01):
    """The straight-line counterpart of the network: change = cell x M + b, by ridge regression on the matched pairs."""
    a, d = np.concatenate([m[0] for m in matched]).astype(float), np.concatenate([m[1] for m in matched]).astype(float)
    ma, md = a.mean(0), d.mean(0); g = (a - ma).T @ (a - ma); M = np.linalg.solve(g + penalty * np.trace(g) / len(g) * np.eye(len(g)), (a - ma).T @ (d - md))
    return lambda x: ((x - ma) @ M + md).astype(np.float32)


class Pool:
    """The cells of the other donors at one time.  Distances between donors are calculated once, so that the pool is scored exactly."""
    def __init__(self, donors, cells):
        self.donors, self.cells = donors, cells; K = len(donors); B = np.zeros((K, K))
        for u in range(K):
            for v in range(u + 1): B[u, v] = B[v, u] = spread(cells[u], cells[v]) if v < u else spread(cells[u])
        self.between, self.within = B, float(B.mean())

    def error(self, target, own, leave=None):
        """Energy distance between the pool (without donor `leave`) and a group of cells whose mean distance within is `own`."""
        k = [i for i, d in enumerate(self.donors) if d != leave]
        return 2 * np.mean([spread(self.cells[i], target) for i in k]) - self.between[np.ix_(k, k)].mean() - own

    def mixed_with(self, a, w):
        """The mixture of prediction `a` (share w) and this pool: cell groups, their weights and the mean distance within the mixture."""
        K = len(self.cells); cross = np.mean([spread(a, c) for c in self.cells])
        return [a] + self.cells, [w] + [(1 - w) / K] * K, w ** 2 * spread(a) + 2 * w * (1 - w) * cross + (1 - w) ** 2 * self.within


def weight(a, b, ab):
    """Best share of prediction A in a mixture of A and B, from the summed errors of A and B and their distance."""
    return float(np.clip(0.5 + (b - a) / (2 * ab), 0, 1)) if ab > 0 else 0.5


def run(dataset, name, task, held, gap=1, clock_kind='even', width=256, steps=10000, n_pcs=30, kinds=('random', 'ot', 'ot+donor'), seeds=(0, 1, 2),
        n_train=None, subset=0, n_cells=None, tag='main', keep=False, lr=1e-3, batch=256, sigma=0.0, check=0, leave_out=(), label=None, extras=False, drop=(), mates=False):
    """held: a donor or a list of donors (task 'donor'), or the position of the first hidden time (task 'time'; `gap` neighbouring times are hidden).
    n_train, n_cells: use only that many training donors, and cells per training sample.  leave_out: donors that are not used at all.
    drop: genes or groups of genes that are not used (core.FIXED).
    extras: also the linear map, similar donors, the mixture, and predictions further ahead.
    mates: also the training donors of the new donor's own lab batch, alone and half and half with the donor's own cells."""
    t_start = time.time(); pop = Population(dataset, name); T = len(pop.days); at = clock(pop, clock_kind); hidden = [held] if isinstance(held, str) else held
    pop.donors = [d for d in pop.donors if d not in leave_out]; hidden = [h for h in hidden if h in pop.donors] if task == 'donor' else hidden; pop.rows = {k: r for k, r in pop.rows.items() if k[0] not in leave_out}
    rng = np.random.default_rng([20261224, abs(hash_(f'{dataset}{name}{task}{held}{subset}'))]); more = np.random.default_rng([20261225, abs(hash_(f'{dataset}{name}{task}{held}{subset}'))])
    unseen = range(held, held + gap) if task == 'time' else ()
    everyone = [d for d in pop.donors if not (task == 'donor' and d in hidden)]; donors = everyone
    if n_train: donors = sorted(np.random.default_rng([7, subset, pop.donors.index(hidden[0])]).permutation(everyone)[:n_train].tolist())
    shown = lambda d, i: pop.has(d, i) and d in everyone and i not in unseen                           # cells that define the expression space
    seen = lambda d, i: shown(d, i) and d in donors                                                    # cells that the predictors may use
    sp_ = space(pop, {k for k in pop.rows if shown(*k)}, n_pcs=n_pcs, drop=drop); z = sp_['z']
    if n_cells: pop.rows = {k: few(r, n_cells, *k, subset) if seen(*k) else r for k, r in pop.rows.items()}
    Z = lambda d, i: z[pop.rows[d, i]]; samples = [k for k in pop.rows if seen(*k)]
    pairs = []                                                       # consecutive visible samples of one donor
    for d in donors:
        s = [i for i in range(T) if seen(d, i)]; pairs += [(d, a, b) for a, b in zip(s, s[1:])]
    data = ([Z(d, a) for d, a, _ in pairs], [Z(d, b) for d, _, b in pairs], [(at[a], at[b]) for _, a, b in pairs], [Z(d, a).mean(0) for d, a, _ in pairs])
    lab = labels(dataset) if mates or 'ot+batch' in kinds else {}
    def room(d, i):                                                  # average starting cells of the training donors of a donor's batch: a new donor is told exactly what they were told
        m = [Z(e, i).mean(0) for e in donors if lab[e] == lab[d] and seen(e, i)]; return np.mean(m, 0) if m else Z(d, i).mean(0)
    if 'ot+batch' in kinds: data = (*data[:3], [data[3], [room(d, a) for d, a, _ in pairs]])
    told = lambda d, i: np.stack([Z(d, i).mean(0), room(d, i)]) if 'ot+batch' in kinds else Z(d, i).mean(0)
    if list(kinds) == ['population']: fit = train_populations(*data, seeds, width, steps, lr, seed=int(rng.integers(1 << 30)))
    else: fit = train_fields(*data, kinds, seeds, width, steps, batch, lr, seed=int(rng.integers(1 << 30)), sigma=sigma)
    t_fit = time.time() - t_start; per = FEW_CELLS if len(samples) <= 150 else 20000 // len(samples)
    ref = np.sort(np.concatenate([rng.permutation(pop.rows[k])[:per] for k in samples]))
    states = States(z[ref], pop.state[ref]); chosen = pop.genes[sp_['pick']].tolist(); decode = lambda m: sp_['centre'] + sp_['load'] @ m
    markers = [g for g in MARKERS[f'{dataset}__{name}'] if g in chosen]; level = lambda d, i: np.asarray(sp_['full'][pop.rows[d, i]].mean(0)).ravel()
    pools = {}                                                       # other donors at one time
    def pool_at(j):
        if j not in pools:
            o = [e for e in donors if pop.has(e, j)]; pools[j] = Pool(o, [few(Z(e, j), FEW_CELLS, e, j) if len(o) > MANY else Z(e, j) for e in o]); states.keep(pools[j].cells)
        return pools[j]
    beside = {}                                                      # donors of the same batch at one time
    def beside_at(h, j):
        if (lab[h], j) not in beside:
            o = [e for e in donors if pop.has(e, j) and lab[e] == lab[h]]; beside[lab[h], j] = Pool(o, [Z(e, j) for e in o]) if o else None
            if o: states.keep(beside[lab[h], j].cells)
        return beside[lab[h], j]
    matched = {}
    def matched_at(i, j, who):
        if (i, j) not in matched: matched[i, j] = pairs_of([(Z(e, i), Z(e, j)) for e in who], rng)
        return matched[i, j]

    def context(d, i, j):
        src, tgt = Z(d, i), Z(d, j); mean = level(d, j)
        return dict(spread=spread(tgt), states=states, load=sp_['load'], centre=sp_['centre'], markers=[chosen.index(g) for g in markers], mean=mean, mix=states.mix([tgt]),
                    start=decode(src.mean(0)), before=level(d, i))

    records, kept, blocks, checks = [], {}, [], {}
    def book(say, method, parts, w, tgt, ctx, r, seed=-1, within=None, **more_): records.append(dict(say, method=method, seed=seed, **score(parts, w, tgt, ctx, r, within), **more_))
    def note(d, j, method, cells):
        if keep: kept[f'{d}|{pop.days[j]}|{method}'] = cells
    def observed(say, tgt, ctx):
        records.append(dict(say, method='observed', seed=-1, energy=0.0, wasserstein=0.0, composition=0.0, mix=[round(float(v), 4) for v in ctx['mix']],
                            expression=float(np.sqrt(np.mean((decode(tgt.mean(0)) - ctx['mean']) ** 2))), markers=[round(float(v), 4) for v in ctx['mean'][ctx['markers']]]))

    # ------------------------------------------------------------------------------------------------ hidden times
    if task == 'time':
        i, k = held - 1, held + gap; cases = [(d, j) for d in pop.donors for j in unseen if all(pop.has(d, t) for t in (i, j, k))]; line = None; path = {}
        for d, j in cases:
            src, nxt, tgt = Z(d, i), Z(d, k), Z(d, j); say = dict(donor=d, source=pop.days[i], target=pop.days[j]); ctx = context(d, i, j); a = (at[j] - at[i]) / (at[k] - at[i])
            guess = {'no change': ([src], None), 'average shift': ([src + a * (nxt.mean(0) - src.mean(0))], None), 'mix of neighbours': ([src, nxt], [1 - a, a]),
                     'paired interpolation': ([(1 - a) * src + a * nxt[partners(src, nxt, rng)]], None)}
            for method, (parts, w) in guess.items(): book(say, method, parts, w, tgt, ctx, rng); note(d, j, method, core.draw(parts, w, len(tgt), more) if keep else 0)
            if d not in path:                                        # follow the flow through all hidden times
                x, now, path[d] = src, i, {}
                for t in unseen: x = move(fit, x, src.mean(0), float(at[now]), float(at[t])); now = t; path[d][t] = x
            for (kind, s), cells in zip(fit['models'], path[d][j]):
                book(say, 'flow ' + kind, [cells], None, tgt, ctx, rng, s)
                if s == seeds[0]: note(d, j, 'flow ' + kind, cells)
            if extras:
                if line is None: line = linear_map(pairs_of([(Z(e, i), Z(e, k)) for e in donors if pop.has(e, i) and pop.has(e, k)], more))
                book(say, 'linear map', [src + a * line(src)], None, tgt, ctx, more)
            observed(say, tgt, ctx); note(d, j, 'observed', tgt)

    # ------------------------------------------------------------------------------------------------ new donors
    def inner(i, j):
        """Hide each training donor in turn: errors of its own cells (moved by the average shift, or unchanged) and of the other donors, and the distance between the two."""
        P = pool_at(j); both = [e for e in P.donors if pop.has(e, i)]; out = {}; mean = {(e, t): Z(e, t).mean(0) for e in both for t in (i, j)}
        total = sum(mean[e, j] - mean[e, i] for e in both); small = [few(c, INNER, 'inner', e, j) for e, c in zip(P.donors, P.cells)]; n = len(P.donors)
        for e in both:
            if len(both) < 2: break
            u = P.donors.index(e); o = [x for x in range(n) if x != u]; shift = (total - (mean[e, j] - mean[e, i])) / (len(both) - 1); a, b = Z(e, i), P.cells[u]
            within, own = spread(a), P.between[u, u]; poolw = P.between[np.ix_(o, o)].mean(); start = few(a, INNER, 'inner', e, i)
            ahead_, stay = (2 * np.mean([spread(start + s, small[x]) for x in o]) - within - poolw for s in (shift, 0))
            out[e] = [energy([a + shift], b, None, own), 2 * np.mean([P.between[u, x] for x in o]) - poolw - own, ahead_, energy([a], b, None, own), stay]
        return out

    if task == 'donor':
        for h in hidden:
            for i in range(T - 1):
                if not pop.has(h, i): continue
                src = Z(h, i); x, now = src, i
                for j in range(i + 1, T):
                    if j > i + 1 and not extras: break
                    x = move(fit, x, told(h, i), float(at[now]), float(at[j])); now = j; both = [e for e in donors if pop.has(e, i) and pop.has(e, j)]
                    if not pop.has(h, j) or not both: continue
                    tgt = Z(h, j); say = dict(donor=h, source=pop.days[i], target=pop.days[j]); P = pool_at(j); pool = P.cells; next_ = j == i + 1
                    shift = np.mean([Z(e, j).mean(0) - Z(e, i).mean(0) for e in both], 0); own = spread(tgt)
                    if next_:                                        # the next sample: all predictors, all scores
                        ctx = context(h, i, j); m = np.mean([p.mean(0) for p in pool], 0); near = [energy([Z(e, i)], src) for e in both]
                        guess = {'no change': ([src], None), 'average shift': ([src + shift], None), 'paired shift': ([src + nearest_shift(src, matched_at(i, j, both))], None),
                                 'most similar donor': ([Z(both[int(np.argmin(near))], j)], None), 'other donors': (pool, None), 'other donors, re-centred': ([p - m + src.mean(0) + shift for p in pool], None)}
                        for method, (parts, w) in guess.items():       # moving all donors by the same step leaves the distances between them as they are
                            book(say, method, parts, w, tgt, ctx, rng, within=P.within if method.startswith('other') else None); note(h, j, method, core.draw(parts, w, len(tgt), more) if keep else 0)
                        for (kind, s), cells in zip(fit['models'], x):
                            book(say, 'flow ' + kind, [cells], None, tgt, ctx, rng, s)
                            if s == seeds[0]: note(h, j, 'flow ' + kind, cells)
                        observed(say, tgt, ctx); note(h, j, 'observed', tgt)
                    if not extras: continue
                    if (i, j) not in checks: checks[i, j] = inner(i, j)
                    c = np.array(list(checks[i, j].values())); w = weight(c[:, 0].sum(), c[:, 1].sum(), c[:, 2].sum()) if len(c) else 0.5
                    if next_:
                        book(say, 'linear map', [src + linear_map(matched_at(i, j, both))(src)], None, tgt, ctx, more)
                        if len(both) > 10: book(say, 'five similar donors', [few(Z(both[q], j), FEW_CELLS, both[q], j) for q in np.argsort(near)[:5]], None, tgt, ctx, more)
                        for method, s, own_cells in [('mixture', -1, src + shift)] + [(f'mixture with flow {kind}', s, cells) for (kind, s), cells in zip(fit['models'], x) if kind in ('ot', 'population')]:
                            parts, ws, within = P.mixed_with(own_cells, w); book(say, method, parts, ws, tgt, ctx, more, s, within, weight=w)
                            if s <= seeds[0]: note(h, j, method, core.draw(parts, ws, len(tgt), more) if keep else 0)
                    if next_ and mates and beside_at(h, j):          # the new donor's batch mates among the training donors
                        Q = beside_at(h, j); book(say, 'batch mates', Q.cells, None, tgt, ctx, more, within=Q.within, donors=len(Q.donors)); mine = [('flow ' + kind, s, cells) for (kind, s), cells in zip(fit['models'], x)]
                        close = [e for e in Q.donors if pop.has(e, i)]
                        if close: moved = src + np.mean([Z(e, j).mean(0) - Z(e, i).mean(0) for e in close], 0); book(say, 'batch shift', [moved], None, tgt, ctx, more); mine.append(('batch shift', -1, moved))
                        for method, s, cells in mine: parts, ws, within = Q.mixed_with(cells, .5); book(say, 'half ' + method + ', half batch mates', parts, ws, tgt, ctx, more, s, within)
                    # errors of the single predictions and their distance to the other donors: enough for every mixture, for every step ahead
                    eb = P.error(tgt, own); wide = P.within; far = lambda c_: 2 * np.mean([spread(few(c_, INNER, 'far', h, i), few(p, INNER, 'inner', e, j)) for e, p in zip(P.donors, pool)]) - spread(c_) - wide
                    own_based = [('no change', -1, src), ('average shift', -1, src + shift)] + [('flow ' + kind, s, cells) for (kind, s), cells in zip(fit['models'], x) if kind != 'random']
                    blocks.append(dict(say, others=round(eb, 6), weight=round(w, 6), donors=len(both), parts=[dict(method=n_, seed=s, energy=round(energy([c_], tgt, None, own), 6), far=round(far(c_), 6)) for n_, s, c_ in own_based]))
    fits = []                                                        # how well do the models reproduce donors they were trained on?
    for d, i, j in [p for p in pairs if p[0] in donors[:check]]:
        src, tgt = Z(d, i)[rng.permutation(len(Z(d, i)))[:300]], Z(d, j); s = spread(tgt); say = dict(donor=d, source=pop.days[i], target=pop.days[j])
        fits.append(dict(say, method='no change', seed=-1, energy=energy([Z(d, i)], tgt, None, s)))
        for (kind, sd), cells in zip(fit['models'], move(fit, src, told(d, i), float(at[i]), float(at[j]))):
            fits.append(dict(say, method='flow ' + kind, seed=sd, energy=energy([cells], tgt, None, s)))
    tables = [dict(day=pop.days[j], donors=P.donors, between=np.round(P.between, 5).tolist(), targets={h: dict(own=round(spread(Z(h, j)), 5), cross=[round(spread(c, Z(h, j)), 5) for c in P.cells]) for h in hidden if pop.has(h, j)})
              for j, P in sorted(pools.items())] if tag == 'main' else []
    out = dict(dataset=dataset, population=name, task=task, held=label or str(held if task == 'donor' else pop.days[held]), gap=gap, tag=tag, clock=clock_kind, width=width,
               steps=steps, sigma=sigma, lr=lr, batch=batch, n_pcs=n_pcs, train_donors=len(donors), left_out=list(leave_out), dropped=list(drop), **(dict(hidden=hidden, batches={h: lab[h] for h in hidden}) if mates else {}), subset=subset, cells_per_sample=n_cells or 0, train_cells=int(sum(len(pop.rows[k]) for k in samples)),
               explained=sp_['explained'], states=states.names.tolist(), markers=markers, seconds_fit=round(t_fit, 1), seconds=round(time.time() - t_start, 1),
               records=records, ahead=blocks, checks=[dict(source=pop.days[i], target=pop.days[j], donors={e: np.round(v, 6).tolist() for e, v in c.items()}) for (i, j), c in checks.items()], pools=tables, fits=fits)
    folder = os.path.join(core.RESULTS, tag); os.makedirs(folder, exist_ok=True); stem = os.path.join(folder, name_of(dataset, name, task, out['held'], tag, clock_kind, width, steps, n_pcs, n_train, subset, sigma, lr, gap, n_cells))
    json.dump(out, open(stem + '.json.part', 'w')); os.replace(stem + '.json.part', stem + '.json')
    if keep:
        net = {f'net{q}': p.detach().numpy() for q, p in enumerate(fit['net'].parameters())} if 'ot' in kinds else {}
        np.savez(stem + '.npz', **{k: v.astype(np.float32) for k, v in kept.items()}, **net, scale=fit['scale'], models=[f'{k} {s}' for k, s in fit['models']], load=sp_['load'].astype(np.float32), centre=sp_['centre'].astype(np.float32), genes=np.array(chosen, dtype=str))
    return out


def name_of(dataset, name, task, held, tag, clock_kind, width, steps, n_pcs, n_train, subset, sigma, lr, gap, n_cells):
    return f'{dataset}_{name}_{task}_{held}'.replace(' ', '-') + ('' if tag == 'main' else f'_{clock_kind}_w{width}_s{steps}_pc{n_pcs}_n{n_train or 0}_r{subset}_g{sigma}_l{lr}') + (f'_gap{gap}' if gap > 1 else '') + (f'_c{n_cells}' if n_cells else '')


def finished(job):
    """Path of the result file of a job if it is already there."""
    b = inspect.signature(run).bind(**job); b.apply_defaults(); a = b.arguments; days = Population(a['dataset'], a['name']).days if a['task'] == 'time' else None
    held = a['label'] or str(a['held'] if days is None else days[a['held']])
    p = os.path.join(core.RESULTS, a['tag'], name_of(a['dataset'], a['name'], a['task'], held, *(a[k] for k in ('tag', 'clock_kind', 'width', 'steps', 'n_pcs', 'n_train', 'subset', 'sigma', 'lr', 'gap', 'n_cells'))) + '.json')
    return p if os.path.exists(p) else None


def hash_(s):
    h = 0
    for ch in s: h = (h * 31 + ord(ch)) % (2 ** 31)
    return h


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('job'); a.add_argument('--again', action='store_true', help='repeat a job whose result exists')
    a = a.parse_args(); torch.set_num_threads(1); j = json.loads(a.job)
    if not a.again and finished(j): print('exists', finished(j)); sys.exit()
    r = run(**j)
    print(r['dataset'], r['population'], r['task'], r['held'], r['tag'], 'fit', r['seconds_fit'], 's, all', r['seconds'], 's', flush=True)
