"""Figure 5: a mixture of the donor's own cells and the other donors."""

from panels import *

S = Sheet(170, 160.2)
L = S.layer()
main = collect.records('main')
X0, GAP = 9.5, 2.1
CW = (170 - X0 - 8 * GAP) / 9
col = lambda k: X0 + (CW + GAP) * k


def per_donor(t, method, by):
    """Summed error of every donor under every condition."""
    return t[t.method == method].groupby([*by, 'donor']).energy.sum()


# ---------- a: error of the mixture for every share of own cells
S.letter(0, 3.2, 'a', 'Every share of own cells')
grid, E, K = collect.mixing()
lim = np.log2([0.065, 5])
tk = [0.1, 0.2, 0.5, 1, 2, 5]
for i, d in enumerate(SETS):
    x = col(i)
    a = bare(S.ax(x, 10, CW, 24), d, 0.09)
    a.set_xlim(0, 1)
    a.set_ylim(lim)
    a.set_yticks(np.log2(tk), [f'{v:g}' for v in tk] if i == 0 else [])
    a.set_xticks([0, 1], ['0', '100'])
    ends(a)
    a.tick_params(length=1.5)
    [a.axhline(np.log2(v), color='white', lw=1.6 if v == 1 else 0.6, zorder=1) for v in tk]
    S.text(x, 8.3, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    m = (K.dataset == d).to_numpy()
    if not m.any():
        continue
    e = pd.DataFrame(E[m]).groupby([K.population[m].to_numpy(), K.donor[m].to_numpy()]).sum()
    one = np.log2(e.div(e[0], axis=0)).groupby(level=1).mean()
    mean = one.mean().to_numpy()
    for v in one.to_numpy():
        a.plot(grid, v, color=ramp(d)(0.45), lw=0.5, alpha=0.6, zorder=2)
    a.plot(grid, mean, color=ramp(d)(0.88), lw=2, zorder=4)
    k = int(mean.argmin())
    a.scatter([grid[k]], [mean[k]], s=24, color='white', edgecolors=ramp(d)(0.88), lw=1.3, zorder=5, clip_on=False)
    h, _ = np.histogram(K.weight[m], bins=np.linspace(0, 1, 21))
    a.bar(np.linspace(0.025, 0.975, 20), h / h.max() * 0.8, bottom=lim[0], width=0.042, color=HUE[d], lw=0, zorder=3)
S.fig.text(1.9 / S.w, 1 - 22 / S.h, 'Error / other donors', fontsize=8, rotation=90, ha='center', va='center')
S.text(col(4) + CW / 2, 40.6, 'Share of own cells, shifted (%)', fontsize=8, ha='center')

# ---------- b: one to six samples ahead
y = 50.4
S.letter(0, y, 'b', 'Further ahead')
f = collect.ahead('main')
day = {d: {v: k for k, v in enumerate(sorted(set(g.source) | set(g.target)))} for d, g in f.groupby('dataset')}
f['far'] = [day[d][b] - day[d][a] for d, a, b in zip(f.dataset, f.source, f.target)]
for px, word in ((9.5, 'Mixture / other donors'), (59.5, 'Share of own cells (%)')):
    share = px > 20
    a = S.ax(px, y + 6, 40, 38)
    a.set_xlim(0.7, 6.3)
    a.set_xticks(range(1, 7))
    a.set_xlabel('Samples ahead')
    if share:
        a.set_ylim(0, 100)
        a.set_yticks([0, 25, 50, 75, 100])
    else:
        a.set_ylim(np.log2(0.09), np.log2(1.3))
        a.set_yticks(np.log2([0.1, 0.2, 0.5, 1]), ['0.1', '0.2', '0.5', '1'])
        a.axhline(0, color=HAIR, lw=1, zorder=1)
    S.text(px, y + 4.2, word, fontsize=8, fontweight='bold')
    for d, g in f.groupby('dataset'):
        q = g[g.method.isin(['other donors', 'mixture: average shift'])].groupby(['far', 'population', 'method']).energy.sum().unstack()
        v = np.log2(q['mixture: average shift'] / q['other donors']).groupby(level=0).mean() if not share else 100 * g.groupby('far').weight.mean()
        a.plot(v.index, v, color=HUE[d], lw=1.5, marker='o', ms=3.6, mec='white', mew=0.5, zorder=3)
x0, yy = 0.5, y + 55.8
for k, d in enumerate(SETS):
    x = x0 + 20 * (k % 5)
    icon(S, d, x + 1.6, yy + 4.2 * (k // 5) - 0.8, 0.46)
    S.text(x + 3.9, yy + 4.2 * (k // 5), FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))

# ---------- c: number of training donors, heart cells
S.letter(104, y, 'c', 'Number of donors')
icon(S, 'cardiac', 116, y + 3.2, 0.56)
S.text(118.8, y + 4.2, 'Heart cells', fontsize=8, fontweight='bold', color=dark(HUE['cardiac'], 0.72))
t = collect.records('curve', keys=('dataset', 'population', 'task', 'held', 'train_donors', 'subset'))
g = main[(main.dataset == 'cardiac') & (main.task == 'donor')].assign(train_donors=18, subset=0)
LINES = ['average shift', 'most similar donor', 'other donors', 'mixture', 'flow ot']
a = bare(S.ax(114, y + 6, 31, 38), 'cardiac', 0.07)
a.set_xscale('log', base=2)
ticks = [1, 2, 4, 8, 12, 18]
a.set_xlabel('Training donors')
a.set_ylabel('Error, summed over days')
a.set_yticks([0, 5, 10, 15])
if len(t):
    full = pd.concat([t, g])
    full = full[full.method.isin(LINES)]
    last_ = []
    for m in LINES:
        q = (
            per_donor(full, m, ['train_donors', 'subset'])
            .groupby(['train_donors', 'donor'])
            .mean()
            .unstack(0)
            .dropna()
        )
        if len(q):
            q = q.mean()
            a.plot(q.index, q, color=TILE[m], lw=1.8, marker='o', ms=4, mec='white', mew=0.6, zorder=3)
            last_.append([float(q.iloc[-1]), m])
    a.set_xticks(ticks, [str(v) for v in ticks])
    a.minorticks_off()
    a.set_xlim(0.88, 20.5)
    a.set_ylim(0, None)
    hi = a.get_ylim()[1]
    last_.sort()
    last = -1
    for q, m in last_:
        yy = max(q / hi * 38, last + 3.2)
        last = yy
        S.text(146, y + 44 - yy + 0.8, CALL[m], fontsize=8, color=dark(TILE[m], 0.8))

# ---------- d: training donors against cells, naive T cells
y = 119.4
S.letter(0, y, 'd', 'Donors and cells')
icon(S, 'tcell', 36.6, y - 1.1, 0.56)
S.text(39.4, y - 0.1, 'Naive T cells', fontsize=8, fontweight='bold', color=dark(HUE['tcell'], 0.72))
t = collect.records('size', keys=('dataset', 'population', 'task', 'held', 'train_donors', 'cells_per_sample'))
t['size'] = t.train_donors.where(t.train_donors <= 64, 999)
by = ['size', 'cells_per_sample']
whole = t.groupby(by).held.nunique().unstack() == t.held.nunique()                    # every group of donors was hidden once
other = per_donor(t, 'other donors', by)
for k, m in enumerate(('mixture', 'flow ot')):
    v = np.exp(np.log(per_donor(t, m, by) / other).groupby(by).mean()).unstack().where(whole).T        # rows: cells, columns: donors
    n, nc = v.shape
    cw, ch = 44 / nc, 21 / n
    x = 9.5 + 46.5 * k
    S.text(x + 22, y + 4.6, f'{CALL[m]} / other donors', fontsize=8, fontweight='bold', ha='center', color=dark(TILE[m], 0.8))
    for i in range(n):
        for j in range(nc):
            z = v.iloc[n - 1 - i, j]
            box = (x + cw * j + 0.15, y + 5.6 + ch * i + 0.15)
            there = np.isfinite(z)
            L.add_patch(FancyBboxPatch(box, cw - 0.3, ch - 0.3, boxstyle='round,pad=0,rounding_size=.5', fc=tint(z) if there else '#f1f1ee', ec='none'))
            if there:
                S.text(x + cw * (j + 0.5), y + 5.6 + ch * (i + 0.5) + 0.8, f'{z:.2f}', fontsize=8, ha='center', color=ink(z))
        if k == 0:
            S.text(x - 0.8, y + 5.6 + ch * (i + 0.5) + 0.8, str(v.index[n - 1 - i]), fontsize=8, ha='right')
    for j in range(nc):
        S.text(x + cw * (j + 0.5), y + 29.8, 'all' if v.columns[j] == 999 else str(v.columns[j]), fontsize=8, ha='center')
    S.text(x + 22, y + 33.4, 'Training donors', fontsize=8, ha='center')
S.fig.text(1.9 / S.w, 1 - (y + 16.1) / S.h, 'Cells per sample', fontsize=8, rotation=90, ha='center', va='center')

# ---------- e: what a network adds to the mixture
S.letter(104, y, 'e', 'Flow matching in the mixture')
a = S.ax(120.4, y + 5.6, 27.6, 26)
a.set_xlim(np.log2(0.75), np.log2(1.38))
a.set_ylim(len(SETS), 0)
a.axvspan(np.log2(0.75), 0, color=light(LOWER, 0.10), lw=0)
a.axvspan(0, np.log2(1.38), color=light(HIGHER, 0.10), lw=0)
a.axvline(0, color=INK, lw=0.8)
a.set_yticks([])
a.spines['left'].set_visible(False)
a.set_xticks(np.log2([0.8, 1, 1.2]), ['0.8', '1', '1.2'])
a.set_xlabel('Error: mixture with flow / mixture')
rh = 26 / len(SETS)
for k, d in enumerate(SETS):
    yy = y + 5.6 + rh * (k + 0.5)
    S.text(104, yy + 0.9, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    g = main[(main.dataset == d) & (main.task == 'donor')]
    if not len(g):
        continue
    s = collect.summary(collect.ratios(g, 'mixture with flow ot', 'mixture')[0])
    if s['n'] > 3:
        a.plot(np.clip(np.log2([s['low'], s['high']]), *a.get_xlim()), [k + 0.5] * 2, color=HUE[d], lw=1.8, solid_capstyle='butt', zorder=3)
    a.scatter([np.log2(s['ratio'])], [k + 0.5], s=20, color=HUE[d], edgecolors='white', lw=0.6, zorder=4)
    S.text(149.2, yy + 0.9, f"{s['ratio']:.2f}" + (f" ({s['low']:.2f}–{s['high']:.2f})" if s['n'] > 3 else ''), fontsize=8)
S.save('figure5')
