"""Figure 6: what the predictions say about the cell states and genes of a new donor."""

from panels import *
from answers import COURSE, VACCINE, mixes, rise, vaccine

t = collect.records('main')
S = Sheet(170, 199)
L = S.layer()
STATE = {
    'IPSC': ('Stem cells', '#5C78C9'),
    'MES': ('Mesoderm', '#3FA08B'),
    'CMES': ('Heart mesoderm', '#93B44A'),
    'PROG': ('Progenitors', '#EFB03C'),
    'CM': ('Heart muscle', '#C2264E'),
    'CF': ('Fibroblasts', '#8C6FB0'),
    'UNK': ('Unnamed', '#C6C9CE'),
}
WAY = ['flow ot', 'mixture', 'average shift', 'other donors']


# ---------- a: cell states of heart cells on the last day
S.letter(0, 3.2, 'a', 'Cell states')
icon(S, 'cardiac', 25.6, 2.2, 0.56)
S.text(28.4, 3.2, 'Heart cells, day 15', fontsize=8, fontweight='bold', color=dark(HUE['cardiac'], 0.72))
M, names = mixes('cardiac', 15, ['observed'] + WAY)
order = sorted([d for m, d in M if m == 'observed'], key=lambda d: M['observed', d][names.index('CM')])
stack = ['CM', 'PROG', 'CMES', 'MES', 'IPSC', 'UNK', 'CF']
X0, w = 9.5, 30.5
for k, m in enumerate(['observed'] + WAY):
    x = X0 + (w + 2) * k
    a = S.ax(x, 9.4, w, 25)
    base = np.zeros(len(order))
    for s in stack:
        v = np.array([M[m, d][names.index(s)] if (m, d) in M else np.nan for d in order])
        a.bar(range(len(order)), v, bottom=base, color=STATE[s][1], width=0.86, lw=0)
        base += v
    if k:
        v = np.array([M['observed', d][names.index('CM')] for d in order])
        a.step(np.arange(len(order) + 1) - 0.5, np.r_[v, v[-1]], where='post', color='white', lw=2.2)
        a.step(np.arange(len(order) + 1) - 0.5, np.r_[v, v[-1]], where='post', color=INK, lw=1.1)
    a.set_xlim(-0.6, len(order) - 0.4)
    a.set_ylim(0, 1)
    a.set_xticks([])
    [q.set_visible(False) for q in a.spines.values()]
    a.set_yticks([0, 0.5, 1], ['0', '50', '100'] if k == 0 else [])
    a.tick_params(length=0 if k else 2)
    S.text(
        x + w / 2,
        8.2,
        'Observed' if k == 0 else CALL[m],
        fontsize=8,
        fontweight='bold',
        ha='center',
        color=INK if k == 0 else dark(TILE[m], 0.8),
    )
S.fig.text(1.9 / S.w, 1 - 21.9 / S.h, 'Cells (%)', fontsize=8, rotation=90, ha='center', va='center')
x = X0
for s in stack:
    L.add_patch(Rectangle((x, 36.2), 2.2, 2.2, fc=STATE[s][1], ec='none'))
    x += 2.9 + width_of(S, S.text(x + 2.9, 38.1, STATE[s][0], fontsize=8)) + 2.5
L.plot([x, x + 3.4], [37.3, 37.3], color=INK, lw=1.2)
S.text(x + 4.2, 38.1, 'observed', fontsize=8)

# ---------- b: dopaminergic neurons of every line on the last day
y = 47.4
S.letter(0, y, 'b', 'Dopaminergic neurons (%)')
icon(S, 'nerve', 2.6, y + 4.1, 0.5)
S.text(6, y + 5.2, 'Nerve cells, day 52', fontsize=8, fontweight='bold', color=dark(HUE['nerve'], 0.72))
M, names = mixes('nerve', 52, ['observed', 'flow ot', 'mixture', 'other donors'])
side = 21.2
for k, m in enumerate(('flow ot', 'mixture', 'other donors')):
    x = 9.5 + (side + 2) * k
    a = bare(S.ax(x, y + 10.4, side, side), 'nerve', 0.08)
    a.set_xlim(-4, 100)
    a.set_ylim(-4, 100)
    a.set_xticks([0, 50, 100])
    a.set_yticks([0, 50, 100], ['0', '50', '100'] if k == 0 else [])
    ends(a)
    a.tick_params(length=1.5)
    S.text(x + side / 2, y + 9.2, CALL[m], fontsize=8, ha='center', color=dark(TILE[m], 0.8))
    a.plot([0, 100], [0, 100], color='white', lw=1.4, zorder=1)
    if M:
        who = [d for v, d in M if v == 'observed' and (m, d) in M]
        u, v = (100 * np.array([M[q, d][names.index('DA')] for d in who]) for q in ('observed', m))
        a.scatter(u, v, s=6, color=TILE[m], alpha=0.75, lw=0.2, edgecolors='white', zorder=3)
        print('dopaminergic', m, len(who), 'off by %.1f' % np.abs(u - v).mean(), 'r %.2f' % np.corrcoef(u, v)[0, 1])
S.text(9.5 + (3 * side + 4) / 2, y + 39, 'Observed', fontsize=8, ha='center')
S.fig.text(1.9 / S.w, 1 - (y + 10.4 + side / 2) / S.h, 'Predicted', fontsize=8, rotation=90, ha='center', va='center')

# ---------- c, d: changes of genes
HEAT = LinearSegmentedColormap.from_list('heat', ['#1C4E80', '#6FA3CF', '#F7F4EE', '#EE9A5B', '#B2341E'])


# ---------- c: interferon response of every volunteer in the nose
S.letter(85, y, 'c', 'Interferon response in the nose')
icon(S, 'nose', 87.4, y + 4.1, 0.5)
S.text(90, y + 5.2, 'Ciliated cells, 16 volunteers', fontsize=8, fontweight='bold', color=dark(HUE['nose'], 0.72))
Q = rise('nose', 'ciliated-cells')
who = [v for g in COURSE.values() for v in g]
days = [1, 3, 5, 7, 10, 14]
if Q:
    big = round(float(np.nanpercentile(np.abs(Q['observed']), 97)) * 2) / 2 or 0.5
    w = (170 - 93 - 6.6 - 3 * 1.4) / 4
    for k, m in enumerate(('observed', 'flow ot', 'mixture', 'other donors')):
        x = 93 + (w + 1.4) * k
        a = S.ax(x, y + 10.4, w, side)
        a.set_facecolor('#c9ccd1')
        a.imshow(Q[m].reindex(index=days, columns=who), aspect='auto', cmap=HEAT, vmin=-big, vmax=big)
        a.set_xticks([])
        a.set_yticks(range(6), days if k == 0 else [])
        a.tick_params(length=0, pad=1.2)
        [q.set_visible(False) for q in a.spines.values()]
        [a.axhline(u, color='white', lw=0.4) for u in np.arange(0.5, 5)]
        [a.axvline(u, color='white', lw=1.4) for u in (5.5, 8.5)]
        S.text(x + w / 2, y + 9.2, {'observed': 'Observed', 'flow ot': 'Flow'}.get(m, CALL.get(m, m)), fontsize=8, ha='center', color=INK if m == 'observed' else dark(TILE[m], 0.8))
        for at, mark in ((2.5, 'S'), (7, 'T'), (12, 'A')):
            S.text(x + w * (at + 0.5) / 16, y + 10.4 + side + 3.2, mark, fontsize=8, ha='center')
        z = Q[m].reindex(index=days, columns=who).to_numpy()
        ok = np.isfinite(z) & np.isfinite(Q['observed'].reindex(index=days, columns=who).to_numpy())
        print('nose', m, 'r %.2f' % np.corrcoef(z[ok], Q['observed'].reindex(index=days, columns=who).to_numpy()[ok])[0, 1], 'mean day 3, 5:', np.round(np.nanmean(z[1:3], 1), 2))
    S.text(93 + 2 * w + 2.1, y + 39, 'S: sustained, T: transient, A: abortive infection', fontsize=8, ha='center')
    S.fig.text(87 / S.w, 1 - (y + 10.4 + side / 2) / S.h, 'Day', fontsize=8, rotation=90, ha='center', va='center')
    a = S.ax(165, y + 10.4, 1.7, side, off=True)
    a.imshow(HEAT(np.linspace(1, 0, 256))[:, None, :3], aspect='auto', extent=(0, 1, -big, big), interpolation='bilinear')
    for v in (-big, 0, big):
        S.text(167.2, y + 10.4 + side * (big - v) / (2 * big) + (2.2 if v > 0 else 0.1 if v < 0 else 1), f'{v:+g}'.replace('-', '−')[:2] if v else '0', fontsize=8)

# ---------- d: genes of monocytes a day after the second dose
y = 93
found = vaccine()
S.letter(0, y, 'd', 'Vaccine response in monocytes')
if found:
    R, pick = found
    print('shown', pick)
    top = np.nanpercentile(
        np.abs([np.nanmean(R[d]['change']['observed'][:, list(R[d]['genes']).index(g)]) for d in R for g in pick]), 95
    )
    top = round(top * 2) / 2
    X, unit = 14.5, (170 - 14.5 - 9.6 - 6 * 1.2 - 5) / (4 * sum(len(r['who']) for r in R.values()))
    h = 3.05
    for d, _ in VACCINE:
        r = R[d]
        n = len(r['who'])
        w = unit * n
        at = [list(r['genes']).index(g) for g in pick]
        name = X
        icon(S, d, name + 2, y + 4.1, 0.5)
        S.text(name + 5, y + 5.2, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
        for m in ('observed', 'flow ot', 'mixture', 'other donors'):
            v = r['change'][m][:, at].T
            a = S.ax(X, y + 13, w, h * len(pick))
            a.set_facecolor('#c9ccd1')
            a.imshow(v, aspect='auto', cmap=HEAT, vmin=-top, vmax=top)
            a.set_xticks([])
            a.set_yticks(
                range(len(pick)), [symbol(g) for g in pick] if X == 14.5 else [], fontstyle='italic', fontsize=8
            )
            a.tick_params(length=0, pad=1.2)
            [q.set_visible(False) for q in a.spines.values()]
            for u in np.arange(0.5, n - 1):
                a.axvline(u, color='white', lw=0.4)
            for u in np.arange(0.5, len(pick) - 1):
                a.axhline(u, color='white', lw=0.4)
            heads(
                S,
                y + 12,
                [
                    (
                        X + w / 2,
                        {'observed': 'Observed', 'flow ot': 'Flow'}.get(m, CALL.get(m, m)),
                        INK if m == 'observed' else dark(TILE[m], 0.8),
                    )
                ],
                8,
            )
            X += w + 1.2
        X += 5
    a = S.ax(161.8, y + 13, 1.7, h * len(pick), off=True)
    a.imshow(
        HEAT(np.linspace(1, 0, 256))[:, None, :3], aspect='auto', extent=(0, 1, -top, top), interpolation='bilinear'
    )
    for v in (-top, 0, top):
        S.text(
            164.5,
            y + 13 + h * len(pick) * (top - v) / (2 * top) + (1.9 if v > 0 else 0.1 if v < 0 else 0.8),
            f'{v:+g}'.replace('-', '−') if v else '0',
            fontsize=8,
        )



# ---------- e, f: every data set
y = 152.6
X0, CW = 27.5, (170 - 27.5) / 9
WAYS = ['average shift', 'most similar donor', 'other donors', 'mixture', 'flow ot']
S.letter(0, y - 4.4, 'e', 'Correlation')
S.letter(0, y + 21.6, 'f', 'Wrong state')
for k, d in enumerate(SETS):
    x = X0 + CW * k
    w = CW - 1.6
    lines(S, x + w / 2, y - 1, TIGHT[d], middle=False, fontsize=8, ha='center', fontweight='bold', color=dark(HUE[d], 0.72))
    h = t[(t.dataset == d) & (t.task == 'donor')]
    for row, (score, lims, ticks, names_) in enumerate(
        (
            ('genes', (-0.12, 1.02), (0, 1), ('0', '1')),
            ('composition', (0, 0.5), (0, 0.5), ('0', '50%')),
        )
    ):
        yy = y + 24 * row
        a = S.ax(x, yy, w, 17)
        a.set_ylim(len(WAYS) - 0.5, -0.5)
        a.set_xlim(*lims)
        a.set_yticks([])
        a.spines['left'].set_visible(False)
        a.set_xticks(ticks, names_)
        [a.axhspan(j - 0.43, j + 0.43, color=light(HUE[d], 0.08), lw=0, zorder=0) for j in range(len(WAYS))]
        if row:
            ends(a)
        for j, m in enumerate(WAYS):
            if k == 0:
                L.add_patch(FancyBboxPatch((0.9, yy + 3.4 * (j + 0.5) - 0.8), 1.6, 1.6, boxstyle='round,pad=.2,rounding_size=.5', fc=TILE[m], ec='none'))
                S.text(4.2, yy + 3.4 * (j + 0.5) + 0.95, CALL[m], fontsize=8)
            # populations with a single state have no mix
            some = h[(h.method == m) & ~(h.population.isin(['NK cells', 'ciliated cells']) & (score == 'composition'))]
            z = some.groupby(['donor', 'population'])[score].mean().groupby('donor').mean().dropna()
            if len(z):
                rng = np.random.default_rng(3)
                a.scatter(z.clip(*lims), j + rng.uniform(-0.24, 0.24, len(z)) * (len(z) > 3), s=3.2 if len(z) > 30 else 6, color=TILE[m], alpha=0.65, lw=0, zorder=2)
                a.plot([z.mean()] * 2, [j - 0.42, j + 0.42], color=INK, lw=1.6, zorder=3)
S.save('figure6')
