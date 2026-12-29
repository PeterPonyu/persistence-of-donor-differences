"""Figures of the Supporting Information:  python figs.py [results genes ahead settings check simulation]"""

from panels import *
from cells import paths, genes as heat, atlas, populations

t = collect.records('main')
NAME = {
    'fibroblasts': 'Fibroblasts',
    'keratinocytes': 'Keratinocytes',
    'myeloid': 'Myeloid cells',
    'lymphoid': 'Lymphoid cells',
    'all cells': 'All cells',
    'naive': 'Naive T cells',
    'memory': 'Memory T cells',
    'monocytes': 'Monocytes',
    'T cells': 'T cells',
    'NK cells': 'NK cells',
    'B cells': 'B cells',
    'ciliated cells': 'Ciliated cells',
    'secretory cells': 'Secretory cells',
    'lymphocytes': 'Lymphocytes',
}
EACH = [(d, c) for d in SETS for c in collect.POPS[d]]


def results():
    """Every cell population: error of flow matching relative to the simple reference, for hidden times and for new
    donors.
    """
    row = 6.3
    S = Sheet(170, 8.4 + row * len(EACH) + 9.6)
    for q, (task, x, left, w, word, span, ticks) in enumerate(
        (
            ('time', 0, 32.5, 41, 'Hidden time', (0.5, 3.6), (0.5, 1, 2)),
            ('donor', 101.4, 0, 45.6, 'New donor', (0.035, 6), (0.05, 0.2, 1, 5)),
        )
    ):
        ref = collect.REF[task]
        S.letter(x, 3.2, 'ab'[q], word)
        a = S.ax(x + left, 8.4, w, row * len(EACH))
        lo, hi = np.log2(span)
        a.set_xlim(lo, hi)
        a.set_ylim(len(EACH), 0)
        a.axvspan(lo, 0, color=light(LOWER, 0.10), lw=0)
        a.axvspan(0, hi, color=light(HIGHER, 0.10), lw=0)
        a.axvline(0, color=INK, lw=0.8, zorder=2)
        a.set_yticks([])
        a.spines['left'].set_visible(False)
        a.set_xticks(np.log2(ticks), [f'{v:g}' for v in ticks])
        a.set_xlabel(f'Error: flow matching / {CALL[ref].lower()}')
        one = x + left - lo / (hi - lo) * w
        for side, s_, c in ((-1, 'flow better', LOWER), (1, CALL[ref].lower() + ' better', HIGHER)):
            S.text(one + side * 1.6, 7.2, s_, fontsize=8, ha='right' if side < 0 else 'left', color=dark(c, 0.85))
        for k, (d, c) in enumerate(EACH):
            y = 8.4 + row * (k + 0.5)
            first = collect.POPS[d][0] == c
            if k and first:
                a.axhline(k, color='white', lw=2, zorder=1.5)
            if q == 0:
                one_ = c == 'all cells'
                tc = dict(color=dark(HUE[d], 0.72), fontweight='bold')
                if first:
                    icon(S, d, 5.2, y + (0.4 if not one_ else 0), 0.72)
                if not one_ and k and EACH[k - 1][0] == d and (k == 1 or EACH[k - 2][0] != d):
                    S.text(5.4, y + 0.9, FULL[d], fontsize=8, ha='center', **tc)
                S.text(
                    11.6,
                    y + 0.9,
                    FULL[d] if one_ else NAME[c].replace(' T cells', '') if d == 'tcell' else NAME[c],
                    fontsize=8,
                    **(tc if one_ else {}),
                )
            g = t[(t.dataset == d) & (t.population == c) & (t.task == task)]
            if not len(g):
                continue
            v, _ = collect.ratios(g, 'flow ot', ref)
            s = collect.summary(v)
            v = np.clip(v / np.log(2), lo, hi)
            many = len(v) > 40
            mm = (hi - lo) / w
            # dots below, mean with its interval above
            up, low = k + 0.24, k + 0.65
            a.scatter(
                v,
                low + swarm(v / mm, 1.9, 0.75 if many else 1.05) / row * 0.8,
                s=3.4 if many else 7,
                color=HUE[d],
                lw=0.25,
                edgecolors='white',
                zorder=3,
            )
            if 'low' in s and s['n'] > 3:
                a.plot(np.log2([s['low'], s['high']]), [up] * 2, color=INK, lw=1.6, zorder=5, solid_capstyle='butt')
            a.scatter([np.log2(s['ratio'])], [up], marker='D', s=15, color='white', edgecolors=INK, lw=1, zorder=6)
            S.text(
                x + left + w + 1.3,
                y + 0.9,
                f"{s['ratio']:.2f}" + (f" ({s['low']:.2f}–{s['high']:.2f})" if s['n'] > 3 else ''),
                fontsize=8,
            )
    S.save('figureS_results')


SHOWN = {
    ('wound', 'keratinocytes'): ['KRT6A', 'KRT16', 'KRT1', 'KRT10', 'MKI67'],
    ('wound', 'myeloid'): ['IL1B', 'CXCL8', 'CD163', 'CD207', 'APOE'],
    ('wound', 'lymphoid'): ['CD69', 'GZMB', 'IFNG', 'IL7R', 'HSPA1A'],
    ('tcell', 'memory'): ['CCR7', 'IL7R', 'IL2RA', 'MKI67', 'GZMB'],
}
SHOWN |= {('nose', 'secretory cells'): ['ISG15', 'IFI6', 'IFIT1', 'MX1', 'CXCL10'], ('nose', 'lymphocytes'): ['ISG15', 'IFI6', 'MX1', 'GZMB', 'MKI67']}
for d in ('blood', 'vaccine', 'trial'):
    SHOWN.update(
        {
            (d, 'T cells'): ['ISG15', 'IFI44L', 'CCR7', 'GZMK', 'MKI67'],
            (d, 'NK cells'): ['ISG15', 'IFI44L', 'GNLY', 'FCGR3A', 'XCL1'],
            (d, 'B cells'): ['ISG15', 'IFI44L', 'MS4A1', 'CD27', 'IGHM'],
        }
    )


def genes():
    """Paths of the donors and genes over time in the cell populations that Figure 2 does not show in this way."""
    H = 22.4
    S = Sheet(170, (len(SHOWN) + 1) // 2 * (H + 1.4) - 0.8)
    L = S.layer()
    for k, (d, c) in enumerate(SHOWN):
        x, y = (k % 2) * 85.8, 0.2 + (k // 2) * (H + 1.4)
        card(L, x, y, 84.2, H, fc=light(HUE[d], 0.06), z=0)
        L.add_patch(Rectangle((x, y + 1.4), 1.1, H - 2.8, fc=HUE[d], ec='none', zorder=1))
        S.text(x + 3.2, y + 4.9, 'abcdefghijklmnop'[k], fontsize=10, fontweight='bold')
        word = {'naive': 'naive', 'memory': 'memory'}.get(c, NAME[c] if c in ('T cells', 'NK cells', 'B cells') else NAME[c].lower())
        S.text(x + 7.6, y + 4.7, f'{FULL[d]}: {word}', fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
        if c not in populations(d):
            continue
        paths(S.ax(x + 2.6, y + 6.2, 38, H - 7.4, off=True), d, c)
        g = [v for v in SHOWN[d, c] if v in list(atlas(d, c)['genes'])]
        h = (H - 9.6) / len(g)
        heat(S.ax(x + 55, y + 5, 28, H - 9.6), d, c, g, h)
        S.text(x + 53.6, y + H - 1.3, {'tcell': 'Hour', 'vaccine': 'Visit'}.get(d, 'Day'), fontsize=8, ha='right')
    S.save('figureS_genes')


def ahead_():
    """Every population: errors for every starting time and every later target, relative to the other donors."""
    S = Sheet(170, 4.6 + 6 * 34 - 1)
    L = S.layer()
    f = collect.ahead('main')
    w = 41.3
    m = 'average shift'
    for px, word, corner in (
        (28, 'flow matching / other donors', [(0, 0), (1, 0), (1, 1)]),
        (84, 'own cells, shifted / other donors', [(0, 0), (0, 1), (1, 1)]),
    ):
        L.add_patch(Polygon([(px + 2.6 * u, 0.8 + 2.6 * v) for u, v in corner], fc='#59616b', ec='none'))
        S.text(px + 3.8, 3.2, word, fontsize=8)
    bar(S, 146, 1.2, 18, BALANCE, [(0, '0.17'), (1, '6')])
    spots = [
        [('wound', c) for c in collect.POPS['wound']],
        [('cardiac', 'all cells'), ('tcell', 'naive'), ('tcell', 'memory'), ('endoderm', 'all cells')],
        [('blood', c) for c in collect.POPS['blood']],
        [('vaccine', c) for c in collect.POPS['vaccine']],
        [('nose', c) for c in collect.POPS['nose']] + [('nerve', 'all cells')],
        [('trial', c) for c in collect.POPS['trial']],
    ]
    for r, line in enumerate(spots):
        for k, (d, c) in enumerate(line):
            x, y = 42.9 * k, 4.6 + 34 * r
            icon(S, d, x + 2.3, y + 2.2, 0.54)
            S.text(
                x + 5.3,
                y + 3.2,
                FULL[d] if c == 'all cells' else f'{NAME[c]}',
                fontsize=8,
                fontweight='bold',
                color=dark(HUE[d], 0.72),
            )
            g = f[(f.dataset == d) & (f.population == c)]
            if not len(g):
                continue
            q = g.pivot_table(index=['donor', 'source', 'target'], columns='method', values='energy').dropna(
                subset=['flow ot', 'other donors', m]
            )
            e = q.groupby(['source', 'target']).sum()
            square(
                S,
                L,
                x,
                y + 4.8,
                w,
                d,
                (e['flow ot'] / e['other donors']).to_dict(),
                (e[m] / e['other donors']).to_dict(),
                sorted(set(g.source) | set(g.target)),
                high=28.2,
            )
    S.save('figureS_ahead')


def settings():
    """Main comparisons under other settings, with other measures of error, and with another kind of network."""
    S = Sheet(170, 170)
    L = S.layer()
    K = ('dataset', 'population', 'task', 'held', 'gap')
    base = dict(clock='even', width=256, steps=10000, n_pcs=30, sigma=0.0, lr=0.001)
    q = collect.records('settings', keys=(*K, *base))
    second, control, without = (collect.records(v) for v in ('population', 'control', 'without'))
    ROWS = [
        ('Main analysis', None),
        ('10 axes', dict(n_pcs=10)),
        ('50 axes', dict(n_pcs=50)),
        ('Time in days', dict(clock='days')),
        ('Logarithm of time', dict(clock='log')),
        ('64 units per layer', dict(width=64)),
        ('512 units per layer', dict(width=512)),
        ('3,000 steps', dict(steps=3000)),
        ('Lower learning rate', dict(lr=0.0003)),
        ('Added noise', dict(sigma=0.1)),
        ('No sex, HLA, receptor genes', control),
        ('Without two volunteers', without),
        ('Second network', second),
        ('Wasserstein distance', 'wasserstein'),
        ('Average expression', 'expression'),
        ('Cell-state mix', 'composition'),
    ]
    h, left = 5.3, 36
    cw = (170 - left - 2.6) / 2 / len(SETS)
    for i, (task, x, word) in enumerate(
        (
            ('time', left, 'Hidden time: flow matching / average shift'),
            ('donor', 170 - len(SETS) * cw, 'New donor: flow matching / other donors'),
        )
    ):
        S.letter(0 if i == 0 else x, 3.2, 'ab'[i])
        S.text(5 if i == 0 else x + 5, 3.2, word, fontsize=8, fontweight='bold')
        for k, d in enumerate(SETS):
            S.fig.text((x + cw * (k + 0.5)) / S.w, 1 - 22 / S.h, FULL[d], fontsize=8, rotation=90, ha='center', va='bottom', fontweight='bold', color=dark(HUE[d], 0.72))
        for j, (name, what) in enumerate(ROWS):
            y = 23 + h * j + (1.6 if j else 0) + (1.6 if j > 9 else 0) + (1.6 if j > 12 else 0)
            if i == 0:
                S.text(0, y + h / 2 + 0.85, name, fontsize=8, fontweight='normal' if j else 'bold')
            for k, d in enumerate(SETS):
                one = lambda v: v[(v.dataset == d) & (v.task == task)]
                method, score = 'flow ot', 'energy'
                if what is None or isinstance(what, str):
                    g = one(t)
                    score = what or 'energy'
                elif isinstance(what, dict):
                    g = one(q)
                    for a, v in {**base, **what}.items():
                        g = g[g[a] == v]
                else:
                    g = one(what)
                    method = 'flow population' if what is second else 'flow ot'
                # only if all cell populations were calculated
                if set(g.population) != set(collect.POPS[d]):
                    g = g[:0]
                tile = lambda **s: L.add_patch(
                    FancyBboxPatch(
                        (x + cw * k + 0.3, y + 0.3), cw - 0.6, h - 0.6, boxstyle='round,pad=0,rounding_size=.6', **s
                    )
                )
                mid = dict(fontsize=8, ha='center')
                if not len(g) or method not in set(g.method):
                    tile(fc='#f6f6f4', ec='none')
                    S.text(x + cw * (k + 0.5), y + h / 2 + 0.95, '–', color=SOFT, **mid)
                    continue
                if score == 'composition':                             # populations with a single published state have no mix
                    g = g[~g.population.isin(['NK cells', 'ciliated cells'])]
                s = collect.summary(collect.ratios(g, method, collect.REF[task], score)[0])
                sure = s['n'] > 3 and (s['low'] > 1 or s['high'] < 1)
                tile(fc=tint(s['ratio']), ec=INK if j == 0 else 'none', lw=0.9)
                S.text(
                    x + cw * (k + 0.5),
                    y + h / 2 + 0.85,
                    f"{s['ratio']:.2f}",
                    color=ink(s['ratio']),
                    fontweight='bold' if sure else 'normal',
                    **mid,
                )
    key(S, L, 0.8, 122.6, 30, text=('lower', 'higher error'))
    y = 121.6
    for i, (task, x, lim, z) in enumerate(
        (('time', 47.6, (0.4, 4.2), [0.5, 1, 2, 4]), ('donor', 116.4, (0.05, 4.6), [0.1, 0.3, 1, 3]))
    ):
        S.letter(x - 11.6, y, 'cd'[i])
        S.text(
            x - 6.6,
            y,
            'Second network, ' + {'time': 'hidden time', 'donor': 'new donor'}[task],
            fontsize=8,
            fontweight='bold',
        )
        a = S.ax(x, y + 2.6, 53.6, 36)
        lim = np.log2(lim)
        a.set_facecolor('#f7f6f3')
        [v.set_visible(False) for v in a.spines.values()]
        a.set_xlim(lim)
        a.set_ylim(lim)
        a.plot(lim, lim, color='white', lw=1.4, zorder=1)
        a.axhline(0, color='white', lw=1.4, zorder=1)
        a.axvline(0, color='white', lw=1.4, zorder=1)
        ref = collect.REF[task]
        for d in SETS:
            u, v = second[(second.dataset == d) & (second.task == task)], t[(t.dataset == d) & (t.task == task)]
            if len(u) and len(v):
                w = pd.concat(
                    [collect.ratios(v, 'flow ot', ref)[0], collect.ratios(u, 'flow population', ref)[0]], axis=1
                ).dropna().to_numpy() / np.log(2)
                a.scatter(
                    *np.clip(w, lim[0] + 0.03, lim[1] - 0.03).T,
                    s=11 if len(w) < 40 else 6,
                    color=HUE[d],
                    edgecolors='white',
                    lw=0.3,
                    zorder=3,
                )
        a.set_xticks(np.log2(z), [f'{v:g}' for v in z])
        a.set_yticks(np.log2(z), [f'{v:g}' for v in z])
        a.set_xlabel('Flow matching')
        a.set_ylabel('Second network')
    for i, d in enumerate(SETS):
        yy = 134.4 + 3.9 * i
        L.add_patch(Circle((2.2, yy - 0.9), 0.9, fc=HUE[d], ec='none'))
        S.text(4.6, yy, FULL[d], fontsize=8)
    S.save('figureS_settings')


def check():
    """What the training donors alone say about the better source for a new donor, and strategies that build on it."""
    S = Sheet(170, 146)
    L = S.layer()
    S.letter(0, 3.2, 'a', 'Check before training')
    c = collect.check()
    size, step = 27, 32.4
    lim, k = np.log2([0.03, 10]), [0.05, 0.2, 1, 5]
    for i, d in enumerate(SETS):
        px, py = 11 + step * (i % 5), 10 + 40.5 * (i // 5)
        a = S.ax(px, py, size, size)
        a.set_xlim(lim)
        a.set_ylim(lim)
        [q.set_visible(False) for q in a.spines.values()]
        a.set_xticks(np.log2(k), [f'{v:g}' for v in k])
        a.set_yticks(np.log2(k), [f'{v:g}' for v in k] if i % 5 == 0 else [])
        a.tick_params(length=1.5)
        for x0, y0, col in ((lim[0], lim[0], light(LOWER, 0.13)), (0, 0, light(HIGHER, 0.13)), (lim[0], 0, '#f4f3f0'), (0, lim[0], '#f4f3f0')):
            a.add_patch(Rectangle((x0, y0), lim[1] if x0 == 0 else -lim[0], lim[1] if y0 == 0 else -lim[0], fc=col, ec='none', zorder=0))
        a.axhline(0, color='white', lw=1.3, zorder=1)
        a.axvline(0, color='white', lw=1.3, zorder=1)
        a.plot(lim, lim, color=SOFT, lw=0.5, ls=(0, (3, 2)), zorder=1)
        S.text(px, py - 1.4, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
        g = c[c.dataset == d]
        if len(g):
            a.scatter(np.clip(np.log2(g.expected), *lim), np.clip(np.log2(g.seen), *lim), s=4 if len(g) > 150 else 8, color=HUE[d], alpha=0.75, lw=0, zorder=3)
            S.text(px + size, py - 1.4, f'{100 * ((g.expected < 1) == (g.seen < 1)).mean():.0f}%', fontsize=8, ha='right')
    S.fig.text(1.9 / S.w, 1 - 44 / S.h, 'Flow matching / other donors, new donor', fontsize=8, rotation=90, ha='center', va='center')
    S.text(11 + (4 * step + size) / 2, 85, 'Own cells, shifted / other donors, training donors', fontsize=8, ha='center')
    y = 93.4
    S.letter(0, y, 'b', 'Strategies')
    v = pd.read_csv(os.path.join(SUMMARY, 'tables', 'strategies.csv')).set_index('dataset')
    over = v.div(v.min(axis=1), axis=0)
    PLAN = [
        ('others', 'Other donors', TILE['other donors']),
        ('shift', 'Own cells, shifted', TILE['average shift']),
        ('flow', 'Flow matching', TILE['flow ot']),
        ('choose', 'Shifted or others, by check', '#6b7480'),
        ('pick', 'Flow or others, by check', '#6b7480'),
        ('mixture', 'Mixture', TILE['mixture']),
        ('mixed', 'Mixture with flow', TILE['mixture']),
    ]
    h = 5.4
    a = S.ax(42, y + 2.8, 100, h * len(PLAN))
    a.set_ylim(len(PLAN) - 0.5, -0.5)
    a.set_xlim(np.log2(0.95), np.log2(7.4))
    a.set_yticks([])
    a.spines['left'].set_visible(False)
    a.set_xticks(np.log2([1, 1.5, 2, 3, 4, 6]), ['1', '1.5', '2', '3', '4', '6'])
    a.set_xlabel('Error / best strategy of the data set')
    [a.axhspan(j - 0.43, j + 0.43, color='#f4f3f0' if j < 5 else light(TILE['mixture'], 0.10), lw=0, zorder=0) for j in range(len(PLAN))]
    S.text(144, y + 1.4, 'worst', fontsize=8)
    for j, (m, word, tone) in enumerate(PLAN):
        yy = y + 2.8 + h * (j + 0.5)
        L.add_patch(FancyBboxPatch((0.9, yy - 0.8), 1.6, 1.6, boxstyle='round,pad=.2,rounding_size=.5', fc=tone, ec='none'))
        S.text(4.2, yy + 0.95, word, fontsize=8)
        q = np.log2(over[m])
        a.plot([0, q.max()], [j, j], color='#b9bec4', lw=0.9, zorder=2)
        a.scatter(q, [j] * len(q), s=24, color=[HUE[d] for d in q.index], edgecolors='white', lw=0.5, zorder=3)
        S.text(144, yy + 0.95, f'{over[m].max():.2f}  {FULL[over[m].idxmax()]}', fontsize=8)
    S.save('figureS_check')


def simulation():
    """Simulated donors: how much the starting cells reveal about the target is known."""
    v = pd.DataFrame(
        [
            dict(
                task=r['task'], knob=r['knob'], seed=r['seed'], method=m, energy=np.mean([x[m] for x in r['records']])
            )
            for r in collect.load('simulation')
            for m in r['records'][0]
        ]
    )
    S = Sheet(170, 66)
    L = S.layer()
    rng = np.random.default_rng(4)
    C = [RED, ORANGE, BLUE, TEAL]
    centre = np.array([[0.2, 0.25], [0.75, 0.3], [0.3, 0.75], [0.8, 0.78]])
    for i, (task, x, title, label, words, ways) in enumerate(
        (
            (
                'time',
                0,
                'Hidden time',
                'Movement that differs between cell states (%)',
                ('all states move alike', 'each its own way'),
                ['no change', 'average shift', 'mix of neighbours', 'paired interpolation', 'flow ot'],
            ),
            (
                'donor',
                87,
                'New donor',
                'Mix of cell states that is drawn anew (%)',
                ('mix persists', 'mix drawn anew'),
                ['no change', 'average shift', 'other donors', 'flow ot'],
            ),
        )
    ):
        S.letter(x, 3.2, 'ab'[i], title)
        a = bare(S.ax(x + 9.5, 21.4, 53.5, 35.6))
        a.yaxis.set_label_coords(-6.6 / 53.5, 0.5)
        a.set_facecolor('#f7f6f3')
        g = v[v.task == task]
        last = []
        for m in ways:
            q = g[g.method == m].pivot_table(index='knob', columns='seed', values='energy')
            q = q.clip(lower=0)
            a.fill_between(q.index, q.min(axis=1), q.max(axis=1), color=TILE[m], alpha=0.13, lw=0)
            a.plot(
                q.index,
                q.mean(axis=1),
                clip_on=False,
                color=TILE[m],
                lw=1.9,
                marker='o',
                ms=4,
                mec='white',
                mew=0.6,
                zorder=3,
            )
            last.append([float(q.mean(axis=1).iloc[-1]), m])
        top, tk = {'time': (0.42, [0, 0.02, 0.1, 0.2, 0.4]), 'donor': (3.3, [0, 0.1, 0.5, 1, 2, 3])}[task]
        a.set_yscale('function', functions=(lambda u: np.sqrt(np.maximum(u, 0)), np.square))
        a.set_ylim(0, top)
        a.set_yticks(tk, [f'{u:g}' for u in tk])
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ['0', '25', '50', '75', '100'])
        a.set_xlim(-0.04, 1.04)
        a.set_xlabel(label)
        a.set_ylabel('Error')
        place = -1
        last.sort()
        for e, m in last:
            p = max(np.sqrt(max(e, 0) / top) * 35.6, place + 3)
            place = p
            S.text(x + 64, 57 - p + 0.8, CALL[m], fontsize=8, color=dark(TILE[m], 0.8))
        # small drawings: what the two ends mean
        for side in (0, 1):
            b = S.ax(x + 9.5 + 27.25 * side, 5.4, 26.25, 11, off=True, lim=(0, 1, 0, 1))
            L.add_patch(
                FancyBboxPatch(
                    (x + 9.5 + 27.25 * side, 5.4),
                    26.25,
                    11,
                    boxstyle='round,pad=0,rounding_size=1.2',
                    fc='#f7f6f3',
                    ec='none',
                )
            )
            S.text(x + 9.5 + (53.5 if side else 0), 19.6, words[side], fontsize=8, ha='right' if side else 'left')
            go = (
                np.array([[0.16, 0.1]] * 4)
                if side == 0 or task == 'donor'
                else np.array([[0.2, -0.08], [-0.02, 0.22], [-0.16, -0.12], [-0.2, 0.06]])
            )
            n = [14, 5, 10, 7]
            for k in range(4):
                p = rng.normal(size=(n[k], 2)) * 0.045 + centre[k] - go[k] / 2
                b.scatter(*p.T, s=3, color=light(C[k], 0.6), lw=0)
                if task == 'time':
                    arrow(b, centre[k] - go[k] * 0.5, centre[k] + go[k] * 0.9, c=C[k], lw=1, ms=5)
                else:
                    z = n[k] if side == 0 else [4, 13, 6, 14][k]
                    p = rng.normal(size=(z, 2)) * 0.045 + centre[k] + [0.09, 0.0]
                    b.scatter(*p.T, s=3, color=dark(C[k], 0.8), lw=0)
    S.save('figureS_simulation')


ALL = dict(results=results, genes=genes, ahead=ahead_, settings=settings, check=check, simulation=simulation)
if __name__ == '__main__':
    for f in [v for v in sys.argv[1:] if v in ALL] or ALL:
        ALL[f]()
