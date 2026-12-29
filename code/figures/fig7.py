"""Figure 7: donors that were processed together."""

from panels import *

S = Sheet(170, 118)
L = S.layer()
ROWS = [(d, c) for d in ('cardiac', 'vaccine', *collect.MANY) for c in collect.POPS[d]]

# ---------- a: share of the differences between donors that lies between batches
S.letter(0, 3.2, 'a', 'Differences between batches')
top, h, X, W = 10, 5.1, 27, 52
a = bare(S.ax(X, top, W, h * len(ROWS)))
a.set_facecolor('#f7f6f3')
a.set_xlim(0, 100)
a.set_ylim(len(ROWS), 0)
[a.axhline(k, color='white', lw=2.2, zorder=1) for k in range(1, len(ROWS))]
a.set_yticks([])
a.set_xticks([0, 50, 100])
ends(a)
a.set_xlabel('Share of the donor differences (%)')
seen = set()
for j, (d, c) in enumerate(ROWS):
    y = top + h * j
    one = len(collect.POPS[d]) == 1
    if d not in seen:
        seen.add(d)
        icon(S, d, 3.4, y + h * len(collect.POPS[d]) / 2, 0.6)
    S.text(8.2, y + h / 2 + 0.85, FULL[d] if one else upper(c), fontsize=8, fontweight='bold' if one else 'normal', color=dark(HUE[d], 0.72) if one else INK)
    r = collect.batches(d, c)
    if r is None:
        continue
    a.add_patch(Rectangle((0, j + 0.12), 100 * np.mean([q['chance'] for q in r['between']]), 0.76, fc='#d5d5cf', ec='none', zorder=1))
    n = len(r['between'])
    for q, z, dy in zip(r['between'], shades(d, n), np.linspace(-0.2, 0.2, n) if n > 1 else [0]):
        a.scatter([100 * q['share']], [j + 0.5 + dy], s=17, color=[z], edgecolors='white', lw=0.5, zorder=3)
L.add_patch(Rectangle((X, 6.1), 3.6, 2.2, fc='#d5d5cf', ec='none'))
S.text(X + 4.6, 8, 'by chance', fontsize=8)
L.scatter([X + 20.6], [7.2], s=14, color=INK, edgecolors='white', lw=0.4)
S.text(X + 22.4, 8, 'observed', fontsize=8)

# ---------- b: persistence within batches
S.letter(92, 3.2, 'b', 'Steps within batches')
w = collect.records('within')
a = S.ax(103, top, 60, h * len(ROWS))
lo, hi, down, up = -0.62, 0.6, np.log2(0.2), np.log2(2.2)
a.set_xlim(lo, hi)
a.set_ylim(down, up)
for x0, y0, dx, dy, c in ((lo, 0, -lo, up, light(HIGHER, 0.13)), (0, down, hi, -down, light(LOWER, 0.13)), (0, 0, hi, up, '#f4f3f0'), (lo, down, -lo, -down, '#f4f3f0')):
    a.add_patch(Rectangle((x0, y0), dx, dy, fc=c, ec='none', zorder=0))
a.axhline(0, color='white', lw=1.6, zorder=1)
a.axvline(0, color='white', lw=1.6, zorder=1)
[q.set_visible(False) for q in a.spines.values()]
SIGN, right, n = ['o', 's'], 0, 0
for d in collect.MANY:
    for k, c in enumerate(collect.POPS[d]):
        r = collect.batches(d, c)
        for q in r['persistence'] if r else []:
            p = w[(w.dataset == d) & (w.population == c) & (w.source == q['a']) & (w.target == q['b'])].pivot_table(index='donor', columns='method', values='energy')
            if 'flow ot+batch' not in p:
                continue
            p = p[['flow ot+batch', 'batch mates']].dropna().sum()
            u, v = q['persistence'] - q['before'] / (2 * q['after']), np.log2(p['flow ot+batch'] / p['batch mates'])
            a.scatter([u], [np.clip(v, down, up)], s=28, marker=SIGN[k], color=HUE[d], edgecolors='white', lw=0.5, zorder=3)
            n, right = n + 1, right + ((u > 0) == (v < 0))
S.text(103, 8, f'{right} of {n} steps as expected', fontsize=8)
a.set_yticks(np.log2([0.5, 1, 2]), ['0.5', '1', '2'])
a.set_xticks([-0.4, 0, 0.4], ['−0.4', '0', '0.4'])
a.set_xlabel('Persistence minus break-even, within batches')
a.set_ylabel('Error: flow matching / batch mates')
yy = top + h * len(ROWS) - 2
for d, k, word in (('nerve', 0, 'Nerve cells'), ('endoderm', 0, 'Endoderm'), ('tcell', 1, 'Memory T cells'), ('tcell', 0, 'Naive T cells')):
    a.scatter([lo + 0.04 * (hi - lo)], [down + (top + h * len(ROWS) - yy + 0.8) / (h * len(ROWS)) * (up - down)], s=15, marker=SIGN[k], color=HUE[d], edgecolors='white', lw=0.4, zorder=4)
    S.text(103 + 0.04 * 60 + 1.9, yy, word, fontsize=8)
    yy -= 2.7

# ---------- c: predictors against the donors of the same batch
y = 72.4
S.letter(0, y, 'c', 'Error relative to batch mates')
WAYS = [
    ('other donors', 'Other donors, all batches', TILE['other donors']),
    ('mixture', 'Mixture, all other donors', TILE['mixture']),
    ('flow ot', 'Flow matching', TILE['flow ot']),
    ('batch shift', 'Own cells, shift of batch mates', TILE['average shift']),
    ('flow ot+batch', 'Flow told the batch', TILE['flow ot']),
    ('half batch shift, half batch mates', 'Half own cells, half batch mates', TILE['mixture']),
    ('half flow ot+batch, half batch mates', 'Half flow, half batch mates', TILE['mixture']),
]
h, X, W = 4.6, 47, 18.6
lab = {d: {k: v for c in collect.POPS[d] for k, v in (collect.batches(d, c) or dict(batch={}))['batch'].items()} for d in collect.MANY}
for j, (m, word, c) in enumerate(WAYS):
    yy = y + 9.6 + h * (j + 0.5)
    L.add_patch(FancyBboxPatch((0.9, yy - 0.8), 1.6, 1.6, boxstyle='round,pad=.2,rounding_size=.5', fc=c, ec='none'))
    S.text(4.2, yy + 0.85, word, fontsize=8)
for i, d in enumerate(collect.MANY):
    x = X + 41.4 * i
    icon(S, d, x + 2, y + 5.4, 0.56)
    S.text(x + 5, y + 6.4, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    a = S.ax(x, y + 9.6, W, h * len(WAYS))
    a.set_xlim(np.log2(0.25), np.log2(5))
    a.set_ylim(len(WAYS), 0)
    a.axvspan(np.log2(0.25), 0, color=light(LOWER, 0.10), lw=0)
    a.axvspan(0, np.log2(5), color=light(HIGHER, 0.10), lw=0)
    [a.axhline(k, color='white', lw=1.2) for k in range(1, len(WAYS))]
    a.axvline(0, color=INK, lw=0.8)
    a.set_yticks([])
    a.spines['left'].set_visible(False)
    a.set_xticks(np.log2([0.5, 1, 2, 4]), ['0.5', '1', '2', '4'])
    g = w[w.dataset == d]
    for j, (m, _, c) in enumerate(WAYS):
        if m not in set(g.method):
            continue
        v = collect.ratios(g, m, 'batch mates')[0]
        s = collect.summary(v.groupby([lab[d][k] for k in v.index]).mean())
        a.plot(np.log2([s['low'], s['high']]), [j + 0.5] * 2, color=c, lw=1.8, solid_capstyle='butt', zorder=3)
        a.scatter([np.log2(s['ratio'])], [j + 0.5], s=20, color=c, edgecolors='white', lw=0.6, zorder=4)
        S.text(x + W + 0.8, y + 9.6 + h * (j + 0.5) + 0.85, f"{s['ratio']:.2f} ({s['low']:.2f}–{s['high']:.2f})", fontsize=8)
S.text(X + (2 * 41.4 + W) / 2, y + 9.6 + h * len(WAYS) + 6.8, 'Error / batch mates', fontsize=8, ha='center')
S.save('figure7')
