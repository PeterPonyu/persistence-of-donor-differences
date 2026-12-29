"""Figure 8: predicting a sampling time that was hidden from everybody."""

from panels import *
import examples

t = collect.everything()
S = Sheet(170, 194.8)
L = S.layer()
W, X0 = 18.15, 15.2
ROW = ['no change', 'average shift', 'mix of neighbours', 'paired interpolation', 'flow ot']
AROUND = {'cardiac': (5, 7, 11), 'tcell': (16, 40, 120), 'nose': (5, 7, 10)}

# ---------- a: the donor with the median error ratio in three studies
S.letter(0, 3.2, 'a', 'Examples')
at = lambda k: X0 + (W + 0.8) * k + (4 if k > 2 else 0) + W / 2
heads(
    S,
    9.4,
    [(at(k), n, INK) for k, n in enumerate(('Before', 'Hidden', 'After'))]
    + [(at(k + 3), CALL[m], dark(TILE[m], 0.8)) for k, m in enumerate(ROW)],
)
for k, (d, name, day) in enumerate(examples.TIME):
    r = examples.typical(t, 'time', d, name, day, 'average shift')
    p = r and os.path.join(RESULTS, 'examples', r[1] + '.npz')
    if not p or not os.path.exists(p):
        continue
    e = (
        t[(t.dataset == d) & (t.population == name) & (t.task == 'time') & (t.target == day) & (t.donor == r[0])]
        .groupby('method')
        .energy.mean()
    )
    strip(S, L, 10.4 + 18.5 * k, d, np.load(p), r[0], e, AROUND[d], day, ROW, W, h=14.7)

# ---------- b, c: all donors, all predictors
y = 70.4
S.letter(0, y, 'b', 'Donors')
rain(S, L, 0, y + 6.8, 75, 8.45, t, 'time', 'flow ot', 'average shift', words=('flow better', 'shift better'))
S.letter(77.5, y, 'c', 'Predictors')
end = matrix(
    S,
    L,
    77.5,
    y + 1,
    92.5,
    4.6,
    t,
    'time',
    'average shift',
    [
        ('Without a network', ['no change', 'average shift', 'mix of neighbours', 'paired interpolation', 'linear map', 'moscot']),
        ('Neural networks', ['flow ot', 'flow population', 'scnode', 'mioflow', 'prescient']),
    ],
)
key(S, L, 122, end + 1.6, 30, ring=80, beside=True)

# ---------- d: two or more neighbouring times hidden at once
y = 166.6
S.letter(0, y, 'd', 'Longer gaps')
g = pd.concat([t[t.task == 'time'], collect.records('gap')])
LINES = ['mix of neighbours', 'paired interpolation', 'flow ot']
MOST = {'wound': 2, 'cardiac': 5, 'tcell': 2, 'endoderm': 2, 'blood': 5, 'vaccine': 3, 'nose': 5, 'trial': 4}
px = 9
unit = (170 - px - 7 * 2.8) / sum(MOST.values())
for k, d in enumerate(MOST):
    w = unit * MOST[d]
    a = bare(S.ax(px, y + 7, w, 15), d, 0.08)
    a.set_ylim(np.log2(0.66), np.log2(2.35))
    a.set_xlim(0.5, MOST[d] + 0.5)
    a.set_yticks(np.log2([0.7, 1, 1.4, 2]), ['0.7', '1', '1.4', '2'] if k == 0 else [])
    a.set_xticks(range(1, MOST[d] + 1))
    a.tick_params(length=1.5)
    [a.axhline(np.log2(v), color='white', lw=1.5 if v == 1 else 0.7, zorder=1) for v in (0.7, 1, 1.4, 2)]
    lines(S, px, y + 6, TIGHT[d] if w < 14 else FULL[d], middle=False, fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    q = g[g.dataset == d]
    for m in LINES:
        v = {
            n: collect.summary(
                collect.ratios(u.assign(target=u.target.astype(str) + '|' + u.held.astype(str)), m, 'average shift')[
                    0
                ]
            )
            for n, u in q.groupby('gap')
            if m in set(u.method)
        }
        n = sorted(v)
        if not n:
            continue
        # slightly side by side, so that equal values stay visible
        at = np.array(n) + (LINES.index(m) - 1) * 0.75 / unit
        a.plot(
            at,
            [np.log2(v[i]['ratio']) for i in n],
            color=TILE[m],
            lw=1.6,
            zorder=3 + LINES.index(m) * 0.1,
            marker='o',
            ms=3.6,
            mec='white',
            mew=0.5,
        )
        if all('low' in v[i] for i in n) and v[n[0]]['n'] > 3:
            a.fill_between(
                at,
                [np.log2(v[i]['low']) for i in n],
                [np.log2(v[i]['high']) for i in n],
                color=TILE[m],
                alpha=0.15,
                lw=0,
                zorder=2,
            )
    px += w + 2.8
S.text(84, y + 28, 'Number of neighboring times hidden', fontsize=8, ha='right')
S.fig.text(
    1.5 / S.w, 1 - (y + 14.5) / S.h, 'Error / average shift', fontsize=8, rotation=90, ha='center', va='center'
)
x = 60
for k in range(5):
    L.add_patch(
        Circle(
            (87.5 + 2.6 * k, y + 27.1),
            0.85,
            fc=INK if k in (0, 4) else 'white',
            ec=INK if k in (0, 4) else HIGHER,
            lw=0.8,
            ls='solid' if k in (0, 4) else (0, (1.6, 1)),
        )
    )
for m in LINES:
    L.plot([x, x + 4.5], [y - 1, y - 1], color=TILE[m], lw=1.8)
    S.text(x + 5.7, y - 0.1, CALL[m], fontsize=8)
    x += 10 + 1.45 * len(CALL[m])
S.save('figure8')
