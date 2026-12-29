"""Figure 4: persistence of the differences between donors decides which source of information is better."""

from panels import *
from scipy.stats import spearmanr

S = Sheet(170, 197.6)
L = S.layer()
s = collect.steps(collect.everything())
s['over'] = s.persistence - s.even
s['ratio'] = s[collect.MAIN]
side = lambda over: BALANCE(0.5 - 0.5 * np.clip(over / 0.5, -1, 1))
STEPS = {'wound': 3, 'cardiac': 6, 'tcell': 3, 'endoderm': 3, 'blood': 6, 'vaccine': 4, 'nose': 6, 'trial': 5, 'nerve': 2}
SHOW = {'wound': 'fibroblasts', 'tcell': 'naive', 'blood': 'monocytes', 'vaccine': 'monocytes', 'nose': 'ciliated cells', 'trial': 'monocytes'}


def lanes(x, y, w, h, d, c):
    """Every donor's place on the main axis of the differences between donors, and below each step how well the
    differences last.
    """
    q = collect.lasting(d, c)
    a = S.ax(x, y, w, h, off=True)
    a.set_xlim(-0.5 * 0.55, STEPS[d] + 0.5 * 0.55)
    L.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1', fc=light(HUE[d], 0.08), ec='none')
    )
    if q is None:
        return
    days = q['days']
    P = np.full((len(q['donors']), len(days)), np.nan)
    for p in q['places']:
        P[q['donors'].index(p['donor']), days.index(p['day'])] = p['at'][0]
    first = np.array([v[np.isfinite(v)][0] for v in P])
    rank = np.argsort(np.argsort(first)) / max(len(P) - 1, 1)
    top = np.nanmax(np.abs(P)) * 1.12
    a.set_ylim(-top, top)
    cm = ramp(d)
    many = len(P) > 40
    a.axhline(0, color='white', lw=1.1, zorder=1)
    for v, r in zip(P, rank):
        ok = np.isfinite(v)
        a.plot(
            np.flatnonzero(ok),
            v[ok],
            color=cm(0.12 + 0.8 * r),
            lw=0.55 if many else 1.15,
            alpha=0.75 if many else 0.95,
            zorder=3,
        )
        a.scatter(
            np.flatnonzero(ok),
            v[ok],
            s=2 if many else 6.5,
            color=cm(0.12 + 0.8 * r),
            edgecolors='white',
            lw=0 if many else 0.35,
            zorder=4,
        )
    u = w / (STEPS[d] + 0.55)
    for k in range(STEPS[d]):
        px = x + u * (k + 0.275) + 0.3
        v = next((z for z in q['persistence'] if z['a'] == days[k]), None)
        if v is None:
            continue
        over = v['persistence'] - v['before'] / (2 * v['after'])
        L.add_patch(
            FancyBboxPatch(
                (px, y + h + 0.7), u - 0.6, 3.3, boxstyle='round,pad=0,rounding_size=.7', fc=side(over), ec='none'
            )
        )
        S.text(
            px + u / 2 - 0.3,
            y + h + 3.15,
            f"{v['persistence']:.2f}",
            fontsize=8,
            ha='center',
            color=on(side(over)[:3]),
        )


# ---------- a: donors over time
S.letter(0, 3.2, 'a', 'Donors over time')
unit, H = (170 - 4 * 3) / (21 + 5 * 0.55), 14.6
x, y = 0, 0
for d in SETS:
    c = SHOW.get(d, 'all cells')
    w = unit * (STEPS[d] + 0.55)
    if d == 'vaccine':
        x, y = 0, 33.2
    icon(S, d, x + 2, y + 7.3, 0.5)
    S.text(x + 4.6, y + 8.4, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    unit_ = {'tcell': 'hours', 'vaccine': 'visits'}.get(d, 'days')
    S.text(x + (4.6 if c == 'all cells' else 0.4), y + 11.7, unit_ if c == 'all cells' else c.replace('naive', 'naive') + ', ' + unit_, fontsize=8)
    lanes(x, y + 13.2, w, H, d, c)
    q = collect.lasting(d, c)
    u = w / (STEPS[d] + 0.55)
    for k, v in enumerate(q['days'] if q else []):
        S.text(x + u * (k + 0.275), y + 35.2, f'{v}'.replace('-', '−'), fontsize=8, ha='center')
    x += w + 3
for k, (v, word) in enumerate(((0.45, 'Differences last:'), (-0.3, 'Differences fade:'))):
    yy = y + 17.5 + 9 * k
    L.add_patch(FancyBboxPatch((x, yy - 2.5), 3.6, 3.3, boxstyle='round,pad=0,rounding_size=.7', fc=side(v), ec='none'))
    S.text(x + 4.6, yy, word, fontsize=8, fontweight='bold')
    S.text(x + 4.6, yy + 3, ('above', 'below')[k] + ' break-even', fontsize=8)

# ---------- b: all steps, in the order in which the rule was found and tested
y = 77.6
S.letter(0, y, 'b', 'All steps')
SIGN = ['o', 's', 'D', '^']
PARTS = (
    ('Rule found', collect.FOUND),
    ('Rule tested', collect.TESTED),
    ('Expectation fixed before training', collect.PROSPECTIVE),
)
lo, hi, down, up = -0.62, 0.56, np.log2(0.026), np.log2(8)
wide, high = 48.6, 56
for i, (title, sets) in enumerate(PARTS):
    g = s[s.dataset.isin(sets)]
    px = 10.5 + (wide + 4.4) * i
    a = S.ax(px, y + 9.6, wide, high)
    a.set_xlim(lo, hi)
    a.set_ylim(down, up)
    for x0, y0, w, h, c in (
        (lo, 0, -lo, up, light(HIGHER, 0.13)),
        (0, down, hi, -down, light(LOWER, 0.13)),
        (0, 0, hi, up, '#f4f3f0'),
        (lo, down, -lo, -down, '#f4f3f0'),
    ):
        a.add_patch(Rectangle((x0, y0), w, h, fc=c, ec='none', zorder=0))
    a.axhline(0, color='white', lw=1.6, zorder=1)
    a.axvline(0, color='white', lw=1.6, zorder=1)
    [q.set_visible(False) for q in a.spines.values()]
    for d in sets:
        for k, c in enumerate(collect.POPS[d]):
            v = g[(g.dataset == d) & (g.population == c)]
            a.scatter(v.over, np.log2(v.ratio), s=25, marker=SIGN[k], color=HUE[d], edgecolors='white', lw=0.5, zorder=3)
    v = [0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8]
    a.set_yticks(np.log2(v), [f'{q:g}' for q in v] if i == 0 else [])
    a.set_xticks([-0.4, 0, 0.4], ['−0.4', '0', '0.4'])
    good = (g.over > 0) == (g.ratio < 1)
    S.text(px, y + 5, title, fontsize=8, fontweight='bold')
    S.text(px, y + 8.3, f'{int(good.sum())} of {len(g)} steps as expected', fontsize=8)
    if len(g) > 4:
        print(title, len(g), int(good.sum()), 'rho', round(spearmanr(g.over, g.ratio)[0], 3), g[~good][['dataset', 'population', 'source', 'target', 'over', 'ratio']].round(2).to_string())
    ky = y + 9.6 + high - 2.6
    rows = [(d, k, c) for d in sets for k, c in enumerate(collect.POPS[d])]
    for d in sets[::-1]:
        names = [upper(c) if c != 'all cells' else FULL[d] for c in collect.POPS[d]]
        for k in range(len(names))[::-1]:
            T = S.fig.axes[0]
            a.scatter([lo + 0.055 * (hi - lo)], [down + (y + 9.6 + high - ky + 0.8) / high * (up - down)], s=14, marker=SIGN[k], color=HUE[d], edgecolors='white', lw=0.4, zorder=4)
            S.text(px + 0.055 * wide + 1.8, ky, names[k], fontsize=8)
            ky -= 2.95
        if len(names) > 1:
            S.text(px + 0.055 * wide - 0.8, ky, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
            ky -= 3.1
S.text(10.5 + (3 * wide + 8.8) / 2, y + 9.6 + high + 7.4, 'Persistence minus break-even', fontsize=8, ha='center')
S.fig.text(2.2 / S.w, 1 - (y + 9.6 + high / 2) / S.h, 'Error: flow matching / other donors', fontsize=8, rotation=90, ha='center', va='center')
one = y + 9.6 + high * up / (up - down)
for v, word, col in (((y + 9.6 + one) / 2, 'others better', dark(HIGHER, 0.75)), ((one + y + 9.6 + high) / 2, 'own cells better', dark(LOWER, 0.8))):
    S.fig.text(168.4 / S.w, 1 - v / S.h, word, fontsize=8, rotation=-90, ha='center', va='center', color=col)

# ---------- c: the limit for every predictor that starts from the donor's own cells
y = 156.8
S.letter(0, y, 'c', "Steps in which own cells beat other donors")
rows = [m for m in collect.OWN if m in s]
RH, X, W = 3.35, 21.5, 26
for j, (word, col) in enumerate((('Differences fade', dark(HIGHER, 0.75)), ('Differences last', dark(LOWER, 0.8)))):
    S.text(X + (W + 7) * j, y + 5.2, word, fontsize=8, fontweight='bold', color=col)
for k, m in enumerate(rows):
    yy = y + 7 + RH * k
    g = s.dropna(subset=[m])
    S.text(0, yy + 2.35, CALL[m], fontsize=8)
    for j, part in enumerate((g[g.over <= 0], g[g.over > 0])):
        x0, n, won = X + (W + 7) * j, len(part), int((part[m] < 1).sum())
        L.add_patch(FancyBboxPatch((x0, yy + 0.4), W, RH - 0.9, boxstyle='round,pad=0,rounding_size=.5', fc='#eceae5', ec='none'))
        if won:
            L.add_patch(FancyBboxPatch((x0, yy + 0.4), W * won / n, RH - 0.9, boxstyle='round,pad=0,rounding_size=.5', fc=TILE[m], ec='none', zorder=2))
        S.text(x0 + W + 0.8, yy + 2.35, f'{100 * won / max(n, 1):.0f}%', fontsize=8)

# ---------- d: genes in the lasting differences
S.letter(91, y, 'd', 'Lasting differences without some genes')
GROUP = {'sex': ('sex', '#C04A8E'), 'HLA': ('HLA', '#E0A11B'), 'receptor': ('receptors', '#2FA7A0'), 'other': ('others', '#aab1b8')}
x = 106
for k in GROUP:
    L.add_patch(Rectangle((x, y + 3.3), 1.9, 1.9, fc=GROUP[k][1], ec='none'))
    S.text(x + 2.5, y + 5, GROUP[k][0], fontsize=8)
    x += 5 + 1.42 * len(GROUP[k][0])
S.text(170, y + 5.2, 'Persistence', fontsize=8, ha='right')
for i, d in enumerate(SETS):
    yy = y + 7 + RH * i
    S.text(91, yy + 2.35, FULL[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    q = [v for v in (collect.lasting(d, c) for c in collect.POPS[d]) if v]
    if not q:
        continue
    whole = [sum(np.sum(v['groups'][m]) for m in GROUP) for v in q]
    x0 = 106
    for k in GROUP:
        part = 43 * float(np.mean([np.sum(v['groups'][k]) / z for v, z in zip(q, whole)]))
        L.add_patch(Rectangle((x0, yy + 0.4), part, RH - 0.9, fc=GROUP[k][1], ec='none'))
        x0 += part
    full, less = (np.mean([np.mean([k['persistence'] for k in (v['persistence'] if key_ is None else v['without'][key_])]) for v in q]) for key_ in (None, 'fixed'))
    S.text(170, yy + 2.35, f'{full:.2f} → {less:.2f}', fontsize=8, ha='right')
S.save('figure4')
