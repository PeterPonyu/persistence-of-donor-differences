"""Figure 1: the studies, the two questions, the error, the predictors."""

from style import *
import json

# numbers of donors, samples and cells, written by facts.py
FACTS = json.load(open(os.path.join(SUMMARY, 'facts.json')))
S = Sheet(170, 194.6)
L = S.layer()


# ---------- a: the studies
W, H, SIZE = 84.2, 25.8, 13.6


def study(col, row, d, title, ticks, unit, cells=None):
    x, y = 85.8 * col, 4.9 + (H + 1.4) * row
    card(L, x, y, W, H, fc=light(HUE[d], 0.075), z=0)
    f = FACTS.get(d, {})
    S.text(x + 2.4, y + 4.3, title, fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    if f:
        S.text(x + W - 2, y + 4.3, f"{f['donors']} {f['who']}, {cells or f['cells']:,} cells", fontsize=8, ha='right')
    L.plot([x + ticks[0][0], x + ticks[-1][0]], [y + 20.7] * 2, color=HUE[d], lw=1.3, zorder=2, solid_capstyle='round')
    for (p, lab), c in zip(ticks, shades(d, len(ticks), 0.2, 0.85)):
        L.add_patch(Circle((x + p, y + 20.7), 1.05, fc=c, ec='white', lw=0.6, zorder=3))
        S.text(x + p, y + 24.5, lab, fontsize=8, ha='center')
    S.text(x + 2.4, y + 24.5, unit, fontsize=8)
    return x, y


def dishes(x, y, name, at):
    for k, p in enumerate(at):
        S.draw(f'{name}{k}', x + p - SIZE / 2, y + 5.6, SIZE)


def bleeding(x, y, vial, doses):
    """Two vaccinations and the four cell types of blood."""
    S.draw(vial, x + 6, y + 5.7, None, 13.4)
    S.draw('tube', x + 25.4, y + 5.8, None, 13.2)
    for k, (c, n) in enumerate((('M', 'Monocytes'), ('T', 'T cells'), ('NK', 'NK cells'), ('B', 'B cells'))):
        S.draw('cell' + c, x + 34.4 + 12.4 * k, y + 5.5, 9.4)
        S.text(x + 39.1 + 12.4 * k + (-0.6, -0.4, 0, 0)[k], y + 17.1, n, fontsize=8, ha='center')
    for p in doses:
        L.add_patch(Polygon([(x + p - 1, y + 18), (x + p + 1, y + 18), (x + p, y + 19.5)], fc=INK, ec='none', zorder=4))


line = lambda at, words: list(zip(at, words))
four = [13 + 20 * k for k in range(4)]
x, y = study(0, 0, 'wound', 'Wounds', line(four, ('0', '1', '7', '30')), 'Day')
for k, p in enumerate(four):
    S.draw(f'skin{k}', x + p - 9, y + 5.8, 18)
seven = (11.4, 21.6, 30.4, 39.2, 48, 56.8, 65.6)
x, y = study(1, 0, 'cardiac', 'Heart cells from stem cells', line(seven, '0 1 3 5 7 11 15'.split()), 'Day')
dishes(x, y, 'stem', (11.4, 29.5, 47.5, 65.6))
S.draw('heart', x + 74, y + 7, None, 11.4)
x, y = study(0, 1, 'tcell', 'T cells after activation', line(four, ('0', '16', '40', '120')), 'Hour')
dishes(x, y, 'tcell', four)
x, y = study(1, 1, 'endoderm', 'Endoderm from stem cells', line((11.4, 29.5, 47.5, 65.6), '0123'), 'Day')
dishes(x, y, 'endo', (11.4, 29.5, 47.5, 65.6))
S.draw('gut', x + 74, y + 6.8, None, 11.8)
at = [11.5 + 10.5 * k for k in range(7)]
x, y = study(0, 2, 'blood', 'Blood 1: two vaccine doses', line(at, '0 2 7 21 22 28 42'.split()), 'Day')
bleeding(x, y, 'syringe', (at[0], at[3]))
at = [11.5 + 15.75 * k for k in range(5)]
x, y = study(1, 2, 'vaccine', 'Blood 2: two vaccine doses', line(at, FACTS['vaccine']['times']), 'Visit')
bleeding(x, y, 'syringe2', (at[0], at[2]))
at = [11.5 + 10.5 * k for k in range(7)]
both = sum(FACTS.get(d, {}).get('cells', 0) for d in ('nose', 'trial'))
x, y = study(0, 3, 'nose', 'Nose and Blood 3: infection trial', line(at, ('−1', '1', '3', '5', '7', '10', '14')), 'Day', both)
S.draw('virus', x + (at[0] + at[1]) / 2 - 4.4, y + 7.6, 8.8)
S.draw('airway1', x + 27.4, y + 5.6, SIZE)
S.draw('tube', x + 47.6, y + 5.8, None, 13.2)
S.draw('blood', x + 57.6, y + 5.6, SIZE)
p = (at[0] + at[1]) / 2
L.add_patch(Polygon([(x + p - 1.1, y + 17.6), (x + p + 1.1, y + 17.6), (x + p, y + 19.4)], fc=INK, ec='none', zorder=4))
x, y = study(1, 3, 'nerve', 'Nerve cells from stem cells', line((14, 38.4, 62.8), ('11', '30', '52')), 'Day')
dishes(x, y, 'nerve', (14, 38.4, 62.8))
S.draw('brain', x + 71, y + 7.8, 11.6)
S.letter(0, 3.2, 'a', 'Eight human studies, nine data sets')

# ---------- b, c: the two questions, with cells of three stem-cell lines
from data import atlas
from panels import TILE

A = atlas('cardiac', 'all cells')
xy = A['z'][:, :2]
box = frame(xy, 0.085, 0.6)
who = ['NA18499', 'NA18858', 'NA19193']
days = [1, 3, 5, 7]
C = shades('cardiac', 4, 0.3, 0.95)
gx, gy, gw, gh = 8.9, 124.4, 13.5, 11.3


def tile(x, y, donor, day, c, ghost=False):
    a = S.ax(x, y, gw - 0.9, gh - 0.9, off=True, lim=box, zorder=2)
    L.add_patch(
        FancyBboxPatch(
            (x + 0.8, y + 0.8),
            gw - 2.5,
            gh - 2.5,
            boxstyle='round,pad=.8,rounding_size=1.2',
            fc='white',
            ec=HAIR,
            lw=0.6,
            zorder=1,
        )
    )
    o = density(*xy.T, box, 70, 2.4)
    a.contour(*o, levels=[0.035], colors=['#c9ccd1'], linewidths=0.5, zorder=1)
    k = (A['donor'] == donor) & (A['day'] == day)
    hills(a, *xy[k].T, box, [light(c, 0.25), c, dark(c, 0.55)], blur=3.1, n=70)


def unknown(x, y, c=HIGHER):
    L.add_patch(
        FancyBboxPatch(
            (x + 0.8, y + 0.8),
            gw - 2.5,
            gh - 2.5,
            boxstyle='round,pad=.8,rounding_size=1.2',
            fc='white',
            ec=c,
            lw=1.1,
            ls=(0, (2.2, 1.5)),
            zorder=3,
        )
    )
    S.text(x + (gw - 0.9) / 2, y + (gh - 0.9) / 2 + 1.7, '?', fontsize=13, fontweight='bold', ha='center', color=c)


for q, x0 in ((1, gx), (0, gx + 64.6)):                    # 1: new donor, 0: hidden time
    for i in range(4):
        S.text(x0 + gw * i + (gw - 0.9) / 2, gy - 1.3, f'Time {i + 1}', fontsize=8, ha='center')
    if q == 0:
        card(L, x0 + 2 * gw - 1.1, gy - 4.2, gw + 1.4, 3 * gh + 4.4, fc='#fdeef0', r=1.4, z=0.5)
    else:
        card(L, x0 - 8.4, gy + 2 * gh - 0.9, 4 * gw + 8.2, gh + 1.1, fc='#fdeef0', r=1.4, z=0.5)
    for j, d in enumerate(who):
        y = gy + gh * j
        S.draw('person' if q == 0 or j < 2 else 'person2', x0 - 7.3, y + 2, 5.7)
        for i, t in enumerate(days):
            x = x0 + gw * i
            if (q == 0 and i == 2) or (q == 1 and j == 2 and i == 2):
                unknown(x, y)
            elif q == 1 and j == 2 and i != 1:
                L.add_patch(
                    FancyBboxPatch(
                        (x + 0.8, y + 0.8),
                        gw - 2.5,
                        gh - 2.5,
                        boxstyle='round,pad=.8,rounding_size=1.2',
                        fc='none',
                        ec='#c3b9bb',
                        lw=0.6,
                        ls=(0, (1, 1.8)),
                        zorder=1,
                    )
                )
            else:
                tile(x, y, d, t, C[i])
        m = y + (gh - 0.9) / 2
        if q == 0:
            arrow(L, (x0 + 2 * gw - 2.4, m), (x0 + 2 * gw + 1.7, m), lw=1.2, z=8, ms=7)
            arrow(L, (x0 + 3 * gw + 1.5, m), (x0 + 3 * gw - 2.6, m), lw=1.2, z=8, ms=7)
    if q == 1:
        m = gy + 2.5 * gh - 0.45
        arrow(L, (x0 + 2 * gw - 2.4, m), (x0 + 2 * gw + 1.7, m), lw=1.2, z=8, ms=7)
        arrow(
            L, (x0 + 2.5 * gw - 0.45, gy + 2 * gh - 2.6), (x0 + 2.5 * gw - 0.45, gy + 2 * gh + 1.4), lw=1.2, z=8, ms=7
        )
S.letter(0, 118, 'b', 'New donor')
S.letter(64.8, 118, 'c', 'Hidden time')

# ---------- e: the error
rng = np.random.default_rng(12)
e = S.ax(131.4, 120.8, 38.6, 37, off=True, lim=(0, 36, 36.4, 0.4))
card(L, 131.4, 120.2, 38.6, 38.3, fc=PALE)
P, Q = rng.normal(size=(15, 2)) * [2.9, 3.3] + [10.5, 13], rng.normal(size=(15, 2)) * [3.2, 2.7] + [25, 15.5]
pc, qc = '#6b7480', HUE['cardiac']
for a in P[:7]:
    for b in Q[:7]:
        e.plot(*zip(a, b), color='#e3b9c5', lw=0.35, zorder=1)
for V, c in ((P, pc), (Q, qc)):
    for i in range(5):
        e.plot(*zip(V[i], V[(i + 6) % 15]), color=c, lw=0.55, zorder=2, alpha=0.75)
    e.scatter(*V.T, s=11, c=[c], lw=0.5, edgecolors='white', zorder=3)
e.text(10.5, 3.2, 'Observed', ha='center', fontsize=8, color=dark(pc, 0.8))
e.text(25.4, 3.2, 'Predicted', ha='center', fontsize=8, color=dark(qc, 0.85))
for y, c, s in ((26.8, '#d98ba1', 'between, twice'), (31, pc, '– within observed'), (35.2, qc, '– within predicted')):
    e.plot([3, 8.2], [y - 0.8] * 2, color=c, lw=1.5)
    e.text(10, y, s, fontsize=8, va='baseline')
S.letter(131.4, 118, 'd', 'Error')

# ---------- e: the predictors on one example, by what they start from
g = np.random.default_rng(3)
T = lambda n, c, s: g.normal(size=(n, 2)) * s + c
up0, lo0 = T(30, (0.22, 0.66), (0.05, 0.045)), T(45, (0.25, 0.28), (0.055, 0.05))
up1, lo1 = T(52, (0.76, 0.80), (0.055, 0.045)), T(24, (0.70, 0.22), (0.05, 0.045))
src, goal = np.r_[up0, lo0], np.r_[up1, lo1]
go = np.array([0.47, 0.13])
GREY = '#b4bac2'
W, H, TOP = 20.2, 19.9, 174.4
GROUPS = [
    ('Own cells', ['no change', 'average shift', 'paired shift', 'flow ot']),
    ('Other donors', ['most similar donor', 'other donors']),
    ('Both', ['mixture']),
    ('Before and after', ['mix of neighbours']),
]


def dots(a, p, c, s=5.5, z=4):
    a.scatter(*np.asarray(p).T, s=s, c=[c], lw=0.3, edgecolors='white', zorder=z)


def shifted(a):
    arrow(a, (0.38, 0.5), (0.38 + go[0] * 0.5, 0.5 + go[1] * 0.5), lw=1.2, ms=7)


def stay(a, c, x):
    dots(a, src + [0.02, 0], c)
    a.add_patch(FancyArrowPatch((0.42, 0.62), (0.42, 0.42), connectionstyle='arc3,rad=-1.9', arrowstyle='-|>', mutation_scale=6, lw=1, color=INK))


def shift(a, c, x):
    dots(a, src, GREY, z=2)
    dots(a, src + go, c)
    shifted(a)


def paired(a, c, x):
    dots(a, src, GREY, z=2)
    dots(a, goal, GREY, z=2)
    for u, v in ((up0, up1), (lo0, lo1)):
        for p, r in zip(u[np.argsort(u[:, 1])][::3], v[np.argsort(v[:, 1])][:: max(1, len(v) // (len(u) // 3))]):
            a.plot(*zip(p, r), color='#9aa2ab', lw=0.45, zorder=1)
            dots(a, [(p + r) / 2], c, s=7)


def flow(a, c, x):
    dots(a, src, GREY, z=2)
    yy, xx = np.mgrid[0:1:24j, 0:1:24j]
    w = 1 / (1 + np.exp(-(yy - 0.48) * 16))
    near = np.maximum(
        np.exp(-(((yy - (0.66 + (xx - 0.22) * 0.27)) / 0.15) ** 2)),
        np.exp(-(((yy - (0.28 - (xx - 0.25) * 0.13)) / 0.15) ** 2)),
    )
    u, v = np.where(near > 0.35, 0.5, np.nan), w * (0.13 + 0.1 * (xx - 0.24)) + (1 - w) * (-0.06 - 0.05 * (xx - 0.27))
    a.streamplot(np.linspace(0, 1, 24), np.linspace(0, 1, 24), u, v, color=light(c, 0.55), linewidth=0.6, arrowsize=0.45, density=1.1, zorder=1)
    dots(a, np.r_[up0 + [0.5, 0.135], lo0 + [0.45, -0.06]], c)


def donors(all_):
    def tile(a, c, x):
        for j, yy in enumerate((0.84, 0.53, 0.22)):
            on = all_ or j == 1
            S.draw('person' if on else 'person3', x + 1.6, TOP + H * (1 - yy / 1.05) - 2.4, 3.8)
            dots(a, T(16, (0.46, yy), (0.055, 0.055)), c if on else '#cfd3d8', s=5)
            if on:
                arrow(a, (0.6, yy), (0.70, 0.53 + (yy - 0.53) * 0.5), lw=0.8, ms=5, c=SOFT)
        n = (24, 16) if all_ else (13, 9)
        dots(a, np.r_[T(n[0], (0.85, 0.6), (0.05, 0.1)), T(n[1], (0.84, 0.42), (0.05, 0.07))], c)

    return tile


def mixed(a, c, x):
    dots(a, src, GREY, z=2)
    dots(a, src[::2] + go, TILE['average shift'], s=6)
    dots(a, np.r_[T(22, (0.74, 0.7), (0.07, 0.1)), T(16, (0.72, 0.33), (0.06, 0.08))], TILE['other donors'], s=6)
    shifted(a)


def neighbors(a, c, x):
    dots(a, src, GREY, z=2)
    dots(a, goal, GREY, z=2)
    dots(a, src[g.random(len(src)) < 0.5], c)
    dots(a, goal[g.random(len(goal)) < 0.5], c)
    a.text(0.49, 0.5, '+', ha='center', va='center', fontsize=12)


DRAW = {
    'no change': (stay, 'No change'),
    'average shift': (shift, 'Average shift'),
    'paired shift': (paired, 'Paired cells'),
    'flow ot': (flow, 'Flow matching'),
    'most similar donor': (donors(False), 'Similar donor'),
    'other donors': (donors(True), 'Other donors'),
    'mixture': (mixed, 'Mixture'),
    'mix of neighbours': (neighbors, 'Mix of neighbors'),
}
S.letter(0, 164.8, 'e', 'Predictors')
x = 0
for word, ways in GROUPS:
    end = x + len(ways) * (W + 1.2) - 1.2
    L.plot([x, end], [169.8] * 2, color=SOFT, lw=0.8)
    S.text((x + end) / 2, 168.8, word, fontsize=8, ha='center')
    for m in ways:
        c = TILE[m]
        draw, name = DRAW[m]
        card(L, x, TOP, W, H, fc=light(c, 0.10), r=1.5, z=0)
        S.text(x + W / 2, TOP - 1.3, name, fontsize=8, ha='center', color=dark(c, 0.8))
        draw(S.ax(x, TOP, W, H, off=True, lim=(0, 1, 0, 1.05)), c, x)
        x += W + 1.2
S.save('figure1')
