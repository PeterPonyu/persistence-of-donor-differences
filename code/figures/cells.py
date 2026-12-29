"""Maps of cells with the learned flow, paths of donors, and heat maps of genes, for one cell population of one
study.
"""

from style import *
from data import *


def landscape(a, d, name, big):
    """All shown cells, coloured by time; lines follow the flow."""
    f = atlas(d, name)
    xy, uv = f['xy'], f['uv']
    box = frame(xy, 0.085, 0.03)
    days = list(f['days'])
    c = np.array([to_rgb(q) for q in shades(d, len(days), 0.06, 0.95)])
    rng = np.random.default_rng(1)
    o = rng.permutation(len(xy))
    t = np.searchsorted(days, f['day'])
    a.set_xlim(box[:2])
    a.set_ylim(box[2:])
    n = 72 if big else 48
    e = dict(bins=n, range=[box[:2], box[2:]])
    s = 2.6 if big else 2.2
    X, Y = np.linspace(*box[:2], n), np.linspace(*box[2:], n)
    raw = np.histogram2d(*xy.T, **e)[0]
    h = gaussian_filter(raw, s)
    near = gaussian_filter(raw, 1.0)
    a.contour(
        X,
        Y,
        gaussian_filter(raw, 1.3).T,
        levels=[raw.max() * 0.02],
        colors=[dark(HUE[d], 0.6)],
        linewidths=0.45,
        zorder=1,
    )
    a.scatter(
        *xy[o].T,
        s=(0.75 if big else 0.55) * (1 if len(xy) > 9000 else 2.2),
        c=c[t[o]],
        lw=0,
        zorder=2,
        rasterized=True,
    )
    U, V = (
        np.where(
            near > raw.max() * 0.025,
            gaussian_filter(np.histogram2d(*xy.T, weights=uv[:, k], **e)[0], s) / np.maximum(h, 1e-9),
            np.nan,
        ).T
        for k in (0, 1)
    )
    v = np.hypot(U, V)
    width = np.nan_to_num((0.3 if big else 0.25) + (0.6 if big else 0.4) * v / np.nanpercentile(v, 95)).clip(
        0.15, 0.95
    )
    # a light edge keeps the lines visible on dark cells
    for color, more, z in (((1, 1, 1, 0.6), 0.6, 3), ('#14171b', 0, 3.1)):
        a.streamplot(
            X,
            Y,
            U,
            V,
            color=color,
            linewidth=width + more,
            arrowsize=0.55 if big else 0.42,
            density=1.2 if big else 0.72,
            minlength=0.12,
            zorder=z,
        )


def paths(a, d, name):
    """Every sample as a point; samples with similar cells lie close together.  A line follows a donor."""
    f = atlas(d, name)
    D = f['distance'].astype(float)
    n = len(D)
    J = np.eye(n) - 1 / n
    w, q = np.linalg.eigh(-J @ D @ J / 2)
    p = q[:, ::-1][:, :2] * np.sqrt(np.maximum(w[::-1][:2], 0))
    day = f['sample_day']
    days = list(f['days'])
    c = shades(d, len(days), 0.1, 0.95)
    p *= np.where([np.corrcoef(p[:, 0], day)[0, 1] < 0, p[np.argmax(day), 1] > p[:, 1].mean()], -1, 1)
    many = len(set(f['sample_donor'])) > 40
    for w_ in sorted(set(f['sample_donor'])):
        k = np.flatnonzero(f['sample_donor'] == w_)
        k = k[np.argsort(day[k])]
        a.plot(*p[k].T, color=HUE[d], lw=0.25 if many else 0.45, alpha=0.35 if many else 0.55, zorder=1)
    a.scatter(
        *p.T,
        s=3.2 if many else 8 if n > 60 else 13,
        c=[c[days.index(v)] for v in day],
        lw=0.15 if many else 0.35,
        edgecolors='white',
        zorder=2,
    )
    lo, hi = p.min(0), p.max(0)
    m = (hi - lo) * 0.07
    a.set_xlim(lo[0] - m[0], hi[0] + m[0])
    a.set_ylim(lo[1] - m[1], hi[1] + m[1])


def genes(a, d, name, shown, h=2.54):
    """One column per sample, sorted by time; h is the height of a row in mm."""
    f = atlas(d, name)
    g = [v for v in shown if v in list(f['genes'])]
    key = list(zip(f['day'], f['donor']))
    order = sorted(set(key))
    at = {k: i for i, k in enumerate(order)}
    i = np.array([at[k] for k in key])
    n = np.bincount(i)
    M = np.array([np.bincount(i, f['level'][:, list(f['genes']).index(v)]) / n for v in g])
    M = (M - M.min(1, keepdims=True)) / (np.ptp(M, 1)[:, None] + 1e-9)
    a.imshow(
        M, aspect='auto', cmap=ramp(d), vmin=-0.04, vmax=1, interpolation='nearest', extent=(0, len(order), len(g), 0)
    )
    a.set_yticks(np.arange(len(g)) + 0.5, [symbol(v) for v in g], fontstyle='italic', fontsize=8)
    a.tick_params(length=0, pad=1.5)
    a.set_xticks([])
    days = np.array([k[0] for k in order])
    cut = np.flatnonzero(np.diff(days)) + 1
    [a.axvline(v, color=light(HUE[d], 0.06), lw=1.1) for v in cut]
    [a.axhline(v, color='white', lw=0.35) for v in range(1, len(g))]
    [s.set_visible(False) for s in a.spines.values()]
    for u, (p, q) in enumerate(zip(np.r_[0, cut], np.r_[cut, len(order)])):
        a.add_patch(
            Rectangle(
                (p, -2.67 / h),
                q - p,
                1.57 / h,
                fc=shades(d, len(cut) + 1, 0.1, 0.95)[u],
                ec=light(HUE[d], 0.06),
                lw=1,
                clip_on=False,
            )
        )
        a.text((p + q) / 2, len(g) + 2.16 / h, str(days[p]).replace('-', '−'), ha='center', va='center', fontsize=8)
