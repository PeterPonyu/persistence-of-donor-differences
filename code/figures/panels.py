"""Panels used in several figures: rain clouds of donor ratios, matrices of predictors and studies, relief maps of
cells.
"""

from style import *
from scipy.stats import gaussian_kde
import json, collect, pandas as pd

# drawing of every study, its proportion (width / height) and its size in mm (width, or height)
ICON = {
    'wound': ('skin1', 19.2 / 14.6, 7.4, 'w'),
    'cardiac': ('heart', 8.4 / 11.6, 7.2, 'h'),
    'tcell': ('cellT', 1, 7.0, 'h'),
    'endoderm': ('gut', 9.2 / 12.6, 7.4, 'h'),
    'blood': ('tube', 4.3 / 16.4, 7.6, 'h'),
    'vaccine': ('syringe2', 15.7 / 16.6, 7.4, 'h'),
    'nose': ('cilia', 86 / 120, 7.6, 'h'),
    'trial': ('virus', 1, 6.8, 'h'),
    'nerve': ('brain', 30 / 25, 7.6, 'w'),
}
FULL = WORD
# names in two lines, for narrow columns
BRIEF = {d: WORD[d].replace(' ', '\n') for d in SETS} | {'endoderm': 'Endo-\nderm'}
TIGHT = {d: BRIEF[d] if len(WORD[d]) > 7 else WORD[d] for d in SETS}


def width_of(S, words):
    """Width of a text of the figure in millimetres."""
    return words.get_window_extent(S.fig.canvas.get_renderer()).width / S.fig.dpi / MM


def lines(S, x, y, text, step=2.9, middle=True, **k):
    """Text in one or two lines; y is the middle of the block, or the base of its last line."""
    rows = text.split('\n')
    for i, r in enumerate(rows):
        S.text(x, y + (1 + step * (i - (len(rows) - 1) / 2) if middle else step * (i - len(rows) + 1)), r, **k)
ORANGE, RED, PURPLE, OLIVE, BLUE, TEAL = (HUE[d] for d in SETS[:6])
SLATE = '#4a5561'
# colours of the predictors, as in Figure 1
TILE = {
    'no change': '#7d8590',
    'average shift': BLUE,
    'mix of neighbours': TEAL,
    'paired interpolation': OLIVE,
    'paired shift': OLIVE,
    'linear map': '#5B6BC0',
    'most similar donor': '#C9731A',
    'five similar donors': '#C9731A',
    'other donors': ORANGE,
    'other donors, re-centred': ORANGE,
    'mixture': PURPLE,
    'mixture with flow ot': PURPLE,
    'flow ot': RED,
    'flow random': RED,
    'flow ot+donor': RED,
    'flow population': '#8A1240',
    'moscot': SLATE,
    'scnode': SLATE,
    'mioflow': SLATE,
    'prescient': SLATE,
}
CALL = {
    'no change': 'No change',
    'average shift': 'Average shift',
    'mix of neighbours': 'Mix of neighbors',
    'paired interpolation': 'Paired cells',
    'paired shift': 'Paired cells',
    'linear map': 'Linear map',
    'most similar donor': 'Most similar donor',
    'five similar donors': 'Five similar donors',
    'other donors': 'Other donors',
    'other donors, re-centred': 'Others, shifted',
    'mixture': 'Mixture',
    'mixture with flow ot': 'Mixture with flow',
    'flow ot': 'Flow matching',
    'flow random': 'Flow, random pairs',
    'flow ot+donor': 'Flow, knows donor',
    'flow population': 'Second network',
    'moscot': 'moscot',
    'scnode': 'scNODE',
    'mioflow': 'MIOFlow',
    'prescient': 'PRESCIENT',
}


# place of an error ratio on the colour scale, 0 to 1
def level(v, span=2.6, power=0.7):
    q = np.log2(np.asarray(v, float)) / span
    return 0.5 + 0.5 * np.sign(q) * np.minimum(np.abs(q), 1) ** power


def tint(v):
    return BALANCE(level(v))[:3]


def ink(v):
    return on(tint(v))


def icon(S, d, x, y, scale=1):
    """The small drawing of a study, centred at x, y."""
    name, ratio, size, side = ICON[d]
    w, h = (size, size / ratio) if side == 'w' else (size * ratio, size)
    S.draw(name, x - w * scale / 2, y - h * scale / 2, w * scale)


def rain(
    S,
    L,
    x,
    y,
    w,
    row,
    t,
    task,
    method,
    ref,
    span=(0.35, 2.9),
    ticks=(0.5, 1, 2),
    left=20.5,
    right=22.5,
    words=None,
    sets=SETS,
):
    """One row per study: distribution, donors, mean ratio with its interval."""
    n = len(sets)
    a = S.ax(x + left, y, w - left - right, row * n)
    lo, hi = np.log2(span[0]), np.log2(span[1])
    a.set_xlim(lo, hi)
    a.set_ylim(n, 0)
    a.axvspan(lo, 0, color=light(LOWER, 0.10), lw=0)
    a.axvspan(0, hi, color=light(HIGHER, 0.10), lw=0)
    a.axvline(0, color=INK, lw=0.8, zorder=2)
    a.set_yticks([])
    a.spines['left'].set_visible(False)
    a.set_xticks(np.log2(ticks), [f'{v:g}' for v in ticks])
    a.set_xlabel(f'Error: {CALL[method].lower()} / {CALL[ref].lower()}')
    out = {}
    for v in ticks:
        if v != 1:
            a.axvline(np.log2(v), color='white', lw=0.8, zorder=1)
    for k, d in enumerate(sets):
        icon(S, d, x + 4, y + row * (k + 0.5), min(0.94, row / 9.6))
        lines(S, x + 8.8, y + row * (k + 0.5), TIGHT[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
        g = t[(t.dataset == d) & (t.task == task)]
        if not len(g):
            continue
        v, _ = collect.ratios(g, method, ref)
        v = v / np.log(2)
        s = collect.summary(v * np.log(2))
        out[d] = s
        c = HUE[d]
        b = k + 0.60
        if len(v) > 4:
            q = np.linspace(lo, hi, 300)
            p = gaussian_kde(v)(q)
            p = p / p.max() * 0.44
            a.fill_between(q, b - 0.06 - p, b - 0.06, color=light(c, 0.45), lw=0, zorder=3)
            a.plot(q, b - 0.06 - p, color=c, lw=0.6, zorder=3.1)
        size = 1.9 if len(v) > 40 else 2.8
        mm = (hi - lo) / (w - left - right)
        pos = swarm(np.clip(v, lo, hi) / mm, 0.26 * row / 2, size * 0.3528 * 0.98) / row
        a.scatter(np.clip(v, lo, hi), b + 0.19 + pos * 0.75, s=size**2, color=c, lw=0.3, edgecolors='white', zorder=4)
        if 'low' in s and s['n'] > 3:
            a.plot(np.log2([s['low'], s['high']]), [b - 0.03] * 2, color=INK, lw=1.6, zorder=5, solid_capstyle='butt')
        a.scatter([np.log2(s['ratio'])], [b - 0.03], marker='D', s=15, color='white', edgecolors=INK, lw=1, zorder=6)
        S.text(
            x + w - right + 1.3,
            y + row * (k + 0.5) - 0.5,
            f"{s['ratio']:.2f}" + (f" ({s['low']:.2f}–{s['high']:.2f})" if s['n'] > 3 else ''),
            fontsize=8,
        )
        S.text(x + w - right + 1.3, y + row * (k + 0.5) + 2.6, f"{s['lower_in']} of {s['n']} lower", fontsize=8)
        if k:
            a.axhline(k, color='white', lw=1.2, zorder=1.5)
    # what the two sides mean
    if words:
        one = x + left - np.log2(span[0]) / np.log2(span[1] / span[0]) * (w - left - right)
        for px, s_, c, side in ((one - 1.6, words[0], LOWER, -1), (one + 1.6, words[1], HIGHER, 1)):
            S.text(px, y - 1.5, s_, fontsize=8, ha='right' if side < 0 else 'left', color=dark(c, 0.85))
            arrow(L, (one, y - 0.5), (one + side * 9, y - 0.5), c=c, lw=0.9, ms=5)
    return out


def matrix(S, L, x, y, w, row, t, task, ref, groups, left=29.5, sets=SETS, head=23.5, gap=4.4):
    """Mean error ratio to the reference for every predictor (rows, in groups with a title) and study (columns);
    a ring marks the lowest error of each study.
    """
    cw = (w - left) / len(sets)
    best = {}
    tile = lambda px, yy, **k: L.add_patch(
        FancyBboxPatch((px + 0.3, yy + 0.3), cw - 0.6, row - 0.6, boxstyle='round,pad=0,rounding_size=.6', **k)
    )
    for k, d in enumerate(sets):
        icon(S, d, x + left + cw * (k + 0.5), y + 3.4, 0.8)
        S.fig.text((x + left + cw * (k + 0.5)) / S.w, 1 - (y + head - 0.6) / S.h, WORD[d], fontsize=8, rotation=90, ha='center', va='bottom', fontweight='bold', color=dark(HUE[d], 0.72))
    yy = y + head
    for title, methods in groups:
        S.text(x + 0.6, yy + gap - 1.1, title, fontsize=8, fontweight='bold', color=SOFT)
        L.plot([x + max(left + 0.4, 2.4 + 1.5 * len(title)), x + w - 0.4], [yy + gap - 2.1] * 2, color=HAIR, lw=0.6)
        yy += gap
        for m in methods:
            L.add_patch(FancyBboxPatch((x + 0.9, yy + row / 2 - 0.8), 1.6, 1.6, boxstyle='round,pad=.2,rounding_size=.5', fc=TILE[m], ec='none', zorder=3))
            S.text(x + 4.2, yy + row / 2 + 0.85, CALL[m], fontsize=8, fontweight='bold' if m == ref else 'normal')
            for k, d in enumerate(sets):
                g = t[(t.dataset == d) & (t.task == task)]
                px, mid = x + left + cw * k, dict(fontsize=8, ha='center')
                if not len(g) or m not in set(g.method):
                    tile(px, yy, fc='#f6f6f4', ec='none', zorder=2)
                    if len(g):
                        S.text(px + cw / 2, yy + row / 2 + 0.85, '–', **mid)
                    continue
                if m == ref:
                    s = dict(ratio=1.0, n=0)
                    tile(px, yy, fc='#e7e7e3', ec='none', zorder=2)
                    S.text(px + cw / 2, yy + row / 2 + 0.85, '1', **mid)
                else:
                    s = collect.summary(collect.ratios(g, m, ref)[0])
                    sure = s['n'] > 3 and (s['low'] > 1 or s['high'] < 1)
                    tile(px, yy, fc=tint(s['ratio']), ec='none', zorder=2)
                    S.text(px + cw / 2, yy + row / 2 + 0.85, f"{s['ratio']:.2f}" if s['ratio'] < 9.95 else f"{s['ratio']:.0f}", fontweight='bold' if sure else 'normal', color=ink(s['ratio']), **mid)
                if d not in best or s['ratio'] < best[d][0]:
                    best[d] = s['ratio'], px, yy
            yy += row
    for _, px, y1 in best.values():
        tile(px, y1, fc='none', ec=INK, lw=1.15, zorder=4)
    return yy


def key(S, L, x, y, w, ticks=(0.2, 0.5, 1, 2, 5), text=('lower error', 'higher error'), ring=None, beside=False):
    """Colour key of the error ratios; `ring` is the place for the sign of the best predictor;
    `beside` puts the words at the two ends of the bar instead of above it.
    """
    a = S.ax(x, y, w, 2, off=True)
    a.imshow(
        BALANCE(np.linspace(0, 1, 512))[None, :, :3], aspect='auto', extent=(0, 1, 0, 1), interpolation='bilinear'
    )
    for v in ticks:
        p = x + w * float(level(v))
        L.plot([p, p], [y + 2, y + 2.7], color=INK, lw=0.5)
        S.text(p, y + 5.2, f'{v:g}', fontsize=8, ha='center')
    if beside:
        S.text(x - 1.2, y + 1.8, text[0], fontsize=8, ha='right')
        S.text(x + w + 1.2, y + 1.8, text[1], fontsize=8)
    else:
        S.text(x, y - 1, text[0], fontsize=8)
        S.text(x + w, y - 1, text[1], fontsize=8, ha='right')
    if ring:
        L.add_patch(
            FancyBboxPatch(
                (ring + 0.3, y - 0.3), 4.2, 2.6, boxstyle='round,pad=0,rounding_size=.7', fc='none', ec=INK, lw=1.15
            )
        )
        S.text(ring + 5.5, y + 1.9, 'lowest error', fontsize=8)


def ends(a):
    """First and last number of the horizontal axis stay inside the panel."""
    v = a.get_xticklabels()
    v[0].set_ha('left')
    v[-1].set_ha('right')


def bare(a, d=None, a_=0.07):
    """No frame; a light ground in the colour of the study."""
    [v.set_visible(False) for v in a.spines.values()]
    if d:
        a.set_facecolor(light(HUE[d], a_))
    return a


def heads(S, y, spots, size=8):
    """Column titles in at most two lines of similar length, standing on the same line: (centre, text, colour)."""
    for x, text, c in spots:
        w = text.split(' ')
        rows = [text]
        if len(w) > 1 and len(text) > 8:
            cut = min(range(1, len(w)), key=lambda k: (max(len(' '.join(w[:k])), len(' '.join(w[k:]))), -k))
            rows = [' '.join(w[:cut]), ' '.join(w[cut:])]
        for k, r in enumerate(rows):
            S.text(x, y - 2.75 * (len(rows) - 1 - k), r, fontsize=size, fontweight='bold', ha='center', color=c)


def relief(S, L, x, y, w, h, z, box, d, seen=None, grey=False, fc='white', ec=HAIR, blur=3.2, ls='solid'):
    """Relief map of a group of cells; the observed cells as black lines."""
    L.add_patch(
        FancyBboxPatch(
            (x + 0.9, y + 0.9),
            w - 1.8,
            h - 1.8,
            boxstyle='round,pad=.9,rounding_size=1.3',
            fc=fc,
            ec=ec,
            lw=0.6,
            ls=ls,
            zorder=1,
        )
    )
    a = S.ax(x + 0.3, y + 0.3, w - 0.6, h - 0.6, off=True, lim=box, zorder=2)
    c = HUE[d]
    if z is not None:
        hills(
            a,
            *np.asarray(z).T,
            box,
            ['#dfe2e6', '#8b939c', '#2d333a'] if grey else [light(c, 0.20), c, dark(c, 0.35)],
            blur=blur,
            n=80,
        )
    if seen is not None:
        outline(a, *np.asarray(seen).T, box, blur=blur, n=80, levels=(0.1, 0.45, 0.8), lw=0.65)
    return a


def strip(S, L, y, d, f, who, e, shown, hidden, row, w, h=16.4, x0=15.2, gap=0.8, sep=4.0):
    """One donor: its samples in the order of time (the hidden one grey), then predictions of the hidden sample with
    its outline; below each prediction the error.
    """
    z = lambda v, m: f[f'{who}|{v}|{m}'][:, :2]
    tag = (lambda v: f'{v} h') if d == 'tcell' else (lambda v: f"{'Visit' if d == 'vaccine' else 'Day'} {v}")
    box = frame(
        np.concatenate([z(hidden, m) for m in [*row, 'observed']] + [z(v, 'sample') for v in shown if v != hidden]),
        0.115,
        0.5,
    )
    seen = z(hidden, 'observed')
    top, best = max(e[m] for m in row), f'{min(e[m] for m in row):.2f}'
    icon(S, d, 6.6, y + h / 2 - 2.4, 1.1)
    for j, word in enumerate(TIGHT[d].split('\n')):
        S.text(6.6, y + h / 2 + 5.2 + 2.9 * j, word, fontsize=8, ha='center', fontweight='bold', color=dark(HUE[d], 0.72))
    for k, v in enumerate(shown):
        x, now = x0 + (w + gap) * k, v == hidden
        relief(
            S,
            L,
            x,
            y,
            w,
            h,
            z(v, 'observed' if now else 'sample'),
            box,
            d,
            grey=now,
            ec=HIGHER if now else HAIR,
            ls=(0, (2.2, 1.5)) if now else 'solid',
        )
        S.text(x + w / 2, y + h + 2.8, tag(v), fontsize=8, ha='center')
    for k, m in enumerate(row):
        x = x0 + (w + gap) * (k + len(shown)) + sep
        relief(S, L, x, y, w, h, z(hidden, m), box, d, seen)
        long = w - 8.4
        bar = dict(boxstyle='round,pad=0,rounding_size=.55', ec='none')
        L.add_patch(FancyBboxPatch((x + 0.5, y + h + 1.4), long, 1.3, fc='#e9e9e6', **bar))
        L.add_patch(FancyBboxPatch((x + 0.5, y + h + 1.4), long * e[m] / top, 1.3, fc=TILE[m], zorder=2, **bar))
        S.text(
            x + w - 0.4,
            y + h + 2.8,
            f'{e[m]:.2f}',
            fontsize=8,
            ha='right',
            fontweight='bold' if f'{e[m]:.2f}' == best else 'normal',
        )


def ahead(S, L, x, y, w, value, days, fmt, cmap, low=(0, 1)):
    """Triangle: every earlier sample (rows) against every later one (columns)."""
    n = len(days) - 1
    c = w / n
    for i in range(n):
        for j in range(i + 1, n + 1):
            v = value.get((days[i], days[j]))
            px, py = x + c * (j - 1), y + c * i
            ok = v is not None and np.isfinite(v)
            q = np.clip((v - low[0]) / (low[1] - low[0]), 0, 1) if ok else 0
            L.add_patch(
                FancyBboxPatch(
                    (px + 0.18, py + 0.18),
                    c - 0.36,
                    c - 0.36,
                    boxstyle=f'round,pad=0,rounding_size={min(0.6, c * 0.12)}',
                    fc=cmap(q) if ok else '#f1f1ee',
                    ec='none',
                    zorder=2,
                )
            )
            if ok:
                S.text(
                    px + c / 2,
                    py + c / 2 + 0.8,
                    fmt(v),
                    fontsize=6 if c < 5 else 6.3,
                    ha='center',
                    color=on(cmap(q)[:3]),
                )
        S.text(x + c * i - 0.7, y + c * (i + 0.5) + 0.8, f'{days[i]}', fontsize=8, ha='right')
    for j in range(1, n + 1):
        S.text(x + c * (j - 0.5), y - 0.7, f'{days[j]}', fontsize=8, ha='center')


def square(S, L, x, y, w, d, above, below, days, low=None, high=None):
    """Every sample as a starting point against every later one.  Above the diagonal (start: row, target: column) an
    error ratio, below it (start: column, target: row) another one, or shares from 0 to 1 when their colours `low`
    are given; the diagonal names the times.  `high`: height, if the table is not square.
    """
    n = len(days)
    c = w / n
    r = (high or w) / n
    box = lambda i, j, **k: L.add_patch(
        FancyBboxPatch(
            (x + c * j + 0.18, y + r * i + 0.18),
            c - 0.36,
            r - 0.36,
            boxstyle=f'round,pad=0,rounding_size={min(0.6, c * 0.13)}',
            zorder=2,
            **k,
        )
    )
    for i in range(n):
        for j in range(n):
            at = (x + c * (j + 0.5), y + r * (i + 0.5) + 0.8)
            if i == j:
                box(i, j, fc=light(HUE[d], 0.16), ec='none')
                S.text(*at, f'{days[i]}', fontsize=8, ha='center', fontweight='bold', color=dark(HUE[d], 0.62))
                continue
            v = (above if j > i else below).get((days[min(i, j)], days[max(i, j)]))
            share = low is not None and j < i
            if v is None or not np.isfinite(v):
                box(i, j, fc='#f1f1ee', ec='none')
            elif share:
                box(i, j, fc=low(v), ec='none')
                S.text(*at, f'{100 * v:.0f}', fontsize=8, ha='center', color=on(low(v)[:3]))
            else:
                box(i, j, fc=tint(v), ec='none')
                S.text(
                    *at,
                    f'{v:.1f}' if v >= 0.095 else f'{v:.2f}' if c > 4.5 else '<0.1',
                    fontsize=8,
                    ha='center',
                    color=ink(v),
                )


def bar(S, x, y, w, cmap, ticks, h=2, size=8):
    """Colour bar with its numbers at both sides or below: ticks as (place 0 to 1, text)."""
    a = S.ax(x, y, w, h, off=True)
    a.imshow(cmap(np.linspace(0, 1, 512))[None, :, :3], aspect='auto', extent=(0, 1, 0, 1), interpolation='bilinear')
    for p, text in ticks:
        S.text(
            x + w * p + (-1 if p == 0 else 1 if p == 1 else 0),
            y + h - 0.15,
            text,
            fontsize=size,
            ha='right' if p == 0 else 'left',
        )
