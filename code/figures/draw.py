"""Hand-made vector drawings for the overview figure, written as SVG and turned into PDF with Inkscape.  python
draw.py
"""

import math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, 'art')


class Svg:
    def __init__(self, w, h, seed=1):
        self.w, self.h, self.body, self.defs, self.n, self.rng = w, h, [], [], 0, np.random.default_rng(seed)

    def add(self, s):
        self.body.append(s)

    def id(self):
        self.n += 1
        return f'g{self.n}'

    def linear(self, stops, x1=0, y1=0, x2=0, y2=1):
        i = self.id()
        s = ''.join(
            f'<stop offset="{o}" stop-color="{c}" stop-opacity="{a}"/>'
            for o, c, a in [(*q, 1) if len(q) == 2 else q for q in stops]
        )
        self.defs.append(f'<linearGradient id="{i}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{s}</linearGradient>')
        return f'url(#{i})'

    def radial(self, stops, cx=0.5, cy=0.5, r=0.5, fx=None, fy=None):
        i = self.id()
        s = ''.join(
            f'<stop offset="{o}" stop-color="{c}" stop-opacity="{a}"/>'
            for o, c, a in [(*q, 1) if len(q) == 2 else q for q in stops]
        )
        self.defs.append(
            f'<radialGradient id="{i}" cx="{cx}" cy="{cy}" r="{r}" fx="{fx if fx is not None else cx}" fy="{fy if fy is not None else cy}">{s}</radialGradient>'
        )
        return f'url(#{i})'

    def clip(self, inner):
        i = self.id()
        self.defs.append(f'<clipPath id="{i}">{inner}</clipPath>')
        return i

    def path(self, d, fill='none', stroke='none', sw=1, op=1, cap='round', extra=''):
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}" stroke-linecap="{cap}" stroke-linejoin="round" {extra}/>'
        )

    def ellipse(self, x, y, rx, ry=None, fill='none', stroke='none', sw=1, op=1, rot=0):
        self.add(
            f'<ellipse cx="{x:.2f}" cy="{y:.2f}" rx="{rx:.2f}" ry="{(rx if ry is None else ry):.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"'
            + (f' transform="rotate({rot:.1f} {x:.2f} {y:.2f})"' if rot else '')
            + '/>'
        )

    def open(self, clip=None, tr=None, op=None):
        self.add(
            '<g'
            + (f' clip-path="url(#{clip})"' if clip else '')
            + (f' transform="{tr}"' if tr else '')
            + (f' opacity="{op}"' if op else '')
            + '>'
        )

    def close(self):
        self.add('</g>')

    def text(self):
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w / 10}mm" height="{self.h / 10}mm" viewBox="0 0 {self.w} {self.h}"><defs>{"".join(self.defs)}</defs>{"".join(self.body)}</svg>'

    def save(self, name):
        os.makedirs(ART, exist_ok=True)
        open(os.path.join(ART, name + '.svg'), 'w').write(self.text())
        return name


def smooth(p, closed=True, t=0.5):
    """Smooth curve through points (Catmull-Rom splines as cubic Bezier curves)."""
    p = np.asarray(p, float)
    n = len(p)
    at = (lambda i: p[i % n]) if closed else (lambda i: p[min(max(i, 0), n - 1)])
    d = f'M{p[0][0]:.2f},{p[0][1]:.2f}'
    for i in range(n if closed else n - 1):
        a, b, c, e = at(i - 1), at(i), at(i + 1), at(i + 2)
        u, v = b + (c - a) * t / 3, c - (e - b) * t / 3
        d += f'C{u[0]:.2f},{u[1]:.2f} {v[0]:.2f},{v[1]:.2f} {c[0]:.2f},{c[1]:.2f}'
    return d + ('Z' if closed else '')


def blob(rng, x, y, rx, ry=None, n=9, rough=0.08, rot=0):
    ry = rx if ry is None else ry
    a = np.arange(n) / n * 2 * np.pi
    r = 1 + rng.normal(0, rough, n)
    c, s = math.cos(rot), math.sin(rot)
    q = np.c_[rx * r * np.cos(a), ry * r * np.sin(a)]
    return np.c_[x + q[:, 0] * c - q[:, 1] * s, y + q[:, 0] * s + q[:, 1] * c]


def spindle(s, x, y, L, W, rot, body, edge, nucleus, tails=1):
    """A fibroblast: long thin cell with an oval nucleus."""
    c, k = math.cos(rot), math.sin(rot)
    r = s.rng
    turn = lambda a, b: (x + a * c - b * k, y + a * k + b * c)
    w = lambda: r.uniform(0.75, 1.25)
    p = [
        (-L, r.uniform(-0.5, 0.5) * W),
        (-L * 0.55, -W * 0.34 * w()),
        (-L * 0.15, -W * w()),
        (L * 0.3, -W * 0.8 * w()),
        (L * 0.62, -W * 0.3 * w()),
        (L, r.uniform(-0.7, 0.7) * W),
        (L * 0.55, W * 0.38 * w()),
        (L * 0.12, W * w()),
        (-L * 0.28, W * 0.85 * w()),
        (-L * 0.6, W * 0.28 * w()),
    ]
    s.path(smooth([turn(*q) for q in p]), body, edge, 0.8)
    s.ellipse(*turn(0, 0), L * 0.2, W * 0.58, nucleus, rot=math.degrees(rot))


def finish(names, dpi=None):
    for n in names:
        subprocess.run(
            [
                'inkscape',
                os.path.join(ART, n + '.svg'),
                '--export-type=pdf',
                f'--export-filename={os.path.join(ART, n + ".pdf")}',
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ['pdftoppm', '-r', '300', '-png', '-singlefile', os.path.join(ART, n + '.pdf'), os.path.join(ART, n)],
            check=False,
            capture_output=True,
        )
    print(len(names), 'drawings')


# ---------- skin
def skin(stage, w=400, h=300):
    """A block of skin: 0 intact, 1 one day after the cut, 2 after a week, 3 after a month."""
    s = Svg(w, h, 11)
    r = s.rng
    box = s.clip(f'<rect x="1.5" y="0" width="{w - 3}" height="{h - 2}" rx="16"/>')
    s.open(clip=box)
    X = np.linspace(-10, w + 10, 106)
    mid = w / 2
    half = (0, 74, 56, 0)[stage]
    deep = (0, 126, 118, 0)[stage]
    surface = lambda x: (
        46
        + 3.2 * np.sin(np.asarray(x) / 27)
        + 1.6 * np.sin(np.asarray(x) / 9.7 + 1)
        + (4 * np.exp(-(((np.asarray(x) - mid) / 60) ** 2)) if stage == 3 else 0)
    )
    flat = np.exp(-(((X - mid) / 70) ** 4)) if stage == 3 else 0 * X
    # lower edge of the epidermis with its ridges
    base = 92 + (1 - flat) * (9 * np.sin(X / 13.5) + 4 * np.sin(X / 6.1 + 2)) + flat * 5
    fat = 236 + 5 * np.sin(X / 41 + 1)
    poly = lambda x, a, b: (
        'M' + 'L'.join(f'{p:.1f},{q:.1f}' for p, q in zip(np.r_[x, x[::-1]], np.r_[a, b[::-1]])) + 'Z'
    )
    # deep fat
    s.path(f'M0,{h - 90}H{w}V{h}H0Z', s.linear([(0, '#fbe3a4'), (1, '#f2c869')]))
    for x in np.arange(-6, w + 20, 27.5):
        for k, y in enumerate((248, 270.5, 293)):
            s.ellipse(x + 13.7 * (k % 2) + r.normal(0, 1.2), y + r.normal(0, 1), 13.6, 12.4, s_fat(s), '#e2ae4a', 1.1)
    # dermis
    s.path(poly(X, base - 6, fat), s.linear([(0, '#f9cbbd'), (0.55, '#fbdccf'), (1, '#f9d3c0')]))
    for _ in range(150):
        x, y = r.uniform(0, w), r.uniform(108, 230)
        if half and abs(x - mid) < half + 8 and y < 46 + deep + 14:
            continue
        if stage == 3 and abs(x - mid) < 62 and y < 176:
            continue
        L, a = r.uniform(12, 27), r.normal(0, 0.42)
        q = np.linspace(-1, 1, 5)
        p = np.c_[x + q * L * math.cos(a), y + q * L * math.sin(a) + 2.6 * np.sin(q * 5 + r.uniform(0, 6))]
        s.path(smooth(p, False), stroke=r.choice(['#ee9f8e', '#f2b3a2', '#e88f80']), sw=r.uniform(1.1, 2.3), op=0.62)

    # blood vessels
    def vessel(p, wd):
        d = smooth(p, False)
        s.path(d, stroke='#9f1d2b', sw=wd + 2.2)
        s.path(d, stroke='#d23b43', sw=wd)
        s.path(d, stroke='#f08a83', sw=wd * 0.28, op=0.85, extra=f'transform="translate(0,{-wd * 0.2:.1f})"')

    if stage in (0, 3):
        vessel([(-8, 214), (60, 206), (128, 217), (205, 209), (290, 219), (408, 206)], 10)
    else:
        vessel([(-8, 220), (70, 214), (140, 224), (205, 219), (290, 226), (408, 213)], 12)
    for p in ([(62, 206), (52, 178), (66, 150), (58, 122)], [(330, 214), (344, 182), (332, 152), (342, 124)]):
        vessel(p, 5.5)
    if stage == 0:
        vessel([(205, 209), (214, 178), (200, 150), (209, 122)], 5.5)
    # hair
    for hx, lean in ((112, -16),):
        s.path(
            smooth(
                [
                    (hx - 11, 60),
                    (hx - 13, 110),
                    (hx - 15, 158),
                    (hx - 13, 186),
                    (hx, 196),
                    (hx + 13, 184),
                    (hx + 10, 156),
                    (hx + 9, 110),
                    (hx + 9, 60),
                ],
                False,
            ),
            s.linear([(0, '#e79a86'), (1, '#c96d62')]),
            '#b45c53',
            1.2,
        )
        s.path(
            smooth([(hx - 0.5, 184), (hx - 2, 120), (hx + 2, 50), (hx + lean * -0.9, 4)], False),
            stroke='#4a2c22',
            sw=5,
        )
        s.ellipse(hx, 186, 7.5, 6.5, '#6d3b30')
    # the wound bed lies under the new skin
    if half:
        wound(s, stage, mid, half, deep, vessel)
    # epidermis; after a week two thin sheets grow in from the sides
    tip = {1: mid - half + 3, 2: mid - 13}.get(stage, 0)

    def layer(x):
        """Upper and lower edge of the epidermis."""
        up, low = np.asarray(surface(x), float), np.interp(x, X, base)
        d = np.abs(np.asarray(x) - mid)
        if stage == 2:
            g = np.clip((half + 6 - d) / (half + 6 - 13), 0, 1)
            up = up + 36 * g**0.8
            low = low + (up + 5 + 13 * (1 - g) - low) * np.clip(g * 1.9, 0, 1)
        return up, low

    parts = [X] if not half else [np.linspace(-10, tip, 60), np.linspace(2 * mid - tip, w + 10, 60)]
    for x in parts:
        s.path(poly(x, *layer(x)), s.linear([(0, '#f3b79f'), (0.6, '#e58f7c'), (1, '#cf6a63')]), '#b9564f', 1.1)
    inside = lambda x: not half or x < tip - 2 or x > 2 * mid - tip + 2
    # basal cells
    for x in np.arange(0, w, 8.6):
        if not inside(x):
            continue
        u, y = layer(x)
        y = float(y) - 7
        if y - u < 5:
            continue
        s.ellipse(x, y, 3.9, 6.2, '#d9776b', '#a94a48', 0.7)
        s.ellipse(x, y + 0.6, 2.1, 3.3, '#7c2c45')
    for y0, k in ((0.33, 0), (0.55, 5), (0.76, 2)):
        for x in np.arange(k, w, 14.5):
            if not inside(x):
                continue
            a, b = (float(v) for v in layer(x))
            b -= 14
            y = a + 8 + (b - a - 8) * y0 * 1.05
            if b - a > 14:
                s.ellipse(x + r.normal(0, 1.3), y, 6.6, 3.9 - y0, '#f2a893', '#c8706a', 0.6)
                s.ellipse(x, y, 2.3, 1.6, '#96405a')
    # horny layer
    s.path(poly(X, surface(X) - 5.5, surface(X) + 3.5), s.linear([(0, '#f7dcbb'), (1, '#e9b98f')]), '#cf9a70', 0.8)
    for k in range(3):
        s.path(
            'M' + 'L'.join(f'{p:.1f},{q:.1f}' for p, q in zip(X, surface(X) - 3.4 + 2.7 * k)),
            stroke='#d3a076',
            sw=0.6,
            op=0.8,
        )
    if half:
        crust(s, stage, mid, half)
    # scar with fibres in one direction
    if stage == 3:
        for y in np.arange(108, 178, 6.2):
            for _ in range(3):
                L = 66 * math.sqrt(max(0, 1 - ((y - 104) / 86) ** 2))
                a, b = np.sort(r.uniform(-1, 1, 2))
                q = np.linspace(min(a, -0.2 - r.uniform(0, 0.8)), max(b, 0.2), 6)
                s.path(
                    smooth(np.c_[mid + q * L, y + r.normal(0, 1.4) + 1.9 * np.sin(q * 7 + y)], False),
                    stroke=r.choice(['#df8478', '#ea9d91', '#d9776c', '#f0aea2']),
                    sw=r.uniform(1.5, 2.9),
                    op=0.75,
                )
        for x, y in ((mid - 34, 124), (mid + 20, 118), (mid - 6, 143), (mid + 34, 148), (mid - 28, 163)):
            spindle(s, x, y, 18, 3.8, r.normal(0, 0.08), '#8d79c9', '#54408f', '#3c2a70')
    # cells of the healthy dermis
    spots = [
        (34, 140, 0.3),
        (86, 172, -0.4),
        (160, 128, 0.5),
        (168, 184, -0.2),
        (246, 176, 0.35),
        (292, 136, -0.5),
        (372, 172, 0.3),
        (374, 128, -0.3),
        (30, 186, -0.2),
        (300, 190, 0.2),
        (246, 124, 0.1),
    ]
    for x, y, a in spots:
        if (half and abs(x - mid) < half + 22 and y < 60 + deep) or (stage == 3 and abs(x - mid) < 72 and y < 182):
            continue
        spindle(s, x, y, 18, 4.2, a, '#8d79c9', '#54408f', '#3c2a70')
    if stage == 1:
        for x, y in ((86, 196), (150, 192), (258, 196), (318, 180), (110 + 170, 168)):
            neutrophil(s, x, y, 8.5)
    if stage in (0, 3):
        for x, y in ((140, 160), (330, 160)):
            macrophage(s, x, y, 8)
    s.close()
    s.add(f'<rect x="1.5" y="42" width="{w - 3}" height="{h - 44}" rx="16" fill="none" stroke="none"/>')
    return s.save(f'skin{stage}')


def wound(s, stage, mid, half, deep, vessel):
    r = s.rng
    edge = [
        (mid - half - 3, 34),
        (mid - half + 3, 70),
        (mid - half + 10, 112),
        (mid - half * 0.62, 46 + deep),
        (mid, 58 + deep),
        (mid + half * 0.62, 45 + deep),
        (mid + half - 9, 110),
        (mid + half - 2, 70),
        (mid + half + 3, 34),
    ]
    area = smooth(edge, False) + 'Z'
    c = s.clip(f'<path d="{area}"/>')
    s.path(
        area,
        s.linear([(0, '#8d1f28'), (0.5, '#b23a3a'), (1, '#cf6257')])
        if stage == 1
        else s.linear([(0, '#f0988a'), (1, '#f8bfae')]),
    )
    s.open(clip=c)
    if stage == 1:
        for _ in range(95):
            x, y = r.uniform(mid - half, mid + half), r.uniform(48, 62 + deep)
            s.ellipse(
                x, y, 4.3, 3.1, r.choice(['#d8484a', '#c23540', '#e25f58']), '#7f1822', 0.6, rot=r.uniform(0, 180)
            )
            s.ellipse(x, y, 1.7, 1.1, '#a3222d', op=0.75)
        for _ in range(46):
            x, y, a = r.uniform(mid - half, mid + half), r.uniform(48, 60 + deep), r.uniform(0, 3.1)
            L = r.uniform(14, 34)
            s.path(
                smooth(
                    [
                        (x - L * math.cos(a), y - L * math.sin(a)),
                        (x + r.normal(0, 4), y + r.normal(0, 4)),
                        (x + L * math.cos(a), y + L * math.sin(a)),
                    ],
                    False,
                ),
                stroke='#f7d3b4',
                sw=0.9,
                op=0.75,
            )
        for x, y in ((mid - 42, 128), (mid - 12, 152), (mid + 30, 138), (mid + 6, 112), (mid + 44, 104)):
            neutrophil(s, x, y, 9.5)
    else:
        for _ in range(48):
            x, y, a = r.uniform(mid - half, mid + half), r.uniform(74, 58 + deep), r.normal(0, 0.8)
            L = r.uniform(9, 19)
            s.path(
                smooth(
                    [
                        (x - L * math.cos(a), y - L * math.sin(a)),
                        (x + r.normal(0, 3), y + r.normal(0, 3)),
                        (x + L * math.cos(a), y + L * math.sin(a)),
                    ],
                    False,
                ),
                stroke='#fbd9cb',
                sw=1.5,
                op=0.9,
            )
    s.close()
    if stage == 2:
        for p in (
            [
                (mid - 30, 214),
                (mid - 36, 180),
                (mid - 24, 150),
                (mid - 8, 144),
                (mid - 1, 160),
                (mid - 8, 190),
                (mid - 6, 216),
            ],
            [
                (mid + 18, 217),
                (mid + 16, 180),
                (mid + 24, 148),
                (mid + 37, 138),
                (mid + 42, 156),
                (mid + 34, 184),
                (mid + 38, 220),
            ],
        ):
            vessel(p, 4)
        for x, y, a in (
            (mid - 42, 126, 1.1),
            (mid - 16, 122, 0.2),
            (mid + 10, 118, -0.3),
            (mid + 8, 152, 1.3),
            (mid - 42, 156, 1.4),
            (mid + 36, 116, -0.7),
            (mid - 18, 170, 0.9),
            (mid + 27, 172, 1.5),
        ):
            spindle(s, x, y, 17, 4.2, a, '#8d79c9', '#54408f', '#3c2a70')
        for x, y in ((mid - 27, 106), (mid + 24, 132), (mid + 4, 101)):
            macrophage(s, x, y, 8.5)


def crust(s, stage, mid, half):
    r = s.rng
    half = half + 7
    k = np.linspace(-1, 1, 11)
    top = 40 - (17 if stage == 1 else 15) * (1 - np.abs(k) ** 2.6) + r.normal(0, 1.5, 11) * (np.abs(k) < 0.95)
    low = 43 + (20 if stage == 1 else 25) * (1 - np.abs(k) ** 2.2) + r.normal(0, 1.7, 11) * (np.abs(k) < 0.95)
    s.path(
        smooth(np.r_[np.c_[mid + k * half, top], np.c_[mid + k[::-1][1:-1] * half, low[::-1][1:-1]]], t=0.45),
        s.linear([(0, '#a3604a'), (0.45, '#743429'), (1, '#8a2f2c')]),
        '#4a1f1b',
        1.2,
    )
    for _ in range(16):
        q = r.uniform(-0.8, 0.8)
        x, y = mid + q * half, 38 + r.uniform(-9, 15) * (1 - q * q)
        s.path(
            smooth([(x - 8, y + r.uniform(-1, 2)), (x, y - r.uniform(1, 4)), (x + 8, y + r.uniform(-2, 2))], False),
            stroke=r.choice(['#c48468', '#4f211c']),
            sw=1,
            op=0.6,
        )


def s_fat(s):
    if not hasattr(s, 'fatfill'):
        s.fatfill = s.radial([(0, '#fffaf0'), (0.75, '#fdeec6'), (1, '#f7d98f')], fx=0.38, fy=0.34)
    return s.fatfill


def neutrophil(s, x, y, r):
    if not hasattr(s, 'nfill'):
        s.nfill = s.radial([(0, '#f4fbff'), (1, '#a9d2ec')], fx=0.38, fy=0.35)
    s.path(smooth(blob(s.rng, x, y, r, rough=0.05)), s.nfill, '#3f7fae', 1)
    for a, b in ((-0.42, -0.12), (0.02, 0.34), (0.4, -0.2)):
        s.ellipse(x + a * r, y + b * r, r * 0.32, r * 0.27, '#2f5f9a')


def macrophage(s, x, y, r):
    if not hasattr(s, 'mfill'):
        s.mfill = s.radial([(0, '#eafaf3'), (1, '#7fcbb0')], fx=0.38, fy=0.35)
    s.path(smooth(blob(s.rng, x, y, r * 1.12, r, n=11, rough=0.13)), s.mfill, '#2c8069', 1)
    s.path(
        smooth(
            [
                (x - r * 0.45, y - r * 0.1),
                (x, y - r * 0.5),
                (x + r * 0.5, y - r * 0.1),
                (x + r * 0.25, y + r * 0.1),
                (x, y - r * 0.08),
                (x - r * 0.25, y + r * 0.18),
            ]
        ),
        '#1f6a57',
    )


# ---------- cells in a round field of view
def field(name, seed, paint, tint=('#ffffff', '#f3eee4'), R=140, rim='#b9ab93'):
    s = Svg(2 * R + 8, 2 * R + 8, seed)
    c = R + 4
    s.R, s.c = R, c
    s.ellipse(c, c, R, fill=s.radial([(0, tint[0]), (0.72, tint[0]), (1, tint[1])]))
    s.open(clip=s.clip(f'<circle cx="{c}" cy="{c}" r="{R - 2}"/>'))
    paint(s)
    s.close()
    s.ellipse(c, c, R, stroke=rim, sw=3.2)
    s.path(
        f'M{c - R * 0.62:.1f},{c - R * 0.70:.1f}A{R * 0.94:.1f},{R * 0.94:.1f} 0 0 1 {c + R * 0.1:.1f},{c - R * 0.93:.1f}',
        stroke='#ffffff',
        sw=4,
        op=0.75,
    )
    return s.save(name)


def shade(s, key, light, dark):
    """A soft fill lit from the upper left, defined once per colour."""
    if not hasattr(s, 'fills'):
        s.fills = {}
    if key not in s.fills:
        s.fills[key] = s.radial([(0, light), (1, dark)], fx=0.36, fy=0.32, r=0.62)
    return s.fills[key]


def cell(s, x, y, r, light, dark, edge, core, rough=0.045, squash=1, rot=0, size=0.52, dot=True, sw=1.3):
    s.path(
        smooth(blob(s.rng, x, y, r, r * squash, n=9, rough=rough, rot=rot)),
        shade(s, light + dark, light, dark),
        edge,
        sw,
    )
    a, b = x + s.rng.normal(0, r * 0.06), y + s.rng.normal(0, r * 0.06)
    s.ellipse(
        a,
        b,
        r * size,
        r * size * (0.5 + 0.5 * squash) * 0.94,
        shade(s, 'n' + core[0], *core[:2]),
        core[2],
        sw * 0.6,
        rot=math.degrees(rot),
    )
    if dot:
        s.ellipse(a - r * 0.12, b - r * 0.08, r * 0.12, fill=core[2], op=0.8)


def pack(rng, n, inside, gap, tries=4000):
    """Up to n points that keep the distance `gap`."""
    p = []
    for _ in range(tries):
        q = rng.uniform(-1, 1, 2)
        if inside(q) and all(np.hypot(*(q - o)) > gap for o in p):
            p.append(q)
        if len(p) == n:
            break
    return np.array(p)


def polygons(points, clip_radius, shrink=0.93):
    """Cells of a sheet: Voronoi regions of the points, slightly shrunk."""
    from scipy.spatial import Voronoi

    v = Voronoi(np.r_[points, points * 50, [[60, 0], [-60, 0], [0, 60], [0, -60]]])
    out = []
    for k, q in enumerate(points):
        reg = v.regions[v.point_region[k]]
        if reg and -1 not in reg:
            p = v.vertices[reg]
            if np.hypot(*p.T).max() < clip_radius:
                out.append((q, q + (p - q) * shrink))
    return out


STEM = ('#dfe6ff', '#8fa3ea', '#4a5bb5', ('#8093e0', '#4655ad', '#2c3880'))


def colony(s, n=46, R=0.62, c=STEM):
    p = pack(s.rng, n, lambda q: np.hypot(*q) < R, 0.152)
    s.path(smooth(blob(s.rng, s.c, s.c, s.R * (R + 0.13), n=12, rough=0.03)), '#cfd8fb', '#8c9be0', 1.4, 0.55)
    for q in p[np.argsort(p[:, 1])]:
        cell(s, s.c + q[0] * s.R, s.c + q[1] * s.R, s.R * 0.098, *c, size=0.62)


def loose(s, colours, n=26, tail=0.1, seed_gap=0.27):
    p = pack(s.rng, n, lambda q: np.hypot(*q) < 0.9, seed_gap)
    for k, q in enumerate(p):
        c = colours[k % len(colours)]
        a = s.rng.uniform(0, 3.14)
        r = s.R * 0.115
        x, y = s.c + q[0] * s.R, s.c + q[1] * s.R
        m = s.rng.integers(3, 6)
        pts = []
        for u in a + 2 * math.pi * np.arange(m) / m + s.rng.normal(0, 0.22, m):
            L = r * s.rng.uniform(1.35, 2.05)
            w = math.pi / m
            pts += [
                (x + r * math.cos(u - w) * 0.84, y + r * math.sin(u - w) * 0.84),
                (x + r * 1.02 * math.cos(u - 0.3), y + r * 1.02 * math.sin(u - 0.3)),
                (x + L * math.cos(u), y + L * math.sin(u)),
                (x + r * 1.02 * math.cos(u + 0.3), y + r * 1.02 * math.sin(u + 0.3)),
            ]
        s.path(smooth(pts, t=0.8), shade(s, c[0] + c[1], c[0], c[1]), c[2], 1.3)
        s.ellipse(x, y, r * 0.52, r * 0.46, shade(s, 'n' + c[3][0], *c[3][:2]), c[3][2], 0.8, rot=math.degrees(a))
        s.ellipse(x - r * 0.1, y - r * 0.06, r * 0.11, fill=c[3][2], op=0.8)


MESO = ('#d9f5ea', '#6cc4a4', '#2d8466', ('#3f9d7d', '#1f6b52', '#154a39'))
PROG = ('#ffeccb', '#f3b254', '#b97413', ('#d48a2a', '#a4610e', '#6d3f08'))
MUSCLE = ('#ffd9d3', '#e0645c', '#9f2a2a', ('#8f2432', '#6a1424', '#430a16'))
FIBRO = ('#e6def8', '#a594d8', '#5f4b9c', ('#6c55b0', '#4a3786', '#30225c'))
ENDO = ('#f6f8cf', '#c9d95a', '#74891a', ('#93a92a', '#5f7411', '#3b4a08'))


def progenitors(s):
    p = pack(s.rng, 60, lambda q: np.hypot(*q) < 1.05, 0.235)
    for q, v in polygons(p, 1.5):
        k = PROG if s.rng.random() < 0.7 else MESO
        s.path(smooth(s.c + v * s.R, t=0.32), shade(s, k[0] + k[1], k[0], k[1]), k[2], 1.3)
        x, y = s.c + q * s.R
        s.ellipse(
            x, y, s.R * 0.058, s.R * 0.05, shade(s, 'n' + k[3][0], *k[3][:2]), k[3][2], 0.8, rot=s.rng.uniform(0, 180)
        )
        s.ellipse(x - 1.5, y - 1, 1.6, fill=k[3][2], op=0.8)


def muscle(s):
    """Heart muscle cells: long, with cross stripes; a few fibroblasts between them."""
    R, c = s.R, s.c
    for k, (x, y, a, L, W) in enumerate(
        [
            (-0.38, -0.62, -0.18, 0.46, 0.135),
            (0.42, -0.58, 0.12, 0.42, 0.13),
            (-0.1, -0.28, -0.08, 0.55, 0.15),
            (0.62, -0.22, 0.3, 0.34, 0.125),
            (-0.62, 0.02, -0.3, 0.36, 0.13),
            (0.2, 0.08, 0.06, 0.56, 0.155),
            (-0.32, 0.38, 0.16, 0.5, 0.145),
            (0.55, 0.42, -0.2, 0.42, 0.135),
            (0.08, 0.72, 0.02, 0.5, 0.13),
            (-0.66, -0.3, 0.55, 0.22, 0.1),
        ]
    ):
        x, y, L, W = c + x * R, c + y * R, L * R, W * R
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        at = lambda p, q: np.array([x, y]) + p * u + q * v
        pts = [
            (-L, -W * 0.35),
            (-L * 0.8, -W * 0.85),
            (-L * 0.3, -W),
            (L * 0.3, -W * 0.95),
            (L * 0.82, -W * 0.75),
            (L, -W * 0.1),
            (L * 0.86, W * 0.7),
            (L * 0.3, W),
            (-L * 0.3, W * 0.95),
            (-L * 0.85, W * 0.8),
        ]
        d = smooth([at(p * (1 + s.rng.normal(0, 0.02)), q * (1 + s.rng.normal(0, 0.08))) for p, q in pts], t=0.7)
        s.path(d, shade(s, 'm1', MUSCLE[0], MUSCLE[1]), MUSCLE[2], 1.6)
        s.open(clip=s.clip(f'<path d="{d}"/>'))
        for p in np.arange(-L, L, R * 0.036):
            q0, q1 = at(p, -W), at(p + 1.2, W)
            s.path(f'M{q0[0]:.1f},{q0[1]:.1f}L{q1[0]:.1f},{q1[1]:.1f}', stroke='#a5262c', sw=1.7, op=0.62)
        s.close()
        o = at(s.rng.normal(0, 4), 0)
        s.ellipse(*o, W * 0.62, W * 0.44, shade(s, 'mn', *MUSCLE[3][:2]), MUSCLE[3][2], 0.9, rot=math.degrees(a))
        s.ellipse(o[0] - 2, o[1] - 1, 1.8, fill='#2c0610', op=0.8)
    for x, y, a in (
        (-0.72, -0.72, 0.8),
        (0.12, -0.86, 0.1),
        (0.86, 0.1, 1.2),
        (-0.12, 0.1, -0.5),
        (-0.75, 0.62, -0.6),
        (0.6, 0.78, -0.5),
        (0.2, 0.4, 0.3),
    ):
        spindle(s, c + x * R, c + y * R, R * 0.17, R * 0.036, a, FIBRO[1], FIBRO[2], FIBRO[3][1])


def sheet(s):
    """Endoderm: a closed layer of flat cells."""
    p = pack(s.rng, 90, lambda q: np.hypot(*q) < 1.1, 0.2)
    for q, v in polygons(p, 1.6, 0.95):
        s.path(smooth(s.c + v * s.R, t=0.22), shade(s, ENDO[0] + ENDO[1], ENDO[0], ENDO[1]), ENDO[2], 1.3)
        x, y = s.c + q * s.R
        s.ellipse(
            x, y, s.R * 0.052, s.R * 0.046, shade(s, 'nn', *ENDO[3][:2]), ENDO[3][2], 0.8, rot=s.rng.uniform(0, 180)
        )
        s.ellipse(x - 1.4, y - 1, 1.5, fill=ENDO[3][2], op=0.8)


TREST = ('#f1e6ff', '#c3a3ea', '#7446ad', ('#9a6fd0', '#6a3fa3', '#43246f'))
TACT = ('#ffe3f3', '#e07fb6', '#a1306f', ('#b9487f', '#8a2458', '#560f35'))


def receptors(s, x, y, r, n, c, L=0.2):
    for k in range(n):
        a = 2 * math.pi * (k + 0.3) / n
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        p = np.array([x, y]) + u * r * 0.97
        q = p + u * r * L
        w = r * L * 0.55
        s.path(
            f'M{p[0]:.1f},{p[1]:.1f}L{q[0]:.1f},{q[1]:.1f}M{q[0]:.1f},{q[1]:.1f}L{(q + u * w + v * w)[0]:.1f},{(q + u * w + v * w)[1]:.1f}M{q[0]:.1f},{q[1]:.1f}L{(q + u * w - v * w)[0]:.1f},{(q + u * w - v * w)[1]:.1f}',
            stroke=c,
            sw=max(1.6, r * 0.075),
        )


def bead(s, x, y, r):
    s.ellipse(x, y, r, fill=shade(s, 'bead', '#ffffff', '#f0a53a'), stroke='#a96a10', sw=1.2)
    for k in range(9):
        a = 2 * math.pi * k / 9
        s.path(
            f'M{x + r * math.cos(a):.1f},{y + r * math.sin(a):.1f}l{r * 0.34 * math.cos(a):.1f},{r * 0.34 * math.sin(a):.1f}',
            stroke='#a96a10',
            sw=1.6,
        )


def tcell(stage):
    def paint(s):
        R, c = s.R, s.c
        if stage == 0:
            for q in pack(s.rng, 13, lambda q: np.hypot(*q) < 0.8, 0.4):
                x, y, r = c + q[0] * R, c + q[1] * R, R * 0.125
                receptors(s, x, y, r, 8, TREST[2])
                cell(s, x, y, r, *TREST, rough=0.02, size=0.74)
        if stage == 1:
            for x, y in ((-0.5, -0.45), (0.42, -0.5), (-0.05, 0.02), (0.55, 0.28), (-0.55, 0.42), (0.05, 0.66)):
                X, Y, r = c + x * R, c + y * R, R * 0.165
                receptors(s, X, Y, r, 9, TREST[2])
                cell(s, X, Y, r, '#f9e3fb', '#d08fd6', '#863a92', TREST[3], rough=0.03, size=0.66)
                a = s.rng.uniform(0, 6.28)
                for k in (0, 1.1):
                    bead(s, X + math.cos(a + k) * r * 1.62, Y + math.sin(a + k) * r * 1.62, R * 0.058)
        if stage == 2:
            for x, y in ((-0.42, -0.38), (0.42, -0.28), (-0.12, 0.42), (0.6, 0.5)):
                X, Y, r = c + x * R, c + y * R, R * 0.235
                receptors(s, X, Y, r, 11, TACT[2], 0.15)
                cell(s, X, Y, r, *TACT, rough=0.06, size=0.6)
                for _ in range(5):
                    a = s.rng.uniform(0, 6.28)
                    s.ellipse(
                        X + r * 0.76 * math.cos(a),
                        Y + r * 0.76 * math.sin(a),
                        r * 0.1,
                        r * 0.055,
                        '#f6b04a',
                        '#a96a10',
                        0.8,
                        rot=s.rng.uniform(0, 180),
                    )
                for _ in range(16):
                    a, d = s.rng.uniform(0, 6.28), s.rng.uniform(1.3, 1.75)
                    s.ellipse(X + r * d * math.cos(a), Y + r * d * math.sin(a), R * 0.015, fill='#e8902f', op=0.85)
            for x, y in ((0.02, -0.78), (-0.78, 0.12), (0.18, 0.02)):
                bead(s, c + x * R, c + y * R, R * 0.062)
        if stage == 3:
            for q in pack(s.rng, 24, lambda q: np.hypot(*q) < 0.86, 0.29):
                x, y, r = c + q[0] * R, c + q[1] * R, R * 0.122
                k = s.rng.random()
                receptors(s, x, y, r, 8, TACT[2] if k < 0.7 else TREST[2], 0.18)
                # a dividing cell
                if k < 0.3:
                    a = s.rng.uniform(0, 3.14)
                    u = np.array([math.cos(a), math.sin(a)]) * r * 0.78
                    for g in (-1, 1):
                        cell(s, x + g * u[0], y + g * u[1], r * 0.86, *TACT, rough=0.02, size=0.6)
                else:
                    cell(s, x, y, r, *(TACT if k < 0.7 else TREST), rough=0.03, size=0.66)

    return field(f'tcell{stage}', 40 + stage, paint, ('#fffdff', '#f1e6f4'), rim='#a98bb8')


# ---------- blood cells, one by one
def monocyte(s, x, y, r):
    s.path(
        smooth(blob(s.rng, x, y, r * 1.04, r, n=13, rough=0.045)),
        shade(s, 'mo', '#e3f2ff', '#7db4e4'),
        '#2a669f',
        1.8,
    )
    a = [
        (-0.52, 0.02),
        (-0.36, -0.46),
        (0.12, -0.56),
        (0.52, -0.26),
        (0.52, 0.22),
        (0.2, 0.38),
        (0.1, 0.1),
        (-0.06, -0.04),
        (-0.2, 0.28),
        (-0.42, 0.32),
    ]
    s.path(smooth([(x + p * r, y + q * r) for p, q in a]), shade(s, 'mon', '#5484bd', '#2b5388'), '#1b3a63', 1)
    for _ in range(9):
        u, d = s.rng.uniform(0, 6.28), s.rng.uniform(0.62, 0.84)
        s.ellipse(x + r * d * math.cos(u), y + r * d * math.sin(u), r * 0.05, fill='#ffffff', op=0.9)


def lymphocyte(s, x, y, r, kind):
    c = {
        'T': TREST,
        'NK': ('#dff7ef', '#63bd9c', '#1f7a5c', ('#3a9b7a', '#206c52', '#124434')),
        'B': ('#fff0d6', '#f2b45a', '#b87416', ('#d0872a', '#9d5f10', '#663a06')),
    }[kind]
    if kind == 'T':
        receptors(s, x, y, r, 10, c[2], 0.17)
    if kind == 'B':
        # antibodies on the surface
        for k in range(8):
            a = 2 * math.pi * (k + 0.5) / 8
            u = np.array([math.cos(a), math.sin(a)])
            v = np.array([-u[1], u[0]])
            p = np.array([x, y]) + u * r * 0.97
            q = p + u * r * 0.17
            s.path(
                f'M{p[0]:.1f},{p[1]:.1f}L{q[0]:.1f},{q[1]:.1f}L{(q + u * r * 0.15 + v * r * 0.13)[0]:.1f},{(q + u * r * 0.15 + v * r * 0.13)[1]:.1f}M{q[0]:.1f},{q[1]:.1f}L{(q + u * r * 0.15 - v * r * 0.13)[0]:.1f},{(q + u * r * 0.15 - v * r * 0.13)[1]:.1f}',
                stroke='#8c3f63',
                sw=r * 0.1,
            )
    cell(s, x, y, r, *c, rough=0.025, size=0.68 if kind != 'NK' else 0.56, sw=1.8)
    if kind == 'NK':
        for _ in range(13):
            u, d = s.rng.uniform(0, 6.28), s.rng.uniform(0.66, 0.86)
            s.ellipse(
                x + r * d * math.cos(u), y + r * d * math.sin(u), r * 0.062, fill='#e0567a', stroke='#8f2145', sw=0.6
            )


def redcell(s, x, y, r, rot=0, flat=0.8):
    s.ellipse(x, y, r, r * flat, shade(s, 'rb', '#f2837b', '#c5303b'), '#8d1c28', 1.1, rot=rot)
    s.ellipse(x, y, r * 0.5, r * flat * 0.48, '#a8222f', op=0.55, rot=rot)


def bloodfield(seed=5):
    def paint(s):
        R, c = s.R, s.c
        big = [
            (-0.44, -0.36, 'M', 0.25),
            (0.42, -0.42, 'T', 0.19),
            (0.4, 0.32, 'NK', 0.2),
            (-0.28, 0.46, 'B', 0.19),
            (0.02, -0.02, 'T', 0.17),
            (-0.76, 0.16, 'T', 0.15),
            (0.78, -0.02, 'M', 0.2),
            (0.05, -0.8, 'B', 0.16),
            (0.08, 0.82, 'M', 0.2),
        ]
        for q in pack(
            s.rng,
            60,
            lambda q: np.hypot(*q) < 1 and all(np.hypot(q[0] - b[0], q[1] - b[1]) > b[3] + 0.15 for b in big),
            0.17,
        ):
            redcell(s, c + q[0] * R, c + q[1] * R, R * 0.088, s.rng.uniform(0, 180), s.rng.uniform(0.6, 0.95))
        for x, y, k, r in big:
            (monocyte if k == 'M' else lymphocyte)(s, c + x * R, c + y * R, r * R, *(() if k == 'M' else (k,)))

    return field('blood', seed, paint, ('#fff9f6', '#f7dfd9'), rim='#c98d86')


def single(kind):
    s = Svg(120, 120, 3)
    (monocyte if kind == 'M' else lymphocyte)(s, 60, 60, 43 if kind == 'M' else 40, *(() if kind == 'M' else (kind,)))
    return s.save('cell' + kind)


def syringe(name='syringe', liquid=('#d8f0ff', '#7cc0ea')):
    """Vial and syringe."""
    s = Svg(330, 280, 7)
    s.ellipse(92, 262, 62, 9, '#000000', op=0.07)
    s.path(
        'M44,118Q44,100 60,94L60,78H124L124,94Q140,100 140,118V240Q140,256 124,256H60Q44,256 44,240Z',
        s.linear([(0, '#eef6fb'), (0.25, '#ffffff'), (1, '#c8dbe6')], 0, 0, 1, 0),
        '#6d8a9a',
        2.4,
    )
    s.path(
        'M47,158H137V239Q137,253 123,253H61Q47,253 47,239Z',
        s.linear([(0, liquid[0]), (1, liquid[1])], 0, 0, 1, 0),
        op=0.9,
    )
    s.path('M58,150V236', stroke='#ffffff', sw=6, op=0.75)
    s.path(
        'M54,56H130Q134,56 134,60V80Q134,84 130,84H54Q50,84 50,80V60Q50,56 54,56Z',
        s.linear([(0, '#8fa9bb'), (0.35, '#dfe9f0'), (1, '#6d889b')], 0, 0, 1, 0),
        '#4f697b',
        2,
    )
    s.path('M62,46H122V57H62Z', '#c94f4f', '#8d2f33', 1.6)
    s.path('M52,176H132V222H52Z', '#ffffff', '#9fb4c0', 1.2, 0.96)
    for k, L in enumerate((58, 44, 52)):
        s.path(f'M62,{187 + 12 * k}h{L}', stroke='#e07a3f' if k == 0 else '#9db2be', sw=4)
    s.open(tr='rotate(38 200 130)')
    s.path(
        'M187,-22H213V-14H204V22H196V-14H187Z',
        s.linear([(0, '#8fa9bb'), (0.5, '#eef4f8'), (1, '#7f99ab')], 0, 0, 1, 0),
        '#4f697b',
        1.8,
    )
    s.path('M180,18H220V30H180Z', '#dfe9f0', '#4f697b', 1.8)
    s.path(
        'M184,30H216V168Q216,176 208,177H192Q184,176 184,168Z',
        s.linear([(0, '#e9f3f8'), (0.3, '#ffffff'), (1, '#c4d6e0')], 0, 0, 1, 0),
        '#4f697b',
        2,
    )
    s.path(
        'M186,92H214V167Q214,174 207,175H193Q186,174 186,167Z', s.linear([(0, liquid[0]), (1, liquid[1])], 0, 0, 1, 0)
    )
    s.path('M186,82H214V93H186Z', '#4a5d6a')
    for k in range(8):
        s.path(f'M206,{44 + 16 * k}h9', stroke='#5d7685', sw=1.8)
    s.path('M194,177H206L203,194H197Z', '#c94f4f', '#8d2f33', 1.4)
    s.path('M200,194V248', stroke='#8297a5', sw=3.2)
    s.close()
    s.ellipse(127, 226, 0)
    return s.save(name)


def tube():
    s = Svg(110, 280, 7)
    d = 'M30,40H80V232Q80,258 55,258Q30,258 30,232Z'
    s.path(d, s.linear([(0, '#e9f1f5'), (0.3, '#ffffff'), (1, '#c6d6df')], 0, 0, 1, 0), '#6d8a9a', 2.4)
    s.open(clip=s.clip(f'<path d="{d}"/>'))
    s.path('M30,86H80V160H30Z', s.linear([(0, '#fff1b8'), (0.35, '#fff8da'), (1, '#efc75a')], 0, 0, 1, 0))
    s.path('M30,158H80V170H30Z', '#fbeee6')
    s.path('M30,169H80V262H30Z', s.linear([(0, '#c42f36'), (0.3, '#e4605c'), (1, '#8f1a24')], 0, 0, 1, 0))
    s.close()
    s.path(
        'M24,20H86Q90,20 90,24V46Q90,50 86,50H24Q20,50 20,46V24Q20,20 24,20Z',
        s.linear([(0, '#6f5aa8'), (0.35, '#a693d6'), (1, '#4d3b82')], 0, 0, 1, 0),
        '#3a2b66',
        2,
    )
    s.path('M39,60V236', stroke='#ffffff', sw=5, op=0.6)
    return s.save('tube')


def heart():
    """The heart from the front."""
    s = Svg(260, 300, 9)
    red, blue = (
        s.linear([(0, '#f08a7e'), (1, '#c8323a')], 0, 0, 1, 0),
        s.linear([(0, '#8fb3e2'), (1, '#4470b5')], 0, 0, 1, 0),
    )
    # upper vena cava
    s.path('M66,120C58,86 60,48 66,16H92C90,50 92,84 98,112Z', blue, '#2b4b82', 2.2)
    # aorta
    s.path(
        'M104,122C98,72 112,30 150,28C190,28 204,60 200,96L176,100C178,76 170,58 152,58C134,58 130,84 134,122Z',
        red,
        '#8a1f28',
        2.4,
    )
    for x, a in ((128, -8), (150, 0), (172, 9)):
        s.path(f'M{x - 7},38L{x - 8 + a * 0.6:.0f},6H{x + 7 + a * 0.6:.0f}L{x + 7},36Z', red, '#8a1f28', 2)
    # pulmonary artery
    s.path(
        'M120,150C122,118 138,96 168,92C196,88 214,82 236,74L242,96C222,106 204,112 184,116C164,122 154,136 154,156Z',
        blue,
        '#2b4b82',
        2.4,
    )
    s.path(
        'M60,118C34,126 20,156 26,190C36,236 84,276 150,292C196,266 230,220 226,170C222,132 192,114 160,124C140,130 128,136 118,134C98,130 82,112 60,118Z',
        s.radial([(0, '#f59a8c'), (0.45, '#de5a55'), (1, '#a8252f')], fx=0.38, fy=0.3, r=0.7),
        '#7d1722',
        2.8,
    )
    s.path(
        'M60,118C40,124 26,146 28,172C44,176 66,166 78,148C84,138 80,122 60,118Z',
        s.linear([(0, '#f2a093'), (1, '#c9474a')]),
        '#7d1722',
        2,
    )
    s.path(
        'M196,122C214,128 226,146 226,166C212,166 196,156 190,142C186,132 188,122 196,122Z',
        s.linear([(0, '#f2a093'), (1, '#c9474a')]),
        '#7d1722',
        2,
    )
    for p, w in (
        ([(150, 134), (142, 164), (146, 196), (140, 230), (148, 268)], 4.4),
        ([(145, 184), (166, 200), (180, 224), (182, 244)], 3),
        ([(143, 160), (164, 166), (186, 186), (200, 206)], 3),
        ([(141, 214), (120, 226), (104, 246)], 2.8),
        ([(82, 160), (96, 184), (92, 210), (74, 226)], 3.4),
        ([(95, 192), (112, 200), (120, 214)], 2.6),
    ):
        s.path(smooth(p, False), stroke='#8d1a26', sw=w + 1.6)
        s.path(smooth(p, False), stroke='#ffc9a8', sw=w * 0.55)
    s.path('M52,150C48,168 54,192 70,212', stroke='#ffffff', sw=7, op=0.35)
    return s.save('heart')


def gut():
    """Organs that come from the endoderm: gullet, stomach, liver, pancreas, gut."""
    s = Svg(260, 300, 9)
    s.path('M118,6C116,40 120,60 128,84C134,102 150,104 162,92', stroke='#a9560f', sw=21)
    s.path('M118,6C116,40 120,60 128,84C134,102 150,104 162,92', stroke='#f4b183', sw=17)
    s.path(
        'M128,82C150,66 196,66 212,98C226,130 200,166 160,166C138,166 126,156 114,160C106,162 100,154 104,146C116,132 134,134 140,120C144,108 130,100 128,82Z',
        s.radial([(0, '#ffd9b5'), (1, '#e88a4a')], fx=0.4, fy=0.3, r=0.7),
        '#a9560f',
        2.4,
    )
    s.path(
        'M14,104C28,74 82,66 124,84C134,90 132,108 116,118C90,134 70,142 48,158C28,168 10,140 14,104Z',
        s.radial([(0, '#d98a72'), (1, '#93402f')], fx=0.36, fy=0.3, r=0.7),
        '#5e2519',
        2.4,
    )
    s.path('M84,74C80,96 74,118 64,146', stroke='#5e2519', sw=1.8, op=0.7)
    s.path(
        'M96,176C120,164 160,184 206,168C220,164 222,180 208,186C172,202 128,196 104,194C90,192 86,182 96,176Z',
        s.linear([(0, '#ffe7a3'), (1, '#e2ac34')]),
        '#9a6c0c',
        2.2,
    )
    g = [
        (60, 196),
        (44, 214),
        (62, 232),
        (96, 220),
        (130, 214),
        (166, 218),
        (200, 212),
        (214, 232),
        (194, 248),
        (156, 242),
        (120, 240),
        (84, 246),
        (58, 256),
        (68, 280),
        (106, 276),
        (146, 268),
        (186, 276),
        (206, 292),
    ]
    s.path(smooth(g, False), stroke='#a9560f', sw=21)
    s.path(smooth(g, False), stroke='#f6b795', sw=17)
    s.path(smooth(g, False), stroke='#fde0cd', sw=4.5, op=0.8, extra='transform="translate(-1.5,-3)"')
    return s.save('gut')


def person(name='person', c='#3f4854'):
    s = Svg(90, 100, 2)
    s.path('M8,98C8,66 24,56 45,56C66,56 82,66 82,98Z', c)
    s.ellipse(45, 28, 22, 24, c)
    return s.save(name)


def clock():
    s = Svg(100, 100, 2)
    s.ellipse(50, 50, 42, fill='#ffffff', stroke='#3f4854', sw=11)
    s.path('M50,26V52L67,62', stroke='#3f4854', sw=10)
    return s.save('clock')


NPC = ('#efe3d6', '#c99a6e', '#7c4f2a', ('#a8713f', '#7a4a22', '#4c2c12'))
YOUNG = ('#f7e3c8', '#dea25c', '#92571c', ('#b06f2b', '#7f4814', '#4d2a0a'))
GLIA = ('#dfeee6', '#8fc3a6', '#3f7d5d', ('#4f9271', '#2f6a4d', '#1c4633'))
AIRWAY = ('#e4f5e4', '#93cf98', '#3c8a48', ('#4a9a56', '#2c6d38', '#184322'))
GOBLET = ('#fff3cf', '#f0c863', '#a97a14', ('#c08e25', '#8c620c', '#583c05'))
BASAL = ('#d9e8f7', '#9bbfe3', '#4a78a8', ('#5b88b8', '#3a6494', '#213f63'))


def virus(s, x, y, r, spikes=13):
    """A coronavirus: a ball with club-shaped spikes."""
    a = s.rng.uniform(0, 6.28)
    for k in range(spikes):
        u = a + 2 * math.pi * k / spikes
        s.path(f'M{x + r * 0.9 * math.cos(u):.1f},{y + r * 0.9 * math.sin(u):.1f}L{x + r * 1.32 * math.cos(u):.1f},{y + r * 1.32 * math.sin(u):.1f}', stroke='#a02c52', sw=r * 0.12)
        s.ellipse(x + r * 1.4 * math.cos(u), y + r * 1.4 * math.sin(u), r * 0.17, r * 0.13, fill='#d8456f', stroke='#8a1f43', sw=r * 0.04, rot=math.degrees(u) + 90)
    s.ellipse(x, y, r, fill=shade(s, 'virus', '#ffd7df', '#e0708c'), stroke='#a02c52', sw=r * 0.09)
    for q in pack(s.rng, 7, lambda q: np.hypot(*q) < 0.66, 0.42):
        s.ellipse(x + q[0] * r, y + q[1] * r, r * 0.1, fill='#a02c52', op=0.55)


def tall(s, x, w, t, f, m, col):
    """Body of a tall cell of the airway, from its upper edge t to its foot f."""
    s.path(
        f'M{x + 1:.1f},{t:.1f}Q{x + w / 2:.1f},{t - 5:.1f} {x + w - 1:.1f},{t:.1f}C{x + w - m:.1f},{(t + f) / 2:.1f} {x + w * 0.74:.1f},{f - 12:.1f} {x + w * 0.62:.1f},{f:.1f}H{x + w * 0.38:.1f}C{x + w * 0.26:.1f},{f - 12:.1f} {x + m:.1f},{(t + f) / 2:.1f} {x + 1:.1f},{t:.1f}Z',
        shade(s, col[0] + col[1], col[0], col[1]), col[2], 1.4,
    )


def cilia():
    """One cell of the lining of the nose, as a sign."""
    s = Svg(86, 120, 3)
    x, w, t, f = 14, 58, 32, 114
    for u in np.linspace(x + 6, x + w - 6, 7):
        b = s.rng.uniform(-3, 3)
        s.path(f'M{u:.1f},{t:.1f}Q{u + b * 0.2:.1f},{t - 13:.1f} {u + b:.1f},{t - 25:.1f}', stroke='#4c9159', sw=3.4)
    tall(s, x, w, t, f, 2, AIRWAY)
    s.ellipse(x + w / 2, 70, 12, 15, shade(s, 'n' + AIRWAY[3][0], *AIRWAY[3][:2]), AIRWAY[3][2], 1.6)
    return s.save('cilia')


def airway(infected):
    """Lining of the nose: tall cells with cilia, mucus cells, small basal cells, and lymphocytes below."""

    def paint(s):
        R, c, rng = s.R, s.c, s.rng
        top, floor, x = c - R * 0.06, c + R * 0.42, c - R * 1.04
        s.path(f'M{c - R},{floor + R * 0.1}H{c + R}V{c + R}H{c - R}Z', '#f8e9e3')
        s.path(f'M{c - R},{floor + R * 0.1}H{c + R}', stroke='#c9a79a', sw=3)
        k = 0
        while x < c + R:
            w = R * rng.uniform(0.185, 0.225)
            mucus = k % 4 == 2
            col = GOBLET if mucus else AIRWAY
            t = top + rng.uniform(-3, 3)
            if not mucus:
                for u in np.linspace(x + w * 0.12, x + w * 0.88, 6):
                    b = rng.uniform(-4, 4)
                    s.path(f'M{u:.1f},{t:.1f}Q{u + b * 0.2:.1f},{t - R * 0.07:.1f} {u + b:.1f},{t - R * 0.135:.1f}', stroke='#5fa56a', sw=2)
            f = floor + R * 0.06
            tall(s, x, w, t, f, w * (0.1 if mucus else 0.06), col)
            if mucus:
                for q in pack(rng, 9, lambda q: np.hypot(*q) < 0.95, 0.5):
                    s.ellipse(x + w / 2 + q[0] * w * 0.32, t + R * 0.13 + q[1] * R * 0.085, w * 0.115, fill='#fffbe9', stroke='#c89a34', sw=0.9)
            s.ellipse(x + w / 2, t + (f - t) * (0.66 if mucus else 0.5), w * 0.23, w * 0.32, shade(s, 'n' + col[3][0], *col[3][:2]), col[3][2], 0.9)
            if infected and not mucus and k % 3 != 1:
                for _ in range(3):
                    s.ellipse(x + w * rng.uniform(0.3, 0.7), t + (f - t) * rng.uniform(0.12, 0.34), 2.7, fill='#d8456f', stroke='#8a1f43', sw=0.8)
            s.ellipse(x + w, f - R * 0.035, w * 0.27, w * 0.24, shade(s, BASAL[0] + BASAL[1], *BASAL[:2]), BASAL[2], 1)
            s.ellipse(x + w, f - R * 0.035, w * 0.13, w * 0.12, BASAL[3][0])
            x += w
            k += 1
        spots = [(-0.52, 0.68), (0.34, 0.66)] if not infected else [(-0.58, 0.64), (-0.22, 0.75), (0.12, 0.64), (0.47, 0.72), (0.02, 0.9)]
        for u, v in spots:
            lymphocyte(s, c + u * R, c + v * R, R * 0.115, 'T')
        for u, v, r in ((-0.52, -0.5, 0.1), (0.1, -0.62, 0.115), (0.56, -0.42, 0.095), (-0.14, -0.36, 0.075)) if infected else ():
            virus(s, c + u * R, c + v * R, r * R)

    return paint


def particle():
    s = Svg(120, 120, 8)
    virus(s, 60, 60, 36, 14)
    return s.save('virus')


def neuron(s, x, y, r, rot, reach, colours, arms=4):
    """A nerve cell: body with branched arms and one long axon."""
    rng = s.rng
    axon = [(x, y)]
    u = rot
    for _ in range(5):
        u += rng.normal(0, 0.28)
        axon.append((axon[-1][0] + reach / 5 * math.cos(u), axon[-1][1] + reach / 5 * math.sin(u)))
    s.path(smooth(axon, False), stroke=colours[2], sw=r * 0.34)
    s.path(smooth(axon, False), stroke=colours[1], sw=r * 0.2)
    for d in (-0.45, 0.4):
        e = axon[-1]
        s.path(smooth([e, (e[0] + r * 0.9 * math.cos(u + d * 0.6), e[1] + r * 0.9 * math.sin(u + d * 0.6)), (e[0] + r * 1.7 * math.cos(u + d), e[1] + r * 1.7 * math.sin(u + d))], False), stroke=colours[2], sw=r * 0.18)
        s.ellipse(e[0] + r * 1.75 * math.cos(u + d), e[1] + r * 1.75 * math.sin(u + d), r * 0.17, fill=colours[1], stroke=colours[2], sw=0.8)
    pts = []
    for k in range(arms):
        v = rot + math.pi + (k - (arms - 1) / 2) * 1.05 + rng.normal(0, 0.12)
        L = r * rng.uniform(2.0, 2.7)
        a, b = (x + r * 0.8 * math.cos(v), y + r * 0.8 * math.sin(v)), (x + L * math.cos(v + 0.12), y + L * math.sin(v + 0.12))
        s.path(smooth([a, ((a[0] + b[0]) / 2 + rng.normal(0, r * 0.1), (a[1] + b[1]) / 2), b], False), stroke=colours[2], sw=r * 0.36)
        s.path(smooth([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), b], False), stroke=colours[1], sw=r * 0.2)
        for d in (-0.5, 0.45):
            s.path(f'M{b[0]:.1f},{b[1]:.1f}L{b[0] + r * 0.8 * math.cos(v + d):.1f},{b[1] + r * 0.8 * math.sin(v + d):.1f}', stroke=colours[2], sw=r * 0.2)
    for k in range(9):
        v = rot + 2 * math.pi * k / 9
        pts.append((x + r * (1.12 if k in (0, 3, 4, 5, 6) else 0.94) * math.cos(v), y + r * (1.12 if k in (0, 3, 4, 5, 6) else 0.94) * math.sin(v)))
    s.path(smooth(pts), shade(s, colours[0] + colours[1], *colours[:2]), colours[2], 1.4)
    s.ellipse(x, y, r * 0.5, r * 0.5, shade(s, 'n' + colours[3][0], *colours[3][:2]), colours[3][2], 0.9)
    s.ellipse(x - r * 0.1, y - r * 0.08, r * 0.13, fill=colours[3][2])


def rosettes(s):
    """Dividing precursor cells in rosettes."""
    for u, v, n, b in ((-0.36, -0.28, 15, 0.46), (0.44, 0.02, 14, 0.42), (-0.2, 0.52, 14, 0.42), (0.36, -0.7, 11, 0.32), (0.42, 0.72, 11, 0.32), (-0.88, 0.2, 10, 0.3), (-0.72, -0.78, 9, 0.26), (0.97, -0.42, 9, 0.28)):
        x, y = s.c + u * s.R, s.c + v * s.R
        for k in range(n):
            a = 2 * math.pi * k / n + s.rng.normal(0, 0.05)
            m = b * s.R * 0.62
            q = [(0.2 * b * s.R, 0), (m, -b * s.R * 0.165), (b * s.R * 1.0, -b * s.R * 0.12), (b * s.R * 1.06, 0), (b * s.R * 1.0, b * s.R * 0.12), (m, b * s.R * 0.165)]
            s.path(smooth([(x + p * math.cos(a) - w * math.sin(a), y + p * math.sin(a) + w * math.cos(a)) for p, w in q], t=0.7), shade(s, NPC[0] + NPC[1], *NPC[:2]), NPC[2], 1.1)
            s.ellipse(x + m * 1.12 * math.cos(a), y + m * 1.12 * math.sin(a), b * s.R * 0.17, b * s.R * 0.1, shade(s, 'n' + NPC[3][0], *NPC[3][:2]), NPC[3][2], 0.7, rot=math.degrees(a))
        s.ellipse(x, y, b * s.R * 0.17, fill='#fffaf3', stroke=NPC[2], sw=1)


def nerves(n, reach, r, glia, seed_gap):
    def paint(s):
        p = pack(s.rng, n, lambda q: np.hypot(*q) < 0.86, seed_gap)
        for q in pack(s.rng, glia, lambda q: np.hypot(*q) < 0.95 and all(np.hypot(*(q - o)) > 0.2 for o in p), 0.24):
            cell(s, s.c + q[0] * s.R, s.c + q[1] * s.R, s.R * 0.075, *(GLIA if reach > 60 else NPC), size=0.6)
        for q in p:
            a = math.atan2(-q[1], -q[0]) + s.rng.normal(0, 0.5)
            neuron(s, s.c + q[0] * s.R, s.c + q[1] * s.R, r, a, reach, YOUNG, 3 if reach < 60 else 4)

    return paint


def brain():
    """The brain from the left side."""
    s = Svg(300, 250, 3)
    s.path('M168,168C176,190 178,214 172,240H200C204,216 208,196 214,176Z', s.linear([(0, '#e7b99b'), (1, '#c98d68')]), '#8a5433', 2.4)
    s.path('M186,164C204,150 246,146 262,164C274,180 256,204 230,206C206,206 184,190 186,164Z', s.radial([(0, '#f3cdb4'), (1, '#cf8f6c')], fx=0.4, fy=0.3, r=0.7), '#8a5433', 2.6)
    for d in ('M196,170C214,160 240,158 258,168', 'M194,180C214,172 240,170 258,180', 'M202,192C218,186 236,184 250,190'):
        s.path(d, stroke='#a3663f', sw=1.8)
    s.path(
        'M24,122C14,96 30,64 58,52C74,26 112,12 146,18C182,8 226,24 244,54C272,68 284,102 272,130C266,152 240,164 214,162C200,172 178,172 164,166C150,182 116,186 96,172C80,164 82,150 90,144C64,152 30,146 24,122Z',
        s.radial([(0, '#fbdcc6'), (0.7, '#eeb491'), (1, '#d68f68')], fx=0.38, fy=0.28, r=0.75), '#8a5433', 3,
    )
    for d in (
        'M90,144C116,146 142,138 160,122C174,110 194,108 208,112', 'M150,20C142,40 156,52 148,70C142,84 154,94 146,108', 'M178,20C172,38 186,50 178,68C172,82 186,92 182,106',
        'M58,54C72,62 72,78 88,82C102,86 104,102 120,100', 'M30,104C48,98 58,108 72,102C80,100 84,110 94,112', 'M98,30C104,46 96,56 108,68C118,76 122,70 130,80', 'M214,30C208,46 222,56 214,72C208,84 222,92 232,88',
        'M246,58C240,72 252,82 246,96C242,106 252,114 262,112', 'M110,160C130,166 148,160 162,148C176,138 196,140 210,146', 'M224,112C232,122 228,134 240,142', 'M42,78C52,74 56,82 64,80',
    ):
        s.path(d, stroke='#b06f49', sw=2.6)
    return s.save('brain')


def all_drawings():
    out = [skin(k) for k in range(4)]
    out += [
        field('stem0', 21, colony),
        field('stem1', 22, lambda s: loose(s, (MESO, MESO, MESO, STEM))),
        field('stem2', 23, progenitors),
        field('stem3', 24, muscle),
        heart(),
    ]
    out += (
        [tcell(k) for k in range(4)]
        + [bloodfield()]
        + [single(k) for k in ('M', 'T', 'NK', 'B')]
        + [syringe(), syringe('syringe2', ('#d5f5ec', '#4fc0a8')), tube()]
    )
    out += [
        field('endo0', 31, colony),
        field('endo1', 32, lambda s: loose(s, (STEM, ENDO, STEM), 30, seed_gap=0.25)),
        field('endo2', 33, lambda s: loose(s, (ENDO, ENDO, ENDO, MESO), 30, seed_gap=0.25)),
        field('endo3', 34, sheet),
        gut(),
        person(),
        person('person2', '#c9304b'),
        person('person3', '#c4c9d0'),
        clock(),
    ]
    out += [
        field('airway0', 41, airway(False)),
        field('airway1', 42, airway(True)),
        particle(),
        cilia(),
        field('nerve0', 43, rosettes, ('#ffffff', '#f3ebe2')),
        field('nerve1', 44, nerves(9, 46, 15, 12, 0.5), ('#ffffff', '#f3ebe2')),
        field('nerve2', 45, nerves(11, 104, 13.5, 8, 0.42), ('#ffffff', '#f3ebe2')),
        brain(),
    ]
    return out


if __name__ == '__main__':
    names = all_drawings()
    finish([n for n in names if len(sys.argv) < 2 or n.startswith(tuple(sys.argv[1:]))])
