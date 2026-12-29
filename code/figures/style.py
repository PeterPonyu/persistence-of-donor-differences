"""Shared look of all figures: one hue per study, drawings placed as vector graphics, density landscapes, rain
clouds, matrices.
"""

import os, shutil, subprocess, sys, tempfile
import matplotlib as mpl, matplotlib.font_manager, matplotlib.pyplot as plt, matplotlib.transforms, numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
RESULTS = os.path.join(ROOT, 'results')
SUMMARY = os.path.join(RESULTS, 'summary')
OUT = os.environ.get('FIGURE_FOLDER') or os.path.join(ROOT, 'article', 'figures')
ART = os.path.join(HERE, 'art')
sys.path.insert(0, CODE)
from collect import SETS, NAME as WORD

MM = 1 / 25.4
INK, SOFT, HAIR, PALE = '#1b1f24', '#5d646d', '#d7dade', '#f5f3ef'
# also distinct for colour-blind readers
HUE = {
    'wound': '#E89A3C',
    'cardiac': '#B9204B',
    'tcell': '#7742B7',
    'endoderm': '#7E8D0E',
    'blood': '#2A80D2',
    'vaccine': '#22B2A0',
    'nose': '#3D9A50',
    'trial': '#D2509B',
    'nerve': '#8C5A34',
}
RAMP = {
    'wound': ['#FBE6B8', '#F5B95C', '#DE7C22', '#8A3A14', '#4A1B0C'],
    'cardiac': ['#FBD3DC', '#F08BA6', '#CF3565', '#8A1240', '#45081F'],
    'tcell': ['#E6DBFA', '#BDA0EC', '#8659CC', '#532C98', '#28124F'],
    'endoderm': ['#EFF3BE', '#C9D85A', '#8CA61C', '#55690D', '#2A3505'],
    'blood': ['#D3E8FA', '#8CC2EE', '#3F88D0', '#17529B', '#0A2A58'],
    'vaccine': ['#D0F2E9', '#7DD6C0', '#1FA58E', '#0B6B5D', '#05372F'],
    'nose': ['#DDF2DE', '#9BD3A2', '#3D9A50', '#1C5E2E', '#0B2F16'],
    'trial': ['#FADCEC', '#EFA3CB', '#D2509B', '#8A2A62', '#451031'],
    'nerve': ['#F4E5D7', '#DBB48F', '#A8703F', '#6B421F', '#35200D'],
}
# error of the flow lower / higher
LOWER, HIGHER = '#1F7A8C', '#D1495B'
BALANCE = LinearSegmentedColormap.from_list(
    'balance', ['#0B4F5E', '#1F7A8C', '#7FB9C3', '#F6F2EA', '#EFA39B', '#D1495B', '#7D1F35']
)
upper = lambda s: s[0].upper() + s[1:]
# current gene symbols where a study uses an older one
SYMBOL = {
    'T': 'TBXT',
    'WARS': 'WARS1',
    'HIST1H1C': 'H1-2',
    'HIST1H1D': 'H1-3',
    'HIST1H1E': 'H1-4',
    'HIST1H1B': 'H1-5',
    'HIST1H4C': 'H4C3',
}
symbol = lambda g: SYMBOL.get(str(g), str(g))
ramp = lambda d: LinearSegmentedColormap.from_list(d, RAMP[d])
# a colour mixed with white
light = lambda c, a: tuple(1 - (1 - np.array(to_rgb(c))) * a)
dark = lambda c, a: tuple(np.array(to_rgb(c)) * a)


def on(c):
    """Colour of the text on a field of colour c: white on dark fields, else dark (by the brightness that the eye
    sees).
    """
    v = np.array(to_rgb(c))
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    return 'white' if v < 0.24 else INK


def shades(d, n, lo=0.12, hi=0.92):
    return [ramp(d)(v) for v in np.linspace(lo, hi, n)]


# Arial; copies in the folder `fonts` are used before the installed ones
FONTS = os.path.join(ROOT, '.work', 'fonts')
if os.path.isdir(FONTS):
    manager = mpl.font_manager.fontManager
    manager.ttflist = [f for f in manager.ttflist if f.name != 'Arial']
    [manager.addfont(os.path.join(FONTS, f)) for f in sorted(os.listdir(FONTS)) if f.endswith('.ttf')]
mpl.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial'],
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.titleweight': 'bold',
        'axes.labelsize': 8,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'axes.edgecolor': INK,
        'axes.linewidth': 0.55,
        'xtick.major.width': 0.55,
        'ytick.major.width': 0.55,
        'xtick.major.size': 2.2,
        'ytick.major.size': 2.2,
        'xtick.major.pad': 2,
        'ytick.major.pad': 2,
        'axes.labelpad': 2.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 600,
        'lines.solid_capstyle': 'round',
        'axes.titlelocation': 'left',
        'axes.titlepad': 4,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial',
        'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold',
    }
)


class Sheet:
    """A figure measured in millimetres from the top left corner; drawings are added as vector graphics when it is
    saved.
    """

    def __init__(self, w, h):
        self.w, self.h, self.fig, self.art = w, h, plt.figure(figsize=(w * MM, h * MM)), []

    def ax(self, x, y, w, h, off=False, lim=None, **k):
        a = self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **k)
        if off:
            a.axis('off')
        if lim:
            a.set_xlim(lim[0], lim[1])
            a.set_ylim(lim[2], lim[3])
        return a

    def layer(self, z=-5):
        """A drawing area over the whole sheet, in millimetres, y downwards."""
        a = self.fig.add_axes([0, 0, 1, 1], zorder=z)
        a.set_xlim(0, self.w)
        a.set_ylim(self.h, 0)
        a.axis('off')
        return a

    def text(self, x, y, s, **k):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **{**dict(ha='left', va='baseline'), **k})

    def letter(self, x, y, s, title=None):
        self.text(x, y, s, fontsize=10, fontweight='bold')
        if title:
            self.text(x + 5, y, title, fontsize=9, fontweight='bold')

    def draw(self, name, x, y, w=None, h=None):
        self.art.append((name, x, y, w, h))

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        out = os.path.join(OUT, name)
        if not self.art:
            self.fig.savefig(out + '.pdf')
        else:
            with tempfile.TemporaryDirectory() as t:
                self.fig.savefig(os.path.join(t, 'base.pdf'), facecolor='none')
                put = ''
                for n, x, y, w, h in self.art:
                    size = ','.join(f'{k}={v}mm' for k, v in (('width', w), ('height', h)) if v)
                    put += f'\\put({x:.3f},{self.h - y:.3f}){{\\raisebox{{-\\height}}{{\\includegraphics[{size}]{{{os.path.join(ART, n)}.pdf}}}}}}\n'
                open(os.path.join(t, 'sheet.tex'), 'w').write(
                    f'\\documentclass{{article}}\\usepackage[paperwidth={self.w}mm,paperheight={self.h}mm,margin=0mm]{{geometry}}\\usepackage{{graphicx}}\\pagestyle{{empty}}\\parindent0pt\\topskip0pt\n'
                    f'\\begin{{document}}\\unitlength1mm\\vbox to 0pt{{\\hbox to 0pt{{\\begin{{picture}}(0,{self.h})\n\\put(0,0){{\\includegraphics[width={self.w}mm]{{base.pdf}}}}\n{put}\\end{{picture}}\\hss}}\\vss}}\\end{{document}}'
                )
                r = subprocess.run(
                    ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'sheet.tex'],
                    cwd=t,
                    capture_output=True,
                    text=True,
                )
                if r.returncode:
                    raise SystemExit(r.stdout[-1500:])
                shutil.copyfile(os.path.join(t, 'sheet.pdf'), out + '.pdf')
        subprocess.run(['pdftoppm', '-r', '200', '-png', '-singlefile', out + '.pdf', out], check=True)
        plt.close(self.fig)
        print(name, 'saved', os.path.getsize(out + '.pdf') // 1000, 'kB')


# ---------- marks
def density(x, y, box, n=90, blur=2.6, weights=None):
    """Smooth map of cell density on a grid, largest value 1."""
    h, xe, ye = np.histogram2d(x, y, bins=n, range=[box[:2], box[2:]], weights=weights)
    h = gaussian_filter(h, blur, mode='constant')
    return (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, h.T / max(h.max(), 1e-12)


def hills(
    ax,
    x,
    y,
    box,
    colors,
    blur=2.6,
    n=90,
    levels=(0.06, 0.18, 0.34, 0.52, 0.72, 0.9),
    line=None,
    alpha=1,
    z=2,
    lw=0.35,
    rim=None,
):
    """Filled density levels like a relief map."""
    a, b, h = density(x, y, box, n, blur)
    cm = LinearSegmentedColormap.from_list('h', colors)
    c = [cm(v) for v in np.linspace(0, 1, len(levels))]
    ax.contourf(a, b, h, levels=[*levels, 1.01], colors=c, alpha=alpha, zorder=z, antialiased=True)
    if line:
        ax.contour(a, b, h, levels=levels, colors=[line], linewidths=lw, zorder=z + 0.1)
    if rim:
        ax.contour(a, b, h, levels=levels[:1], colors=[rim], linewidths=0.8, zorder=z + 0.2)


def outline(ax, x, y, box, color=INK, blur=2.6, n=90, levels=(0.12, 0.5), lw=0.8, z=6, ls='solid'):
    a, b, h = density(x, y, box, n, blur)
    ax.contour(a, b, h, levels=levels, colors=[color], linewidths=lw, zorder=z, linestyles=ls)


def frame(xy, pad=0.08, q=0.4):
    """Limits that hold nearly all points."""
    lo, hi = np.percentile(xy, [q, 100 - q], axis=0)
    d = (hi - lo) * pad
    return lo[0] - d[0], hi[0] + d[0], lo[1] - d[1], hi[1] + d[1]


def times(ax, ticks, axis='x'):
    """Logarithmic axis for error ratios with plain numbers."""
    a = getattr(ax, axis + 'axis')
    getattr(ax, f'set_{axis}scale')('log', base=2)
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def arrow(ax, a, b, c=INK, rad=0, lw=1, z=6, ms=6, style='-|>', **k):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle=style,
            mutation_scale=ms,
            lw=lw,
            color=c,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
            **k,
        )
    )


def card(ax, x, y, w, h, fc='white', ec='none', r=1.6, lw=0.6, z=0, **k):
    ax.add_patch(
        FancyBboxPatch(
            (x + r, y + r),
            w - 2 * r,
            h - 2 * r,
            boxstyle=f'round,pad={r},rounding_size={r}',
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=z,
            **k,
        )
    )


def swarm(v, width, size):
    """Sideways positions of dots so that they do not overlap (greedy)."""
    v = np.asarray(v, float)
    pos = np.zeros(len(v))
    done = []
    for i in np.argsort(v):
        for s in sorted(
            np.arange(0, width + size / 4, size / 4).tolist()
            + (-np.arange(size / 4, width + size / 4, size / 4)).tolist(),
            key=abs,
        ):
            if all((v[i] - v[j]) ** 2 + (s - pos[j]) ** 2 >= size**2 for j in done if abs(v[i] - v[j]) < size):
                pos[i] = s
                break
        done.append(i)
    return pos
