"""Figure 2: the cells of all data sets over time, and genes that change."""

from cells import *
from panels import icon

# the population of a card, and its genes
LEAD = {
    'wound': 'fibroblasts',
    'cardiac': 'all cells',
    'tcell': 'naive',
    'endoderm': 'all cells',
    'blood': 'monocytes',
    'vaccine': 'monocytes',
    'nose': 'ciliated cells',
    'trial': 'monocytes',
    'nerve': 'all cells',
}
SHOWN = {
    'wound': ['MT2A', 'IL6', 'MMP1', 'ACTA2', 'POSTN'],
    'cardiac': ['POU5F1', 'MIXL1', 'MESP1', 'TNNT2', 'MYH6'],
    'tcell': ['IL7R', 'IL2RA', 'MYC', 'MKI67', 'GZMB'],
    'endoderm': ['POU5F1', 'NANOG', 'MIXL1', 'EOMES', 'SOX17'],
    'blood': ['ISG15', 'IFI44L', 'WARS', 'GBP1', 'CXCL10'],
    'vaccine': ['ISG15', 'IFI44L', 'WARS', 'GBP1', 'CXCL10'],
    'nose': ['ISG15', 'IFIT1', 'MX1', 'CXCL10', 'FOXJ1'],
    'trial': ['ISG15', 'IFI44L', 'WARS', 'GBP1', 'CXCL10'],
    'nerve': ['MKI67', 'SOX2', 'DCX', 'STMN2', 'TH'],
}
W, H, GAP = 55.4, 55.8, 1.9
S = Sheet(170, 3 * H + 2 * GAP + 0.4)
L = S.layer()
for k, d in enumerate(SETS):
    x, y = (k % 3) * (W + GAP), 0.2 + (k // 3) * (H + GAP)
    card(L, x, y, W, H, fc=light(HUE[d], 0.06), z=0)
    S.text(x + 1.8, y + 5.1, 'abcdefghi'[k], fontsize=10, fontweight='bold')
    icon(S, d, x + 8.4, y + 3.9, 0.62)
    name = S.text(x + 12, y + 4.9, WORD[d], fontsize=8, fontweight='bold', color=dark(HUE[d], 0.72))
    if LEAD[d] != 'all cells':
        end = name.get_window_extent(S.fig.canvas.get_renderer()).x1 / S.fig.dpi / MM
        S.text(end + 1.2, y + 4.9, LEAD[d].replace('naive', 'naive cells'), fontsize=8)
    f = atlas(d, LEAD[d])
    if 'xy' not in f:
        continue
    landscape(S.ax(x + 1.2, y + 7.2, W - 2.4, 29.6, off=True), d, LEAD[d], True)
    genes(S.ax(x + 12.6, y + 39.4, W - 14, 12.6), d, LEAD[d], SHOWN[d], 12.6 / 5)
    S.text(x + 12, y + 55, {'tcell': 'Hour', 'vaccine': 'Visit'}.get(d, 'Day'), fontsize=8, ha='right')
S.save('figure2')
