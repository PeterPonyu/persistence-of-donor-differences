"""Stored results as the figures need them."""

import os
import numpy as np
from style import RESULTS
from collect import POPS as ORDER

NAMES = {
    'myeloid': 'Myeloid cells',
    'lymphoid': 'Lymphoid cells',
    'naive': 'Naive T cells',
    'memory': 'Memory T cells',
    'all cells': 'All cells',
}
_kept = {}


def atlas(dataset, name):
    """Shown cells of one population, with their place on the map."""
    k = f'{dataset}_{name}'.replace(' ', '-')
    if k not in _kept:
        _kept[k] = {}
        for end in ('.npz', '_map.npz'):
            p = os.path.join(RESULTS, 'atlas', k + end)
            if os.path.exists(p):
                f = np.load(p)
                _kept[k].update({v: f[v] for v in f.files})
    return _kept[k]


def populations(dataset):
    return [n for n in ORDER[dataset] if 'xy' in atlas(dataset, n)]
