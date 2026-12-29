"""Which donors are shown as examples in Figures 3 and 8: always the typical one, that is, the donor whose value is the median.

python examples.py        prints one line per result file: name of the file and the donors to cut out with extract.py"""
import os, sys
import collect

TIME = [('cardiac', 'all cells', 7), ('tcell', 'naive', 40), ('nose', 'ciliated cells', 7)]                                                                   # Figure 8: hidden time
DONOR = [('cardiac', 'all cells', 11), ('tcell', 'naive', 40), ('nose', 'ciliated cells', 7)]                                                                 # Figure 3: next sample of a new donor


def typical(t, task, d, name, day, ref):
    """Donor with the median error ratio to `ref`, and the result file it is in."""
    g = t[(t.dataset == d) & (t.population == name) & (t.task == task) & (t.target == day)]
    if not len(g): return None
    e = g.pivot_table(index='donor', columns='method', values='energy').dropna(subset=['flow ot', ref]); v = (e['flow ot'] / e[ref]).sort_values()
    who = v.index[len(v) // 2]; return who, f"{d}_{name.replace(' ', '-')}_{task}_{g[g.donor == who].held.iloc[0]}"


def needed(t):
    out = {}
    for task, ref, what in (('time', 'average shift', TIME), ('donor', 'other donors', DONOR)):
        for q in what:
            r = typical(t, task, *q, ref)
            if r: out.setdefault(r[1], set()).add(r[0])
    return out


if __name__ == '__main__':
    for stem, who in sorted(needed(collect.records('main')).items()): print(stem, ','.join(sorted(who)), 'here' if os.path.exists(os.path.join(collect.core.RESULTS, 'examples', stem + '.npz')) else 'missing')
