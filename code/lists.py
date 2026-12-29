"""Write the task lists of the study, one line per task: name and command.  python lists.py main > main.tsv ; for chosen data sets  python lists.py main:tcell:vaccine
The environment variable RUN replaces "python" at the start of the commands (for example by the start script of a queue)."""
import json, os, random, sys

RUN = os.environ.get('RUN', 'python')

DAYS = {'wound': 4, 'cardiac': 7, 'blood': 7, 'vaccine': 5, 'endoderm': 4, 'tcell': 4, 'trial': 6, 'nose': 7, 'nerve': 3}
DONORS = {'wound': ['PWH26', 'PWH27', 'PWH28'],
          'cardiac': ['NA18489', 'NA18499', 'NA18505', 'NA18508', 'NA18511', 'NA18517', 'NA18520', 'NA18855', 'NA18858', 'NA18870', 'NA18907', 'NA18912',
                      'NA19093', 'NA19108', 'NA19127', 'NA19159', 'NA19190', 'NA19193', 'NA19209'],
          'blood': ['P2047', 'P2049', 'P2051', 'P2052', 'P2053', 'P2055'],
          'vaccine': ['M01', 'M02', 'M03', 'M04', 'M05', 'M06', 'P02', 'P08', 'P12', 'P16', 'P20', 'P22'],
          'trial': [f'V{k:02d}' for k in range(1, 17)], 'nose': [f'V{k:02d}' for k in range(1, 17)]}
CELLS = {'wound': ['fibroblasts', 'keratinocytes', 'myeloid', 'lymphoid'], 'cardiac': ['all cells'], 'blood': ['monocytes', 'T cells', 'NK cells', 'B cells'],
         'vaccine': ['monocytes', 'T cells', 'NK cells', 'B cells'], 'endoderm': ['all cells'], 'tcell': ['naive', 'memory'],
         'trial': ['monocytes', 'T cells', 'NK cells', 'B cells'], 'nose': ['ciliated cells', 'secretory cells', 'lymphocytes'], 'nerve': ['all cells']}
FIRST = ('wound', 'cardiac', 'blood')


POPULATION_STEPS = 5000                                                # chosen with population_length


def folds(sets=FIRST, tasks=('time', 'donor')):
    """Every hidden time, and every hidden donor or, in the data sets with many batches, every hidden group of donors (written by prepare.py)."""
    for d in sets:
        for c in CELLS[d]:
            if 'time' in tasks: yield from (dict(dataset=d, name=c, task='time', held=i) for i in range(1, DAYS[d] - 1))
            if 'donor' in tasks and d in DONORS: yield from (dict(dataset=d, name=c, task='donor', held=p) for p in DONORS[d])
            elif 'donor' in tasks: yield from (dict(dataset=d, name=c, task='donor', held=g, label=f'group{k + 1}') for k, g in enumerate(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', d + '__groups.json')))['folds']))


def line(job, program='run.py'):
    tag = '.'.join((k if k in ('n_pcs', 'width', 'steps', 'sigma', 'lr', 'n_train', 'subset') else '') + str(v).replace(' ', '') for k, v in job.items() if not isinstance(v, (list, bool)))
    print(tag + "\t" + RUN + " " + program + " '" + json.dumps(job) + "'")


def calibration():
    base = [f for f in folds(('wound',)) if f['name'] == 'fibroblasts']
    for s in (dict(width=512, steps=10000), dict(width=512, steps=3000), dict(width=256, steps=10000), dict(width=256, steps=3000), dict(width=256, steps=1000),
              dict(width=64, steps=3000), dict(width=256, steps=3000, sigma=0.1), dict(width=256, steps=3000, lr=0.0003)):
        for f in base: line(dict(f, tag='calibration', **s))


def main(sets=FIRST):
    """The comparison of the paper."""
    for f in folds(sets): line(dict(f, tag='main', keep=True, check=4, extras=True))


def gaps(sets=FIRST):
    """Two or more neighbouring sampling times hidden at once."""
    for d in sets:
        for c in CELLS[d]:
            for g in range(2, DAYS[d] - 1):
                for i in range(1, DAYS[d] - g): line(dict(dataset=d, name=c, task='time', held=i, gap=g, tag='gap', kinds=['ot']))


def donors_and_cells(sets=('tcell',), donors=(2, 4, 8, 16, 32, 64, 0), cells=(25, 50, 100, 200, 400)):
    """Naive T cells: number of training donors against number of cells per training sample."""
    for f in folds(sets, ('donor',)):
        if f['name'] == 'naive':
            for n in donors:
                for c in cells: line(dict(f, n_cells=c, tag='size', kinds=['ot'], seeds=[0], extras=True, **(dict(n_train=n) if n else {})))


def settings(sets=FIRST):
    """Main flow against the simple predictors under other settings, one changed at a time, in every cell population."""
    small = dict(tag='settings', kinds=['ot'], seeds=[0]); uneven = [d for d in sets if d not in ('endoderm', 'vaccine')]      # in these two, the order of the times is also their distance
    for s, some in ((dict(n_pcs=10), sets), (dict(n_pcs=50), sets), (dict(clock_kind='days'), uneven)):
        for f in folds(some): line(dict(f, **s, **small))
    for f in folds(uneven, tasks=('time',)): line(dict(f, clock_kind='log', **small))
    for s in (dict(width=64), dict(width=512), dict(steps=3000), dict(sigma=0.1), dict(lr=0.0003)):
        for f in folds(sets): line(dict(f, **s, **small))


def without():
    """Blood again without the two volunteers whose strong response falls on another day than in the others."""
    for f in folds(('blood',)):
        if f['held'] not in ('P2053', 'P2055'): line(dict(f, tag='without', kinds=['ot'], seeds=[0], leave_out=['P2053', 'P2055']))


def curve():
    """Number of training donors, cardiac data."""
    for r in range(3):
        for n in (1, 2, 4, 8, 12):
            for f in folds(('cardiac',), ('donor',)): line(dict(f, n_train=n, subset=r, tag='curve', kinds=['ot'], seeds=[0], extras=True))


def paired():
    """The paired-cells predictor for new donors with other numbers of similar cells."""
    for f in folds(tasks=('donor',)): line(dict(dataset=f['dataset'], name=f['name'], held=f['held']), 'paired.py')


def population_length():
    """Training length of the second kind of network: wound fibroblasts, and the reproduction of training donors in two heart-cell folds."""
    for n in (1000, 2000, 5000):
        for f in folds(('wound', 'cardiac')):
            if f['name'] == 'fibroblasts' or (f['name'] == 'all cells' and f['held'] in ('NA18499', 3)): line(dict(f, tag='population-length', kinds=['population'], seeds=[0], steps=n, check=4))


def population(sets=FIRST, steps=POPULATION_STEPS):
    """The second kind of network, trained on whole populations without pairs of cells, on all hidden times and donors."""
    for f in folds(sets): line(dict(f, tag='population', kinds=['population'], seeds=[0], steps=steps, check=4))


def describe():
    for d in CELLS:
        for c in CELLS[d]: print(f"{d}.{c}".replace(' ', '') + "\t" + RUN + " describe.py '" + json.dumps([d, c]) + "'")


def atlas(sets=FIRST):
    for d in sets:
        for c in CELLS[d]: print(f"atlas.{d}.{c}".replace(' ', '') + "\t" + RUN + " atlas.py '" + json.dumps([d, c]) + "'")


def lasting(sets=FIRST):
    """Genes that keep donors apart from one sample to the next."""
    for d in sets:
        for c in CELLS[d]: print(f"lasting.{d}.{c}".replace(' ', '') + "\t" + RUN + " lasting.py '" + json.dumps([d, c]) + "'")


def changes(sets=FIRST):
    """Changes of the average expression of all genes, observed and predicted, from the stored cells of the main runs."""
    for d in sets:
        for c in CELLS[d]: print(f"changes.{d}.{c}".replace(' ', '') + "\t" + RUN + " changes.py '" + json.dumps([d, c]) + "'")


def control(sets=FIRST):
    """New donors once more without the genes that differ between people for good."""
    for f in folds(sets, ('donor',)): line(dict(f, tag='control', kinds=['ot'], seeds=[0], extras=True, drop=['sex', 'HLA', 'receptor']))


def batches(sets=('cardiac', 'tcell', 'endoderm', 'vaccine', 'nerve')):
    """Donors of the same batch, for the studies with known batches."""
    for d in sets:
        for c in CELLS[d]: print(f"batches.{d}.{c}".replace(' ', '') + "\t" + RUN + " batches.py '" + json.dumps([d, c]) + "'")


def across(dataset, n=10):
    """Groups of donors that are hidden together, with the donors of one lab batch spread over different groups."""
    b = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', dataset + '__groups.json')))['batch']; r = random.Random(5)
    rows = [sorted(d for d in b if b[d] == v) for v in sorted(set(b.values()))]; r.shuffle(rows)
    for x in rows: r.shuffle(x)
    all_ = [d for x in rows for d in x]; return [sorted(all_[k::n]) for k in range(n)]


def within(sets=('tcell', 'endoderm', 'nerve')):
    """New donors once more, with donors of their own lab batch among the training donors; one flow is told the batch."""
    for d in sets:
        for c in CELLS[d]:
            for k, g in enumerate(across(d)): line(dict(dataset=d, name=c, task='donor', held=g, label=f'group{k + 1}', tag='within', kinds=['ot', 'ot+donor', 'ot+batch'], extras=True, mates=True))


def simulation():
    for task in ('donor', 'time'):
        for knob in (0, .25, .5, .75, 1):
            for seed in range(4): line(dict(task=task, knob=knob, seed=seed), 'simulate.py')


if __name__ == '__main__':
    if 'RUN' in os.environ: print('#cores=1\n#perhost=' + (sys.argv[2] if len(sys.argv) > 2 else '16') + '\n#minutes=5')
    name, *sets = sys.argv[1].split(':')                               # for example  main:vaccine:tcell
    globals()[name](*([tuple(sets)] if sets else []))
