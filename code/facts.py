"""Numbers of donors, samples and cells of every data set, from the tables of cells; written to results/summary/facts.json."""
import glob, json, os
import pandas as pd
import core
from collect import SETS

WHO = {'wound': 'volunteers', 'cardiac': 'cell lines', 'tcell': 'people', 'endoderm': 'cell lines', 'blood': 'volunteers', 'vaccine': 'volunteers', 'nose': 'volunteers', 'trial': 'volunteers', 'nerve': 'cell lines'}
SAME = {'trial': 'nose'}                                                   # blood and nose of the same volunteers: they count once
out, people = {}, {}
for d in SETS:
    t = [pd.read_csv(f).assign(population=os.path.basename(f).split('__')[1]) for f in sorted(glob.glob(os.path.join(core.WORK, f'{d}__*__cells.csv.gz')))]
    if not t: continue
    t = pd.concat(t); people.setdefault(SAME.get(d, d), set()).update(t.donor)
    out[d] = dict(donors=int(t.donor.nunique()), samples=int(t.groupby(['population', 'donor', 'day']).ngroups), cells=len(t), populations=int(t.population.nunique()), times=[str(v) for v in sorted(t.day.unique())], who=WHO[d])
out['all'] = {k: sum(r[k] for r in out.values()) for k in ('samples', 'cells', 'populations')} | dict(donors=sum(map(len, people.values())), studies=len(people))
os.makedirs(core.SUMMARY, exist_ok=True); json.dump(out, open(os.path.join(core.SUMMARY, 'facts.json'), 'w'), indent=1); print(json.dumps(out['all']))
