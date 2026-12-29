"""Fix the predictor that the persistence of donor differences names as the better one, for every step of the prospective data sets, before any network is trained (Part 3 of the protocol).

python expected.py nose trial nerve      reads the results of describe.py and writes one file per data set in results/expected; it stops if results of networks for the data set, or its file, exist already"""
import datetime, glob, hashlib, json, os, sys
import core
from collect import described

def fix(dataset):
    done = glob.glob(os.path.join(core.RESULTS, 'main', f'{dataset}_*.json')); assert not done, f'{len(done)} results of networks exist already'
    where = os.path.join(core.RESULTS, 'expected', dataset + '.json'); assert not os.path.exists(where), 'fixed already'; steps = []
    for d, c in core.POPULATIONS:
        if d != dataset: continue
        q = described(d, c); assert q is not None, (d, c)
        for k in q['persistence']:
            even = k['before'] / (2 * k['after']); steps.append(dict(dataset=d, population=c, source=k['a'], target=k['b'], donors=k['donors'], persistence=k['persistence'], even=even, better='own cells' if k['persistence'] > even else 'other donors'))
    text = json.dumps(steps, indent=1); os.makedirs(os.path.dirname(where), exist_ok=True)
    json.dump(dict(written=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), sha256=hashlib.sha256(text.encode()).hexdigest(), steps=steps), open(where, 'w'), indent=1)
    for x in steps: print('%-6s %-16s %3d to %3d  donors %3d  persistence %5.2f  break-even %4.2f  -> %s' % (x['dataset'], x['population'], x['source'], x['target'], x['donors'], x['persistence'], x['even'], x['better']))


if __name__ == '__main__':
    for name in sys.argv[1:]: fix(name)
