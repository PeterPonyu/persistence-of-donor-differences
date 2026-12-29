"""Task lists of published.py, one JSON per line:  python published_lists.py calibration|main TOOL"""
import json, sys
from lists import folds, DAYS
SETS = ['wound', 'cardiac', 'blood', 'tcell', 'endoderm', 'vaccine', 'nose', 'trial', 'nerve']
SCNODE = [(None, None, [50, 50]), ([50, 50], [50, 50], [50, 50]), ([50, 50], [50], [50, 50]), ([50, 50], [50], [50]), (None, [50, 50], [50, 50]), (None, [50], [50, 50]), ([50, 50], None, [50, 50])]      # encoder, decoder, drift: every setting of the authors
TRY = dict(scnode=[dict(encoder=e, decoder=d, layers=l, steps=s) for e, d, l in SCNODE for s in (1000, 3000)], mioflow=[dict(epochs=n) for n in (100, 200, 1000)], prescient=[dict(own_axes=True), dict(own_axes=False)])
CHOSEN = dict(scnode=dict(encoder=[50, 50], decoder=[50], layers=[50], steps=1000), prescient=dict(own_axes=False), mioflow=dict(epochs=1000))    # smallest summed energy distance on the wound fibroblasts (published_choice.py)
if __name__ == '__main__':
    kind, tool = sys.argv[1:]
    for f in folds(SETS if kind == 'main' else ('wound',), ('time',) if tool == 'moscot' else ('time', 'donor')):
        if kind == 'main': print(json.dumps(dict(tool=tool, **f, **({'setting': CHOSEN[tool]} if CHOSEN.get(tool) else {}))))
        elif f['name'] == 'fibroblasts':
            for s in TRY[tool]: print(json.dumps(dict(tool=tool, **f, setting=s, seeds=[0], tag='published-calibration')))
