"""Figure 3: predicting the next sample of a donor that was hidden during training."""

from panels import *
import examples

t = collect.everything()
S = Sheet(170, 183.6)
L = S.layer()
W, X0 = 20.85, 15.2
ROW = ['average shift', 'flow ot', 'most similar donor', 'other donors', 'mixture']
BEFORE = {('cardiac', 11): 7, ('tcell', 40): 16, ('nose', 7): 5}

# ---------- a: the donor with the median error ratio in three studies
S.letter(0, 3.2, 'a', 'Examples')
at = lambda k: X0 + (W + 0.8) * k + (4 if k > 1 else 0) + W / 2
heads(
    S,
    9.4,
    [(at(k), n, INK) for k, n in enumerate(('Own cells now', 'Hidden'))]
    + [(at(k + 2), CALL[m], dark(TILE[m], 0.8)) for k, m in enumerate(ROW)],
)
for k, (d, name, day) in enumerate(examples.DONOR):
    r = examples.typical(t, 'donor', d, name, day, 'other donors')
    p = r and os.path.join(RESULTS, 'examples', r[1] + '.npz')
    if not p or not os.path.exists(p):
        continue
    e = (
        t[(t.dataset == d) & (t.population == name) & (t.task == 'donor') & (t.target == day) & (t.donor == r[0])]
        .groupby('method')
        .energy.mean()
    )
    strip(S, L, 10.4 + 20.2 * k, d, np.load(p), r[0], e, (BEFORE[d, day], day), day, ROW, W)

# ---------- b, c: all donors, all predictors
y = 75.4
S.letter(0, y, 'b', 'Donors')
rain(
    S,
    L,
    0,
    y + 6.8,
    75,
    10,
    t,
    'donor',
    'flow ot',
    'other donors',
    span=(0.045, 5.6),
    ticks=(0.1, 0.3, 1, 3),
    words=('flow better', 'others better'),
)
S.letter(77.5, y, 'c', 'Predictors')
end = matrix(
    S,
    L,
    77.5,
    y + 1,
    92.5,
    4.45,
    t,
    'donor',
    'other donors',
    [
        (
            "From the donor's own cells",
            [
                'no change',
                'average shift',
                'paired shift',
                'linear map',
                'flow ot',
                'flow population',
                'scnode',
                'mioflow',
                'prescient',
            ],
        ),
        ('From other donors', ['most similar donor', 'five similar donors', 'other donors']),
        ('From both', ['mixture', 'mixture with flow ot']),
    ],
)
key(S, L, 122, end + 1.6, 30, ring=80, beside=True)
S.save('figure3')
