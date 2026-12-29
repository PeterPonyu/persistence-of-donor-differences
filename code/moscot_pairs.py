"""Interpolated cells of moscot between two samples (run with moscot's own environment):  python moscot_pairs.py cells.npz out.npz [ITERATIONS]
cells.npz holds a0, b0, a1, b1, ... : the cells of the earlier and of the later sample of every donor.  Default settings of moscot's TemporalProblem."""
import sys, warnings; warnings.filterwarnings('ignore')
import jax, numpy as np, pandas as pd, anndata as ad
from moscot.problems.time import TemporalProblem

more = dict(max_iterations=int(sys.argv[3])) if len(sys.argv) > 3 else {}
f = np.load(sys.argv[1]); n = len(f.files) // 2; out = {}
for k in range(n):
    a, b = f[f'a{k}'], f[f'b{k}']; x = ad.AnnData(np.zeros((len(a) + len(b), 1), np.float32), obs=pd.DataFrame({'time': np.repeat([0.0, 1.0], [len(a), len(b)])}, index=[str(i) for i in range(len(a) + len(b))])); x.obsm['X_pca'] = np.concatenate([a, b])
    x.obs['time'] = x.obs['time'].astype('category')
    for way, settings in enumerate((more, dict(max_iterations=50000), dict(max_iterations=50000))):              # the others only where the coupling before gives no usable probabilities; the last one with double precision
        jax.config.update('jax_enable_x64', way == 2); p = TemporalProblem(x).prepare(time_key='time', joint_attr='X_pca').solve(**settings)
        try: out[f'c{k}'] = np.asarray(p._interpolate_gex_with_ot(number_cells=2 * len(a), source_data=a, target_data=b, source=0.0, target=1.0, interpolation_parameter=0.5, seed=0)); break
        except ValueError: continue
    jax.config.update('jax_enable_x64', False); out[f'way{k}'] = way
    out[f'ok{k}'] = p.solutions[0.0, 1.0].converged
np.savez(sys.argv[2], **out)
