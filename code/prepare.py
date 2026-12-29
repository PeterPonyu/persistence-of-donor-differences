"""Read the public count matrices and keep the cells used in the study:  python prepare.py wound cardiac tcell endoderm blood vaccine

For every data set the output is one compact file per cell population with the
counts (cells x genes) and a table that gives the donor, the sampling day, the
published cell-state label and the total count of every cell.  Next step: store.py.
A sample is one donor on one day.  At most CAP cells per sample are kept.
"""
import gzip, io, json, os, sys, zipfile
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, 'work')
DATA = os.environ.get('DATA', os.path.join(ROOT, 'data'))                    # one folder per data set with the published files
WOUND, CARDIAC, BLOOD = (os.path.join(DATA, g) for g in ('GSE241132', 'GSE175634', 'GSE171964'))
TCELL, ENDODERM, VACCINE = (os.path.join(DATA, g) for g in ('tcell_activation_soskic2022', 'ipsc_endoderm_cuomo2020', 'vaccine_blood_eryilmaz2026'))
CAP, MIN_CELLS, SEED = 1000, 50, 20261224


def choose(table, cap=CAP):
    """Random subset of at most `cap` cells per population, donor and day; drops tiny samples."""
    rng = np.random.default_rng(SEED)
    keep = []
    for _, rows in table.groupby(['population', 'donor', 'day'], sort=True).indices.items():
        if len(rows) >= MIN_CELLS:
            keep.append(np.sort(rng.permutation(rows)[:cap]))
    return np.sort(np.concatenate(keep))


def save(dataset, counts, library, genes, table):
    """One compact file per population: counts, gaps between gene positions, and the table of cells.
    Genes never detected in the kept cells are dropped."""
    for name, rows in table.groupby('population', sort=True).indices.items():
        x = counts[rows].tocsr(); x.sort_indices(); x.eliminate_zeros()
        seen = np.flatnonzero(np.bincount(x.indices, minlength=x.shape[1])); x = x[:, seen].tocsr(); x.sort_indices()
        gap = np.diff(x.indices, prepend=0); first = x.indptr[:-1][np.diff(x.indptr) > 0]; gap[first] = x.indices[first]
        assert gap.min() >= 0 and gap.max() < 65536 and np.array_equal(x.data, np.rint(x.data)); kind = np.uint16 if x.data.max() < 65536 else np.uint32
        t = table.iloc[rows].reset_index(drop=True); t['counts_per_cell'] = np.asarray(library)[rows].astype(np.int64)
        out = os.path.join(WORK, f'{dataset}__{name}')
        np.savez_compressed(out + '__counts.npz', value=x.data.astype(kind), gap=gap.astype(np.uint16), start=x.indptr, genes=np.asarray(genes, dtype=str)[seen])
        t.to_csv(out + '__cells.csv.gz', index=False)
        size = t.groupby(['donor', 'day']).size()
        print(dataset, name, x.shape, 'nonzero %.1f M' % (x.nnz / 1e6), 'samples', len(size), 'cells per sample', size.min(), '-', size.max(), flush=True)


def wound():
    meta = pd.read_csv(os.path.join(WOUND, 'GSE241132_cell_metadata.txt.gz'), sep='\t')
    meta['day'] = meta['orig.ident'].str.extract(r'D(\d+)$').astype(int)
    lineage = {'Keratinocyte': 'keratinocytes', 'Fibroblast': 'fibroblasts',
               'Myeloid': 'myeloid', 'Lymphoid': 'lymphoid'}
    table = pd.DataFrame({'cell': meta.barcode, 'donor': meta.Patient, 'day': meta.day,
                          'population': meta.newMainCellTypes.map(lineage), 'state': meta.newCellTypes})
    table = table[table.population.notna()].reset_index(drop=True)
    table = table.iloc[choose(table)].reset_index(drop=True)
    blocks, order, libs, genes = [], [], [], None
    folder = os.path.join(WOUND, 'per_gsm')
    for name in sorted(f for f in os.listdir(folder) if f.endswith('.zip')):
        with zipfile.ZipFile(os.path.join(folder, name)) as z:
            files = [n for n in z.namelist() if '__MACOSX' not in n]
            read = lambda end: gzip.decompress(z.read(next(n for n in files if n.endswith(end))))
            label = name.split('_')[1][:-4]
            bc = [f'{label}_{b}' for b in read('barcodes.tsv.gz').decode().split()]
            ft = pd.read_csv(io.BytesIO(read('features.tsv.gz')), sep='\t', header=None)
            raw = read('matrix.mtx.gz')
        head = raw[:4096].split(b'\n'); k = next(i for i, l in enumerate(head) if not l.startswith(b'%'))
        n_genes, n_cells, _ = map(int, head[k].split())
        m = pd.read_csv(io.BytesIO(raw), sep=' ', skiprows=k + 1, header=None, dtype=np.int32).to_numpy()
        x = sp.csr_matrix((m[:, 2].astype(np.float32), (m[:, 1] - 1, m[:, 0] - 1)), shape=(n_cells, n_genes))
        if genes is None: genes = ft[1].to_numpy()
        assert np.array_equal(genes, ft[1].to_numpy())
        pos = pd.Series(np.arange(n_cells), index=bc)
        want = table.cell[table.cell.str.startswith(label + '_')]
        rows = pos.loc[want].to_numpy()
        blocks.append(x[rows]); order += list(want); libs.append(np.asarray(x[rows].sum(1)).ravel())
    counts = sp.vstack(blocks).tocsr(); libs = np.concatenate(libs)
    table = table.set_index('cell').loc[order].reset_index()
    save('wound', counts, libs, genes, table)


def stream(path, keep, n_genes, n_cells, genes_used=None):
    """Read a very large MatrixMarket file (genes x cells) in pieces; keep the wanted cells and genes."""
    genes_used = np.ones(n_genes, bool) if genes_used is None else genes_used
    where = np.full(n_cells + 1, -1, dtype=np.int64); where[np.asarray(keep) + 1] = np.arange(len(keep))
    parts, library = [], np.zeros(len(keep))
    with gzip.open(path, 'rb') as fh:
        line = fh.readline()
        while line.startswith(b'%'): line = fh.readline()
        shape = tuple(map(int, line.split()))
        assert shape[:2] == (n_genes, n_cells), shape; entries = 0
        for m in pd.read_csv(fh, sep=r' ', header=None, dtype=np.int32,
                             chunksize=20_000_000, engine='c'):
            m = m.to_numpy(); c, g = m[:, 1], m[:, 0]; entries += len(m)
            r = where[c]; ok = (r >= 0) & genes_used[g - 1]
            np.add.at(library, r[ok], m[ok, 2])
            parts.append(sp.coo_matrix((m[ok, 2].astype(np.float32), (r[ok].astype(np.int32), g[ok] - 1)),
                                       shape=(len(keep), n_genes)).tocsr())
            print('  read', sum(p.nnz for p in parts) // 10**6, 'M kept entries', flush=True)
    assert entries == shape[2], (entries, shape)                    # the whole file was read
    x = parts[0]
    for p in parts[1:]: x = x + p
    return x.tocsr(), library


def cardiac():
    meta = pd.read_csv(os.path.join(CARDIAC, 'GSE175634_cell_metadata.tsv.gz'), sep='\t', dtype={'individual': str})
    idx = pd.read_csv(os.path.join(CARDIAC, 'GSE175634_cell_indices.tsv.gz'), sep='\t')
    genes = pd.read_csv(os.path.join(CARDIAC, 'GSE175634_gene_indices_counts.tsv.gz'), sep='\t').gene_name.to_numpy()
    col = pd.Series(idx.iloc[:, 0].to_numpy() - 1, index=idx.iloc[:, 1].to_numpy())
    table = pd.DataFrame({'cell': meta.cell, 'donor': 'NA' + meta.individual.astype(str), 'population': 'all cells',
                          'day': meta.diffday.str[3:].astype(int), 'state': meta['type']})
    table = table.iloc[choose(table)].reset_index(drop=True)
    keep = col.loc[table.cell].to_numpy()
    counts, libs = stream(os.path.join(CARDIAC, 'GSE175634_cell_counts.mtx.gz'), keep, len(genes), len(idx))
    save('cardiac', counts, libs, genes, table)


def blood():
    meta = pd.read_csv(os.path.join(BLOOD, 'GSE171964_geo_pheno_v2.csv.gz'))
    bars = pd.read_csv(os.path.join(BLOOD, 'GSE171964_barcodes_v2.tsv.gz'), sep=r'\s+').iloc[:, 1].to_numpy()
    feats = pd.read_csv(os.path.join(BLOOD, 'GSE171964_feats_v2.tsv.gz'), sep=r'\s+').iloc[:, 1].astype(str).to_numpy()
    assert np.array_equal(meta.barcode.to_numpy(), bars)
    rna = np.array([not f.endswith('_ADT') for f in feats])          # leave out the antibody (protein) counts
    lineage = {'C3_CD14+ monocytes': 'monocytes', 'C4_CD16+ monocytes': 'monocytes',
               'C8_CD14+BDCA1+PD-L1+ cells': 'monocytes', 'C0_CD4 T': 'T cells', 'C6_CD8 T': 'T cells',
               'C10_Naive CD8 T': 'T cells', 'C12_Tregs': 'T cells', 'C1_NK': 'NK cells',
               'C5_B': 'B cells', 'C17_Naive B': 'B cells'}
    table = pd.DataFrame({'cell': np.arange(len(meta)), 'donor': 'P' + meta.pt_id.astype(str), 'day': meta.day,
                          'population': meta.clustnm.map(lineage), 'state': meta.clustnm.str.replace(r'^C\d+_', '', regex=True)})
    # day 1 was sampled in only three of the six volunteers and is not used
    table = table[table.population.notna() & (table.day != 1)].reset_index(drop=True)
    table = table.iloc[choose(table)].reset_index(drop=True)
    counts, libs = stream(os.path.join(BLOOD, 'GSE171964_countsmatrix_v2.mtx.gz'), table.cell.to_numpy(), len(feats), len(meta), rna)
    save('blood', counts, libs, feats, table)


def folds(dataset, batch, n=10):
    """Donors that were processed together are hidden together: whole batches are spread over n groups of similar size."""
    size, groups = batch.value_counts().sort_index().sort_values(ascending=False, kind='stable'), [[] for _ in range(n)]
    for b in size.index: min(groups, key=len).extend(sorted(batch.index[batch == b]))
    json.dump(dict(folds=[sorted(g) for g in groups], batch=batch.to_dict()), open(os.path.join(WORK, f'{dataset}__groups.json'), 'w'), indent=1); print(dataset, 'groups', [len(g) for g in groups], 'batches', len(size), flush=True)


def pack(stem, dataset, population, table, genes, step=15_000_000):
    """One compact file from the temporary files <stem>r, g and v: row of the cell, gene, count, in any order.  Same content as save()."""
    n, n_genes = len(table), len(genes); r, g, v = (np.memmap(stem + c, dtype=d, mode='r') for c, d in (('r', np.int32), ('g', np.uint16), ('v', np.uint32))); parts = range(0, len(r), step)
    count = sum((np.bincount(r[a:a + step], minlength=n) for a in parts), np.zeros(n, np.int64)); start = np.concatenate([[0], np.cumsum(count)]); fill = start[:-1].copy(); library = np.zeros(n)
    G, V = np.empty(len(r), np.uint16), np.empty(len(r), np.uint32 if max(v[a:a + step].max() for a in parts) > 65535 else np.uint16)
    for a in parts:                                                                       # put the entries in the order of the cells
        rr, vv = np.array(r[a:a + step]), np.array(v[a:a + step]); library += np.bincount(rr, vv, n); o = np.argsort(rr, kind='stable'); s = rr[o]; begin = np.flatnonzero(np.diff(s, prepend=-1)); size = np.diff(np.append(begin, len(s)))
        at = fill[s] + np.arange(len(s)) - np.repeat(begin, size); G[at] = g[a:a + step][o]; V[at] = vv[o]; fill[s[begin]] += size
    for a in range(0, n, 5000):                                                           # and within a cell in the order of the genes
        e = slice(start[a], start[min(a + 5000, n)]); cell = np.repeat(np.arange(len(count[a:a + 5000])), count[a:a + 5000]); o = np.lexsort((G[e], cell)); G[e], V[e] = G[e][o], V[e][o]
    seen = np.flatnonzero(sum((np.bincount(G[a:a + step], minlength=n_genes) for a in parts), np.zeros(n_genes, np.int64))); new = np.zeros(n_genes, np.uint16); new[seen] = np.arange(len(seen))
    for a in parts: G[a:a + step] = new[G[a:a + step]]
    heads = start[:-1][count > 0]; keep = G[heads].copy()
    for a in reversed(parts): before = G[max(a - 1, 0):a + step - 1].copy(); G[max(a, 1):a + step] -= before[:len(G[max(a, 1):a + step])]      # gaps between gene positions
    G[heads] = keep; table = table.reset_index(drop=True); table['counts_per_cell'] = library.astype(np.int64); out = os.path.join(WORK, f'{dataset}__{population}'); np.savez_compressed(out + '__counts.npz', value=V, gap=G, start=start, genes=np.asarray(genes, dtype=str)[seen]); table.to_csv(out + '__cells.csv.gz', index=False)
    size = table.groupby(['donor', 'day']).size(); print(dataset, population, (n, len(seen)), 'nonzero %.1f M' % (len(G) / 1e6), 'samples', len(size), 'cells per sample', size.min(), '-', size.max(), flush=True)


def lean(path, dataset, table, n_genes, genes):
    """The same result as stream and save, for a file that is too large for the memory: the kept entries go to temporary files first.
    Works for genes x cells and for cells x genes, in any order of the entries."""
    import tempfile
    names = sorted(set(table.population)); rows = {p: np.flatnonzero((table.population == p).to_numpy()) for p in names}; first = table.cell.to_numpy(); n_all = first.max() + 1
    group, place = np.full(n_all, -1, np.int8), np.zeros(n_all, np.int32)
    for k, p in enumerate(names): group[first[rows[p]]] = k; place[first[rows[p]]] = np.arange(len(rows[p]))
    with tempfile.TemporaryDirectory(dir=WORK) as t, gzip.open(path, 'rb') as fh:
        out = [[open(os.path.join(t, f'{k}{c}'), 'wb') for c in 'rgv'] for k in range(len(names))]; line = fh.readline()
        while line.startswith(b'%'): line = fh.readline()
        shape = tuple(map(int, line.split())); cells_first = shape[0] != n_genes; assert shape[1 if cells_first else 0] == n_genes and shape[0 if cells_first else 1] >= n_all, shape; entries = 0
        for m in pd.read_csv(fh, sep=' ', header=None, dtype=np.int32, chunksize=20_000_000, engine='c'):
            m = m.to_numpy(); entries += len(m); c, g = (m[:, 0] - 1, m[:, 1] - 1) if cells_first else (m[:, 1] - 1, m[:, 0] - 1); known = c < n_all; k = np.where(known, group[np.minimum(c, n_all - 1)], -1)
            for q in range(len(names)):
                ok = (k == q) & (m[:, 2] > 0)
                for f, v in zip(out[q], (place[c[ok]], g[ok].astype(np.uint16), m[ok, 2].astype(np.uint32))): f.write(v.tobytes())
            print('  read', entries // 10**6, 'M entries', flush=True)
        assert entries == shape[2] and n_genes < 65536, (entries, shape); [f.close() for fs in out for f in fs]
        for q, p in enumerate(names): pack(os.path.join(t, str(q)), dataset, p, table.iloc[rows[p]], genes)


def tcell():
    """CD4 T cells: not activated (0), and 16, 40 and 120 hours after activation.  The published label of a cell is its phase of the cell cycle."""
    stem = os.path.join(TCELL, 'phase2_data_qced_cells_cellCycleScored'); meta = pd.read_csv(stem + '_cellMetadata.csv.gz', usecols=['Donor', 'Cell_state', 'Time_point', 'Cell_type', 'Phase', 'Cell_culture_batch'], low_memory=False); genes = pd.read_csv(stem + '_geneMetadata.csv.gz').iloc[:, 0].to_numpy(str)
    table = pd.DataFrame({'cell': np.arange(len(meta)), 'donor': meta.Donor.to_numpy(str), 'day': np.where(meta.Cell_state == 'uns', 0, meta.Time_point.map({'16h': 16, '40h': 40, '5d': 120})), 'population': meta.Cell_type.map({'CD4_Naive': 'naive', 'CD4_Memory': 'memory'}).to_numpy(),
                          'state': meta.Phase.to_numpy(str), 'batch': meta.Cell_culture_batch.to_numpy(str)})
    table = table.iloc[choose(table)].reset_index(drop=True); lean(stem + '.mtx.gz', 'tcell', table, len(genes), genes); folds('tcell', table.groupby('donor').batch.first())


def endoderm():
    """Stem-cell lines on days 0 to 3 on the way to endoderm; full-length reads, one table with a row per gene (estimated counts, rounded here)."""
    meta = pd.read_csv(os.path.join(ENDODERM, 'cell_metadata_cols.tsv'), sep='\t', index_col=0, low_memory=False)
    table = pd.DataFrame({'cell': meta.index.to_numpy(str), 'donor': meta.donor.to_numpy(str), 'day': meta.day.str[3:].astype(int).to_numpy(), 'population': 'all cells', 'state': [f'stage {int(min(v, .999) * 5) + 1}' for v in meta.pseudo], 'batch': meta.experiment.to_numpy(str)})
    size = table.groupby(['donor', 'batch', 'day']).size().unstack(fill_value=0); best = pd.DataFrame({'samples': (size >= MIN_CELLS).sum(axis=1), 'cells': size.sum(axis=1)}).reset_index()
    best = best.sort_values(['donor', 'samples', 'cells', 'batch'], ascending=[True, False, False, True]).drop_duplicates('donor').set_index('donor').batch       # one experiment per donor: the one with the most usable samples
    table = table[table.batch == table.donor.map(best)].reset_index(drop=True); table = table.iloc[choose(table)].reset_index(drop=True); genes = []
    import tempfile
    with tempfile.TemporaryDirectory(dir=WORK) as t, zipfile.ZipFile(os.path.join(ENDODERM, 'raw_counts.csv.zip')) as z, z.open('raw_counts.csv') as fh:
        names = [c.strip('"') for c in fh.readline().decode().rstrip().split(',')[1:]]; at = pd.Series(np.arange(len(names)), index=names).loc[table.cell].to_numpy(); out = [open(os.path.join(t, c), 'wb') for c in 'rgv']
        for line in fh:
            gene, values = line.split(b',', 1); v = np.fromstring(values, sep=','); assert len(v) == len(names); v = np.rint(v[at]); r = np.flatnonzero(v)
            for f, w in zip(out, (r.astype(np.int32), np.full(len(r), len(genes), np.uint16), v[r].astype(np.uint32))): f.write(w.tobytes())
            genes.append(gene.decode().strip('"').split('_', 1)[1])
        [f.close() for f in out]; assert len(genes) < 65536; pack(os.path.join(t, ''), 'endoderm', 'all cells', table, genes)
    folds('endoderm', table.groupby('donor').batch.first())


def vaccine():
    """Second study of blood after vaccination (AnnData file from CELLxGENE, raw counts in raw/X)."""
    import h5py
    f = h5py.File(os.path.join(VACCINE, 'd71de9ae-523a-452b-9578-d006da7fb487.h5ad'), 'r'); text = lambda v: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v])
    def column(name, part='obs'): g = f[part][name]; return text(g['categories'][:])[g['codes'][:]] if isinstance(g, h5py.Group) else text(g[:])
    lineage = {'Monocyte CD14': 'monocytes', 'Monocyte CD16': 'monocytes', 'T CD4 Naive': 'T cells', 'T CD4 Memory': 'T cells', 'T CD4 Treg': 'T cells', 'T CD8 Naive': 'T cells',
               'T CD8 Memory': 'T cells', 'NK': 'NK cells', 'B Naive': 'B cells', 'B Memory': 'B cells'}                       # the same cell types as in the first blood study
    visit = {'V1 - Baseline 1': 1, 'V2 - Vac1 D1': 2, 'V4 - Baseline 2': 3, 'V5 - Vac2 D1': 4, 'V6 - Vac2 D7': 5}        # before and a day after dose 1; before, a day after and a week after dose 2
    table = pd.DataFrame({'cell': np.arange(len(column('donor_id'))), 'donor': column('donor_id'), 'day': pd.Series(column('Visit')).map(visit), 'population': pd.Series(column('celltypes')).map(lineage), 'state': column('subsets')})
    table = table[table.population.notna() & table.day.notna() & ~table.donor.str.startswith('J')].reset_index(drop=True); table['day'] = table.day.astype(int)      # J: vaccine with a single dose
    table = table.iloc[choose(table)].reset_index(drop=True); x = f['raw/X']; start = x['indptr'][:]; n_genes = int(x.attrs['shape'][1]); blocks = []; want = table.cell.to_numpy()
    for a in range(0, len(start) - 1, 20000):
        rows = want[(want >= a) & (want < a + 20000)] - a; p = start[a:a + 20001]
        if len(rows): blocks.append(sp.csr_matrix((x['data'][p[0]:p[-1]].astype(np.float32), x['indices'][p[0]:p[-1]].astype(np.int32), p - p[0]), shape=(len(p) - 1, n_genes))[rows])
    counts = sp.vstack(blocks).tocsr(); save('vaccine', counts, np.asarray(counts.sum(1)).ravel(), column('index', 'raw/var'), table)


def columns(path, names):
    """Columns of the table of cells of an AnnData file."""
    import h5py
    f = h5py.File(path, 'r')['obs']; text = lambda v: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v]); return pd.DataFrame({n: text(f[n]['categories'][:])[f[n]['codes'][:]] if isinstance(f[n], h5py.Group) else text(f[n][:]) for n in names})


def by_gene(path, dataset, table, counts=False, block=400):
    """Files stored gene by gene (X, one column per gene): written at once in the form that store.py gives, without counts.
    The values are log-normalised, or, with counts=True, counts that are log-normalised here. Antibody rows (AB-...) are no genes and are left out.
    The values must be scaled to 10,000 per cell in the end; this is checked on every kept cell."""
    import h5py
    f = h5py.File(path, 'r'); x = f['X']; start = x['indptr'][:]; genes = np.array([g.decode() for g in (f['var']['name'] if 'name' in f['var'] else f['var']['_index'])[:]]); G = len(genes); out = {}; gene = ~np.char.startswith(genes.astype(str), 'AB-'); scale = None
    if counts:                                                         # total of the genes of every cell
        scale = np.zeros(int(x.attrs['shape'][0]))
        for a in range(0, G, block):
            b = min(a + block, G); cut = slice(int(start[a]), int(start[b])); scale += np.bincount(x['indices'][cut], x['data'][cut] * np.repeat(gene[a:b], np.diff(start[a:b + 1])), len(scale))
        scale = 1e4 / np.maximum(scale, 1e-9)
    for p, rows in table.groupby('population', sort=True).indices.items():
        t = table.iloc[rows].reset_index(drop=True); days = sorted(int(v) for v in set(t.day)); key = list(zip(t.donor.astype(str), np.searchsorted(days, t.day).tolist())); samples = sorted(set(key)); at = {k: i for i, k in enumerate(samples)}
        place = np.full(int(x.attrs['shape'][0]), -1, np.int32); place[t.cell.to_numpy()] = np.arange(len(t)); base = os.path.join(WORK, f'{dataset}__{p}')
        out[p] = dict(t=t, place=place, sample=np.array([at[k] for k in key]), samples=samples, total=np.zeros(len(t)), one=np.zeros((len(samples), G)), two=np.zeros((len(samples), G)), size=np.zeros(G, np.int64), base=base, data=open(base + '.d', 'wb'), index=open(base + '.i', 'wb'))
    for a in range(0, G, block):
        cut = slice(int(start[a]), int(start[min(a + block, G)])); v, c = x['data'][cut], x['indices'][cut]; g = np.repeat(np.arange(a, min(a + block, G)), np.diff(start[a:a + block + 1])[:min(block, G - a)]); ok = gene[g]; v, c, g = v[ok], c[ok], g[ok]
        if counts: v = np.log1p(v * scale[c])
        for o in out.values():
            r = o['place'][c]; ok = (r >= 0) & (v > 0); r, y, h = r[ok], v[ok].astype(np.float32), g[ok]; u = np.expm1(y.astype(np.float64)); o['total'] += np.bincount(r, u, len(o['t'])); o['size'] += np.bincount(h, minlength=G); o['data'].write(y.tobytes()); o['index'].write(r.astype(np.int32).tobytes())
            k = o['sample'][r] * G + h; o['one'] += np.bincount(k, u, o['one'].size).reshape(-1, G); o['two'] += np.bincount(k, u ** 2, o['two'].size).reshape(-1, G)
    for p, o in out.items():
        o['data'].close(); o['index'].close(); b = o['base']; low, high = o['total'].min(), o['total'].max(); print(dataset, p, 'sum per cell', round(low, 1), '-', round(high, 1)); seen = np.flatnonzero(o['size'])
        for part, kind, name in (('.d', np.float32, 'data'), ('.i', np.int32, 'indices')): np.save(f'{b}__{name}.npy', np.fromfile(b + part, kind)); os.remove(b + part)
        np.save(b + '__indptr.npy', np.concatenate([[0], np.cumsum(o['size'][seen])])); np.save(b + '__genes.npy', genes[seen]); np.savez(b + '__sums.npz', donor=[k[0] for k in o['samples']], time=[k[1] for k in o['samples']], n=np.bincount(o['sample']), one=o['one'][:, seen], two=o['two'][:, seen])
        o['t'].assign(sum_per_cell=o['total'].round(2)).to_csv(b + '__cells.csv.gz', index=False); n = o['t'].groupby(['donor', 'day']).size(); print(dataset, p, (len(o['t']), len(seen)), 'samples', len(n), 'cells per sample', n.min(), '-', n.max(), flush=True); assert .98e4 < low and high < 1.02e4, 'not scaled to 10,000 per cell'


def challenge(path, dataset, population, counts=False):
    """The infection trial: volunteers who received SARS-CoV-2 on day 0; the sample before it is day -1."""
    t = columns(path, ['patient_id', 'time_point', 'cell_compartment', 'cell_type', 'covid_status']); t = pd.DataFrame({'cell': np.arange(len(t)), 'donor': 'V' + t.patient_id.str.split('_').str[1].str.zfill(2), 'day': t.time_point.str[1:].astype(int), 'population': t.cell_compartment.map(population), 'state': t.cell_type, 'infection': t.covid_status.str.split().str[0].str.lower()})
    t = t[t.population.notna()].reset_index(drop=True); by_gene(path, dataset, t.iloc[choose(t)].reset_index(drop=True), counts)


def trial(): challenge(os.path.join(DATA, 'infection_trial_lindeboom2024', 'challenge_pbmc_cellxgene_230223.h5ad'), 'trial', {'Monocyte': 'monocytes', 'T CD4': 'T cells', 'T CD8': 'T cells', 'T Reg': 'T cells', 'NK': 'NK cells', 'NK CD56+': 'NK cells', 'B': 'B cells'}, counts=True)          # the file of the blood holds corrected counts, that of the nose log-normalised values
def nose(): challenge(os.path.join(DATA, 'infection_trial_lindeboom2024', 'challenge_nasal_cellxgene_230223.h5ad'), 'nose', {'Ciliated': 'ciliated cells', 'Secretory': 'secretory cells', 'Tissue resident lymphoid': 'lymphocytes'})


def nerve_table(obs):
    """Stem-cell lines on the way to dopaminergic neurons, days 11, 30 and 52, without the cells treated with rotenone; one pool per line, the one with the most usable samples."""
    t = pd.DataFrame({'cell': np.arange(len(obs)), 'donor': obs.donor_id.to_numpy(str), 'day': obs.time_point.str[1:].astype(int).to_numpy(), 'population': 'all cells', 'state': obs.celltype.to_numpy(str), 'batch': obs.pool_id.to_numpy(str)})[(obs.treatment == 'NONE').to_numpy()]
    size = t.groupby(['donor', 'batch', 'day']).size().unstack(fill_value=0); best = pd.DataFrame({'samples': (size >= MIN_CELLS).sum(axis=1), 'cells': size.sum(axis=1)}).reset_index()
    best = best.sort_values(['donor', 'samples', 'cells', 'batch'], ascending=[True, False, False, True]).drop_duplicates('donor').set_index('donor').batch; t = t[t.batch == t.donor.map(best)].reset_index(drop=True); return t.iloc[choose(t)].reset_index(drop=True)


def nerve():
    """The public file holds counts scaled to one total per cell; the smallest value of a cell is one count, which gives the counts back."""
    import h5py
    f = h5py.File(os.path.join(DATA, 'nerve_cells_jerber2021', 'all_timepoints_subsampled.h5'), 'r'); u = f['uns']; o = f['obs'][:]; name = lambda k: np.array([x.decode() for x in u[k + '_categories'][:]])[o[k]]
    table = nerve_table(pd.DataFrame({k: name(k) for k in ('donor_id', 'time_point', 'treatment', 'pool_id')} | {'celltype': [x.decode() if isinstance(x, bytes) else str(x) for x in (o['celltype'] if o['celltype'].dtype == object else name('celltype'))]})); start = f['X/indptr'][:]; want = table.cell.to_numpy(); blocks = []
    for a in range(0, len(want), 500):                                 # the kept cells in runs of neighbouring rows
        rows = want[a:a + 500]; cut = np.flatnonzero(np.diff(rows) > 200) + 1
        for run in np.split(rows, cut):
            s = start[run[0]:run[-1] + 2]; v, i = f['X/data'][s[0]:s[-1]], f['X/indices'][s[0]:s[-1]]; m = sp.csr_matrix((v, i, s - s[0]), shape=(len(s) - 1, len(f['var'])))[run - run[0]]
            least = np.minimum.reduceat(m.data, m.indptr[:-1]); m.data = m.data / np.repeat(least, np.diff(m.indptr)); assert np.abs(m.data - np.rint(m.data)).max() < .02, np.abs(m.data - np.rint(m.data)).max(); m.data = np.rint(m.data).astype(np.float32); blocks.append(m)
    counts = sp.vstack(blocks).tocsr(); save('nerve', counts, np.asarray(counts.sum(1)).ravel(), [g[0].decode() for g in f['var'][:]], table); folds('nerve', table.groupby('donor').batch.first())


def batches():
    """Donors that were processed together, for the two studies in which single donors are hidden: lines differentiated in the same experiment, and volunteers whose nuclei were pooled."""
    m = pd.read_csv(os.path.join(CARDIAC, 'GSE175634_collection_metadata.txt.gz'), sep='\t').dropna(subset=['Line']); g = m.groupby('Line')['Experiment Batch']; assert (g.nunique() == 1).all()
    write = lambda d, v: (json.dump({str(k): str(x) for k, x in v.items()}, open(os.path.join(WORK, f'{d}__batches.json'), 'w'), indent=1), print(d, 'batches', dict(v.value_counts()), flush=True)); write('cardiac', g.first())
    import h5py
    f = h5py.File(os.path.join(VACCINE, 'd71de9ae-523a-452b-9578-d006da7fb487.h5ad'), 'r')['obs']; column = lambda n: np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f[n]['categories'][:]])[f[n]['codes'][:]]
    t = pd.DataFrame({'donor': column('donor_id'), 'pool': column('pool')}); t = t[~t.donor.str.startswith('J')]; g = t.groupby('donor').pool; assert (g.nunique() == 1).all(); write('vaccine', g.first())


if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True)
    for name in sys.argv[1:]: globals()[name]()
