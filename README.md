# Persistence of donor differences in single-cell time courses

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25735483.svg)](https://doi.org/10.5281/zenodo.25735483)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

One number tells which cells best predict a person's next single-cell sample, the person's own earlier cells or those of other donors: *persistence*, the part of the differences between donors that is still there at the next sample. Above a break-even value the donor's own cells are the better source.

This code calculates persistence and the break-even value, and tests them in nine public human data sets (432 donors, 1.6 million cells). It predicts the cells of new donors and of hidden sampling times from the donor's own cells, from the cells of other donors, and from both.

The programs use the processor only; no graphics card is needed.

## Installation

```bash
git clone https://github.com/PeterPonyu/persistence-of-donor-differences.git
cd persistence-of-donor-differences
pip install -r requirements.txt
```

## Data

Put the files of every study into its own folder in `data/`, next to `code/` (or set the environment variable `DATA`).

| Data set | Folder | Source |
|---|---|---|
| Wounds (`wound`) | `GSE241132` | GEO GSE241132 |
| Heart cells (`cardiac`) | `GSE175634` | GEO GSE175634 |
| T cells (`tcell`) | `tcell_activation_soskic2022` | https://trynkalab.cog.sanger.ac.uk/3obj/ (`phase2_data_qced_cells_cellCycleScored*`) |
| Endoderm (`endoderm`) | `ipsc_endoderm_cuomo2020` | https://zenodo.org/records/3625024 (`raw_counts.csv.zip`, `cell_metadata_cols.tsv`) |
| Blood 1 (`blood`) | `GSE171964` | GEO GSE171964 |
| Blood 2 (`vaccine`) | `vaccine_blood_eryilmaz2026` | CELLxGENE, https://datasets.cellxgene.cziscience.com/d71de9ae-523a-452b-9578-d006da7fb487.h5ad |
| Nose (`nose`), Blood 3 (`trial`) | `infection_trial_lindeboom2024` | Human Cell Atlas Data Portal, SARS-CoV-2 challenge study of Lindeboom et al. 2024 (`challenge_nasal_cellxgene_230223.h5ad`, `challenge_pbmc_cellxgene_230223.h5ad`) |
| Nerve cells (`nerve`) | `nerve_cells_jerber2021` | https://doi.org/10.5281/zenodo.4651413 (`all_timepoints_subsampled.h5`) |

## Steps

Run the programs in `code/`. Results go to `results/`. The results of every test are also on Figshare ([doi:10.6084/m9.figshare.35508169](https://doi.org/10.6084/m9.figshare.35508169)); unpack `records.zip` into `results/` to start at step 8.

1. `python prepare.py wound cardiac tcell endoderm blood vaccine nose trial nerve`: choose the cells and keep their counts in `work/`.
2. `python store.py "<study>__<cell population>"`: normalize and store gene by gene, once for every population in `work/`.
3. `python lists.py <list>`: print one command per task; run them in any order, one core each. For chosen studies: `python lists.py main:tcell:endoderm`.
   - `describe`, `atlas`, `lasting`: the data without any prediction
   - `main`: every hidden time and every hidden donor (10 to 20 minutes per task)
   - `gaps`: several neighboring times hidden at once
   - `population`: the second network, trained without pairs of cells (`population_length`: its training length)
   - `curve`, `donors_and_cells`: number of training donors and of cells
   - `settings`, `calibration`, `without`, `paired`, `control`: other settings, blood without two volunteers, other numbers of similar cells, new donors without sex, HLA and receptor genes
   - `changes`: observed and predicted changes of all genes (after `main`)
   - `batches`: donors that were processed together, no network (labels: `python prepare.py batches`)
   - `within`: networks trained with batch mates of every new donor
   - `simulation`: simulated donors
4. `python expected.py <data set>`: persistence and break-even of every step (after `describe`), and the source that should predict better. For the nose, Blood 3 and the nerve cells this was run before `main`.
5. `python published.py '<json>'`: a published tool on one task of `main` (lists: `published_lists.py`). moscot, scNODE, MIOFlow and PRESCIENT must be installed; `TOOLS` is the folder that holds them, `MOSCOT` the Python program of the environment with moscot.
6. `python examples.py`, then `python extract.py main <file> <donors>` for every line it prints: cells of the example donors.
7. `python facts.py` (numbers of cells) and `python maps.py <study>_<population>` (maps of cells).
8. `python tables.py`, `python workbook.py`: all numbers and tables, and the workbook with the values of the figures.
9. `python figures/fig1.py` to `fig8.py` and `python figures/figs.py`: the figures. The drawings of tissues and cells are made by `figures/draw.py` (needs Inkscape); the figures need pdfLaTeX.

| File | Content |
|---|---|
| `core.py` | data access, axes, energy distance, optimal transport pairs, flow matching |
| `run.py` | one hidden time or one hidden donor: train, predict, score |
| `collect.py` | error ratios by donor, intervals, tests, persistence, check before training, mixture |
| `describe.py`, `lasting.py` | change over time, donor differences, persistence, genes that keep donors apart |
| `changes.py`, `answers.py`, `extract.py` | changes of genes, cell states and genes of new donors, cells of example donors |
| `published.py`, `moscot_pairs.py` | published tools on the same tasks |
| `batches.py` | differences between and within batches, donors of the same batch as a prediction |
| `simulate.py`, `paired.py` | simulated donors, paired cells with other numbers of similar cells |
| `tables.py`, `workbook.py` | all numbers and tables, and the workbook |
| `figures/style.py`, `panels.py`, `cells.py`, `data.py` | colors, sizes and panels that the figures share |

Tested with Python 3.13, PyTorch 2.12, NumPy 2.2, SciPy 1.16, scikit-learn 1.6, POT 0.9.6, pandas 2.3, Matplotlib 3.10, umap-learn 0.5.9.

## Citation

Please cite the archived software: Fu Z. *Persistence of donor differences in single-cell time courses*. Zenodo, [doi:10.5281/zenodo.25735483](https://doi.org/10.5281/zenodo.25735483). The button "Cite this repository" gives the same entry.

Results of every test and the values shown in the figures: [doi:10.6084/m9.figshare.35508169](https://doi.org/10.6084/m9.figshare.35508169).

## License

MIT, see [`LICENSE`](LICENSE). The data sets keep the terms of their sources.
