"""All errors and the values shown in the figures, as one Excel workbook:  python workbook.py"""
import os
import pandas as pd
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
import core
from collect import NAME, SETS, TOOLS
T = os.path.join(core.SUMMARY, 'tables'); OUT = os.path.join(core.ROOT, 'article', 'data'); os.makedirs(OUT, exist_ok=True)
SHEETS = [('Main comparisons', 'main_comparisons', 'The planned comparisons: flow matching against the average shift (hidden time) and the other donors (new donor)', 'Figures 3b, 8b; Table S1'),
          ('By donor', 'by_donor', 'The same error ratios for every donor', 'Figures 3b, 8b'), ('By population', 'by_population', 'The same comparisons for single cell populations', 'Figure S2'),
          ('All comparisons', 'all_comparisons', 'Pairs of predictors and four measures of error', 'Figures 3c, 5e, 8c, S3; Tables S2, S3, S7, S11'), ('Errors by sample', 'errors_by_sample', 'Every predictor, donor, cell population and target time (random starts of the networks averaged)', 'Figures 3, 5, 6e, 6f, 8'),
          ('Steps', 'by_step', 'New donor: persistence, break-even value and error ratios for each step between two samples', 'Figures 4a, 4b, 4c'), ('Lasting differences', 'lasting_differences', 'Persistence with and without the genes that show the sex, HLA genes and variable genes of immune receptors; share of each group of genes in the lasting differences', 'Figure 4d'),
          ('Share of own cells', 'mixture_shares', 'Share of own cells in the mixture, learned from the training donors', 'Figure 5a'), ('Further ahead', 'further_ahead', 'New donor: from every sample to every later one', 'Figures 5b, S6'),
          ('Number of donors', 'donor_number', 'Heart cells: errors for 1 to 18 training donors', 'Figure 5c'), ('Averaging', 'averaging', 'Values for the formula on averaging over donors', 'Equation 2'), ('Donors and cells', 'donors_and_cells', 'Naive T cells: number of training donors and of cells per sample', 'Figure 5d'),
          ('Heart cells', 'heart_states_and_genes', 'Observed and predicted shares of cell states and average expression of selected genes', 'Figure 6a'), ('Nerve cells', 'neuron_states', 'Observed and predicted shares of cell states on day 52', 'Figure 6b'),
          ('Interferon response', 'interferon_nose', 'Ciliated cells: mean change of six interferon-response genes since the previous sample', 'Figure 6c'), ('Vaccine response', 'vaccine_genes', 'Monocytes: change of average expression from just before the second dose to a day after it', 'Figure 6d'),
          ('Same batch', 'same_batch', 'Predictors compared with donors of the same batch', 'Figure 7c; Table S6'), ('Same batch, errors', 'same_batch_errors', 'Errors by sample when batch mates of the new donor were among the training donors', 'Figure 7c'),
          ('Between batches', 'between_batches', 'Share of the differences between donors that lies between batches, observed and expected by chance', 'Figure 7a'), ('Steps within batches', 'steps_within_batches', 'Persistence and break-even value within batches, and error of flow matching told the batch divided by the error of the batch mates', 'Figure 7b'),
          ('Longer gaps', 'longer_gaps', 'Several neighboring times hidden at once', 'Figure 8d'), ('Settings', 'settings', 'Main comparisons under other settings', 'Figure S3; Table S5'),
          ('Second network', 'second_network', 'The network trained on whole samples, compared with every predictor', 'Figure S3; Table S4'), ('Second network, errors', 'second_network_errors', 'Its errors by sample', 'Figure S3'),
          ('Check', 'check', 'The check on the training donors, for each new donor and step', 'Figure S5a'), ('Strategies', 'strategies', 'Error of each strategy divided by the error of the other donors', 'Figure S5b'),
          ('Settings on wounds', 'calibration', 'Settings compared on wound fibroblasts', 'Table S9'), ('Paired cells', 'paired_cells', 'Flow matching against paired cells with other numbers of similar cells', 'Table S8'),
          ('Training fit', 'training_fit', 'Error for training donors divided by the error of no change', 'Table S10'), ('Simulation', 'simulation', 'Simulated donors', 'Figure S4')]
METHODS = {'flow random': 'flow matching, random pairs', 'flow ot': 'flow matching (main)', 'flow ot+donor': 'flow matching, knows donor', 'flow ot+batch': 'flow matching, told the batch', 'flow population': 'second network', 'mixture with flow ot': 'mixture with flow', 'mixture with flow population': 'mixture with second network',
           'paired interpolation': 'paired cells', 'paired shift': 'paired cells', 'mix of neighbours': 'mix of neighbors', 'other donors, re-centred': 'other donors, re-centered', 'half flow ot, half batch mates': 'half flow matching, half batch mates',
           'half flow ot+donor, half batch mates': 'half flow (knows donor), half batch mates', 'half flow ot+batch, half batch mates': 'half flow (told the batch), half batch mates', **TOOLS, **{'mixture with ' + k: 'mixture with ' + v for k, v in TOOLS.items()}}
RENAME = {'dataset': 'data set', 'even': 'break-even', 'over': 'persistence minus break-even', 'right': 'as expected', 'change': 'change between samples', 'differ': 'difference between donors', 'one': 'mean error of one other donor', 'pair': 'mean distance between other donors', 'all': 'error of all other donors',
          'expected': 'check: own cells', 'seen': 'flow better than other donors', 'flow': 'flow matching', 'shift': 'average shift', 'others': 'other donors', 'mixed': 'mixture with flow', 'choose': 'shifted or others, by check', 'pick': 'flow or others, by check', 'held': 'hidden', 'lr': 'learning rate', 'sigma': 'added noise', 'width': 'units per layer',
          'steps': 'training steps', 'weight': 'share of own cells', 'wilcoxon': 'Wilcoxon p', 'holm': 'p, Holm', 'batch.holm': 'batch.p, Holm', 'train_donors': 'training donors', 'training_donors': 'training donors', 'without': 'persistence without these genes', 'chance': 'share by chance', 'knob': 'setting of the simulation', 'mixture: average shift': 'mixture', **METHODS}
SPECIAL = {'check': {'expected': 'own cells / other donors, training donors', 'seen': 'flow matching / other donors, new donor'}, 'interferon_nose': {'change': 'change of expression'}}
COLUMNS = {'data set': 'Blood 1 and Blood 2 are the first and the second study of blood after vaccination; Blood 3 and Nose come from the same volunteers of the infection trial', 'task': 'time = hidden time, donor = new donor', 'hidden': 'hidden time or hidden donors; in the sheet Longer gaps, number of neighboring times hidden',
           'source, target': 'time of the current and of the predicted sample', 'method, reference': 'a predictor and the one it is compared with', 'energy': 'energy distance to the observed cells', 'wasserstein': 'Wasserstein distance', 'expression': 'root mean square difference in average expression',
           'composition': 'share of cells that would have to change their state', 'genes': 'correlation between predicted and observed changes of average expression', 'ratio, low, high': 'mean error ratio over donors with its 95% confidence interval', 'smallest, largest, lower': 'smallest and largest ratio of a donor; number of donors with a ratio below 1',
           'p; p, Holm; Wilcoxon p': 't test of the logarithms of the ratios, the same after Holm correction, Wilcoxon signed-rank test', 'columns starting with batch.': 'the same with batches as the unit', 'share of own cells': 'share of the donor\'s own cells in the mixture',
           'setting of the simulation': 'share of the cell mixture drawn anew (new donor) or of the movement specific to cell states (hidden time)', 'CF, CM, CMES, IPSC, MES, PROG, UNK': 'heart cells, published cell states: fibroblasts, heart muscle cells, heart mesoderm, stem cells, mesoderm, progenitors, unnamed',
           'DA': 'nerve cells: dopaminergic neurons; the other columns of this sheet are the other published cell types'}


def sheet(name):
    t = pd.read_csv(os.path.join(T, name + '.csv'), low_memory=False).round(6)
    if name in ('errors_by_sample', 'same_batch_errors', 'second_network_errors'): t = t.drop(columns='weight', errors='ignore')
    if 'dataset' in t: t['order'] = t.dataset.map(SETS.index); t = t.sort_values('order', kind='stable').drop(columns='order'); t['dataset'] = t.dataset.replace(NAME)
    for c in ('method', 'reference'):
        if c in t: t[c] = t[c].replace(METHODS)
    t = t.rename(columns={**RENAME, **SPECIAL.get(name, {})}); assert t.columns.is_unique, (name, list(t.columns)); return t.dropna(axis=1, how='all')


if __name__ == '__main__':
    with pd.ExcelWriter(os.path.join(OUT, 'results.xlsx'), engine='openpyxl') as w:
        a = pd.DataFrame([dict(Sheet=s[0], Content=s[2], Shown=s[3]) for s in SHEETS]); a.to_excel(w, sheet_name='Contents', index=False); pd.DataFrame(COLUMNS.items(), columns=['Column', 'Meaning']).to_excel(w, sheet_name='Contents', index=False, startrow=len(a) + 3)
        for name, f, _, _ in SHEETS: sheet(f).to_excel(w, sheet_name=name, index=False)
        for ws in w.book.worksheets:
            for c in ws[1]: c.font = Font(bold=True)
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 60)), 1): ws.column_dimensions[get_column_letter(i)].width = min(90, 2 + max(len(str(c.value)) if c.value is not None else 0 for c in col))
            if ws.title != 'Contents': ws.freeze_panes = 'A2'
    print('results.xlsx', len(SHEETS), 'sheets')
