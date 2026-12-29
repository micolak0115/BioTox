"""Render validation and test macro-AUPRC for the primary and matched cohorts."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'source_data'
PRIMARY = pd.read_csv(DATA / 'shared.csv', float_precision='round_trip').set_index(['model', 'split'])
MATCHED = pd.read_csv(DATA / 'matched_assay_ap.csv', float_precision='round_trip')
TASKS = list(PRIMARY.columns[:12])
GROUPS = [TASKS[:7], TASKS[7:], TASKS]


def metrics(arm, suffix, strategy, head):
    values = []
    for split in ['valid', 'test']:
        if arm == 'Main':
            ap = PRIMARY.loc[(f'{arm}_{strategy}_{head}{suffix}', split), TASKS]
        else:
            sub = MATCHED[(MATCHED.cell == arm) & (MATCHED.split == split)
                          & (MATCHED.model == f'{strategy}_{head}')]
            ap = sub.set_index('task').AP
        assert ap.index.is_unique and set(ap.index) == set(TASKS)
        assert ap.between(0, 1).all()
        values.extend(ap.loc[tasks].mean() for tasks in GROUPS)
    return values


def render():
    lines = [r"""\begin{table}[p]
\centering
\captionsetup{width=\linewidth,font=footnotesize,justification=raggedright,singlelinecheck=false}
\caption{\textbf{Validation and test macro-AUPRC across fusion configurations.}
Counts give the numbers of training, validation and test compounds for the fusion models. NR and SR denote nuclear receptor and stress response assays. Bold rows mark the highest validation macro-AUPRC (All) within each strategy and cohort, including shuffled controls.}
\label{tab:assay-ap}
\fontsize{10}{12.6}\selectfont
\setlength{\tabcolsep}{2.1pt}
\setlength{\aboverulesep}{1.3pt}
\setlength{\belowrulesep}{1.3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}c|cccccccc@{}}
\toprule
\multirow{2}{*}{\shortstack{Cohort\\(train/valid/test)}} & \multirow{2}{*}{Strategy} & \multirow{2}{*}{Head} &
\multicolumn{3}{c}{Validation} & \multicolumn{3}{c}{Test} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
& & & NR & SR & All & NR & SR & All \\"""]

    for arm, suffix, name in [
            ('Main', '', r'Primary MCF7\\(906/302/302)'),
            ('Main', '_Shuffle', r'Primary MCF7\\Shuffled\\(906/302/302)'),
            ('MCF7', '', r'Matched MCF7\\(400/146/148)'),
            ('HepG2', '', r'Matched HepG2\\(400/146/148)')]:
        lines.append(r'\midrule')
        label = r'\multirow{9}{*}[-5pt]{\shortstack[c]{' + name + '}}'
        for strategy in ['Early', 'Residual', 'Late']:
            if strategy != 'Early':
                lines.append(r'\addlinespace[5pt]')
            method = r'\multirow{3}{*}{' + strategy + '}'
            scores = {head: metrics(arm, suffix, strategy, head) for head in ['L1', 'L2', 'MLP']}
            winner = max(scores, key=lambda h: scores[h][2])
            for head, vals in scores.items():
                cells = [f'{v:.4f}' for v in vals]
                if head == winner:
                    head, *cells = [r'\textbf{' + v + '}' for v in [head, *cells]]
                lines.append(' & '.join([label, method, head] + cells) + r' \\')
                label = method = ''
    lines.extend([r'\bottomrule', r'\end{tabular*}', r'\end{table}', r'\clearpage'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    (HERE / 'Table_S09.tex').write_text(render())
