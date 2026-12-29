"""Render Table S1 from assay metadata and check the three score components."""
import csv
from pathlib import Path

tables = Path(__file__).resolve().parents[1] / 'source_data'
with (tables / 'context.csv').open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 24 and len({r['task'] for r in rows}) == 12
tex = [r"""\begin{table}[H]
\centering
\captionsetup{width=\linewidth,font=small,justification=raggedright,singlelinecheck=false}
\caption{\textbf{Correspondence between Tox21 assays and LINCS contexts.} Parentheses give component scores. Each star represents one point out of five and a dash denotes zero. Bold type marks contexts scoring at least three points and the corresponding assay and Tox21 fields.}
\label{tab:context-correspondence}
\fontsize{9}{10.5}\selectfont
\setlength{\tabcolsep}{1.6pt}
\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}*{10}{c}@{}}
\toprule
& \multirow{2}{*}{\textbf{Endpoint}} &
\multicolumn{2}{c}{\textbf{Tox21}} &
\multicolumn{2}{c}{\textbf{LINCS}} &
\multicolumn{3}{c}{\textbf{Context correspondence}} &
\multirow{2}{*}{\shortstack{\textbf{Context score}\\(0--5)}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}
& & Cell & Time & Cell & Time & Cell (0--2) & Time (0--2) & Mechanistic (0--1) & \\
\midrule"""]


def span(count, text):
    return rf'\multirow{{{count}}}{{*}}{{{text}}}'


for i, r in enumerate(rows):
    family, assay = r['task'].split('-', 1)
    cell, duration = r['LINCS'], int(r['duration'])
    hours = int(float(r['hours'])) if r['hours'] else None
    assert (cell, duration) == [('MCF7', 24), ('HepG2', 6)][i % 2]
    assert rows[i - i % 2]['task'] == r['task']
    match = 2 if r['reporter'].split()[0] == cell else int(assay == 'AR' and cell == 'MCF7')
    time = 2 if hours == duration else int(hours is not None and abs(hours - duration) <= 8)
    mech = int(family == 'SR' and assay != 'MMP')
    score = match + time + mech
    assert [match, time, mech, score] == [int(r[k]) for k in ('cell', 'time', 'mechanism', 'score')]
    group = ''
    if i == 14:
        tex.append(r'\midrule')
    elif i and i % 2 == 0:
        tex.append(r'\addlinespace[1.8pt]')
    if i in (0, 14):
        group = span(14 if i == 0 else 10, r'\rotatebox[origin=c]{90}{\bfseries ' +
                     ('Nuclear receptor' if i == 0 else 'Stress response') + '}')
    left = [assay.replace('gamma', r'$\gamma$'), r['reporter'], f'{hours}~h' if hours else '--']
    mechanism = {'Aromatase': 'Enzymatic activity', 'MMP': 'Mitochondrial depolarization',
                 'ATAD5': 'ATAD5 protein accumulation'}.get(
        assay, 'Transcriptional response' if mech else 'Receptor activity')
    parts = [group] + [span(2, x) if i % 2 == 0 else '' for x in left] + [
        cell, f'{duration}~h', ['No match', 'Breast proxy', 'Exact'][match] + f' (+{match})',
        ['No match', 'Near match', 'Exact match'][time] + f' (+{time})',
        mechanism + f' (+{mech})', '$' + r'\bigstar' * score + '$' if score else r'\textit{--}']
    if score >= 3:
        parts[4:9] = [r'\textbf{' + x + '}' for x in parts[4:9]]
        parts[-1] = r'{\boldmath ' + parts[-1] + '}'
    if i % 2 == 0:
        pair = rows[i:i + 2]
        assert all(r[k] == pair[1][k] for k in ('task', 'reporter', 'hours', 'mechanism'))
        if max(int(row['score']) for row in pair) >= 3:
            parts[1:4] = [span(2, r'\textbf{' + x + '}') for x in left]
    tex.append(' & '.join(parts) + r' \\')
tex.append(r"""\bottomrule
\end{tabular*}
\end{table}
\clearpage
""")
out = Path(__file__).resolve().parents[3] / 'work'
out.mkdir(exist_ok=True)
(out / 'S1.tex').write_text('\n'.join(tex))
