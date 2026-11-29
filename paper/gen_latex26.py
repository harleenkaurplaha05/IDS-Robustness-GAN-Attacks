"""Generate LaTeX tables + pgfplots for Topic 26 from results/*.csv."""
import sys, os
import numpy as np, pandas as pd
R = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
A = pd.read_csv(os.path.join(R, 'raw_attack_results.csv'))
T = pd.read_csv(os.path.join(R, 'raw_transfer.csv'))
D = pd.read_csv(os.path.join(R, 'raw_adaptive.csv'))
IDS = ['LogReg', 'DecisionTree', 'RandomForest', 'NaiveBayes', 'LinearSVM', 'kNN', 'MLP (STD)', 'MLP (PGD-AT)', 'MLP (ACAT)']
SHORT = {'LogReg': 'LR', 'DecisionTree': 'DT', 'RandomForest': 'RF', 'NaiveBayes': 'NB', 'LinearSVM': 'SVM', 'kNN': 'kNN',
         'MLP (STD)': 'MLP', 'MLP (PGD-AT)': 'MLP-PGD', 'MLP (ACAT)': 'MLP-ACAT'}
NAME = {'LogReg': 'Logistic Regression', 'DecisionTree': 'Decision Tree', 'RandomForest': 'Random Forest',
        'NaiveBayes': 'Naive Bayes', 'LinearSVM': 'Linear SVM', 'kNN': '$k$-NN', 'MLP (STD)': 'MLP (standard)',
        'MLP (PGD-AT)': 'MLP (PGD-AT)', 'MLP (ACAT)': 'MLP (ACAT)'}
g = A.groupby('ids'); M = g.mean(numeric_only=True).reindex(IDS); S = g.std(numeric_only=True).reindex(IDS)
pm = lambda c, i, k=1: f'{100*M.loc[i,c]:.{k}f}{{\\tiny $\\pm${100*S.loc[i,c]:.{k}f}}}'
L = []
# Table: DR under attacks
L += [r'\begin{table*}[t]\centering',
      r'\caption{Detection rate (DR, \%) of the 12{,}833 malicious KDDTest+ flows before and after each attack, IDSGAN evasion increase rate (EIR, \%), mean{\tiny$\pm$std} over 3 seeds, and the largest EIR of any seed. Lower DR / higher EIR = less robust.}',
      r'\label{tab:attacks}\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\begin{tabular}{@{}lccccccc@{}}\toprule',
      r'IDS & Clean acc. & DR original & DR random & DR FP-PGD transfer & DR IDSGAN & EIR IDSGAN & EIR worst seed \\ \midrule']
for i in IDS:
    L.append(' & '.join([NAME[i], pm('clean_acc', i), pm('DR_orig', i), pm('DR_random', i), pm('DR_pgd_transfer', i),
                         pm('DR_idsgan', i), pm('EIR_idsgan', i), f'{100*g.max(numeric_only=True).loc[i,"EIR_idsgan"]:.1f}']) + r' \\' + (r' \midrule' if i == 'kNN' else ''))
L += [r'\bottomrule\end{tabular}\end{table*}', '']
# Table: per category
CATS = ['DoS', 'Probe', 'R2L', 'U2R']
L += [r'\begin{table}[t]\centering',
      r'\caption{Per-category DR (\%) before $\rightarrow$ after IDSGAN (mean of 3 seeds).}',
      r'\label{tab:cat}\scriptsize\setlength{\tabcolsep}{2.4pt}',
      r'\begin{tabular}{@{}lcccc@{}}\toprule', 'IDS & ' + ' & '.join(CATS) + r' \\ \midrule']
for i in IDS:
    L.append(' & '.join([SHORT[i]] + [f'{100*M.loc[i,"DR_orig_"+c]:.0f}$\\rightarrow${100*M.loc[i,"DR_idsgan_"+c]:.0f}' for c in CATS]) + r' \\')
L += [r'\bottomrule\end{tabular}\end{table}', '']
# Table: transfer matrix
TM = T.groupby(['gan_trained_on', 'evaluated_on']).EIR.mean().unstack().reindex(index=IDS, columns=IDS)
L += [r'\begin{table*}[t]\centering',
      r'\caption{Transferability: EIR (\%) of IDSGAN traffic generated against the row IDS when replayed against the column IDS (mean of 3 seeds). Diagonal = white-box-free direct attack.}',
      r'\label{tab:transfer}\footnotesize\setlength{\tabcolsep}{4pt}',
      r'\begin{tabular}{@{}l' + 'c' * len(IDS) + r'@{}}\toprule', r'GAN trained on $\downarrow$ / evaluated on $\rightarrow$ & ' + ' & '.join(SHORT[i] for i in IDS) + r' \\ \midrule']
for i in IDS:
    cells = []
    for j in IDS:
        v = 100 * TM.loc[i, j]; s = f'{v:.0f}'
        cells.append(f'\\textbf{{{s}}}' if i == j else s)
    L.append(SHORT[i] + ' & ' + ' & '.join(cells) + r' \\')
L += [r'\bottomrule\end{tabular}\end{table*}', '']
# Table: ARE
DA = D.groupby(['ids', 'round']).agg(['mean', 'std'])
L += [r'\begin{table*}[t]\centering',
      r'\caption{Adaptive Robustness Evaluation. Round 0 = original IDS vs IDSGAN; round $r\ge1$ = IDS retrained with all previous GAN traffic. Static DR = previous generator\textquotesingle s traffic vs the hardened IDS; adaptive DR = a fresh IDSGAN trained against the hardened IDS; gap = static $-$ adaptive (\%, mean{\tiny$\pm$std}, 3 seeds).}',
      r'\label{tab:are}\footnotesize',
      r'\begin{tabular}{@{}llccccc@{}}\toprule', r'IDS & Round & Clean acc. & FAR & DR static & DR adaptive & Gap \\ \midrule']
targets = [t for t in ['MLP (STD)', 'RandomForest', 'LogReg'] if t in D.ids.unique()]
for t in targets:
    for r in sorted(D[D.ids == t]['round'].unique()):
        row = DA.loc[(t, r)]
        f = lambda c: f'{100*row[(c,"mean")]:.1f}{{\\tiny $\\pm${100*row[(c,"std")]:.1f}}}'
        L.append(' & '.join([NAME[t] if r == 0 else '', str(r), f('clean_acc'), f('clean_FAR'), f('DR_static'), f('DR_adaptive'), f('gap')]) + r' \\')
    L.append(r'\midrule' if t != targets[-1] else '')
L += [r'\bottomrule\end{tabular}\end{table*}', '']
open(os.path.join(OUT, 'tables26.tex'), 'w').write('\n'.join(L))

# Figures: bar chart DR per IDS (orig vs IDSGAN), ARE line plots
F = [r'\begin{figure}[t]\centering', r'\begin{tikzpicture}',
     r'\begin{axis}[ybar, bar width=4pt, width=\columnwidth, height=5.2cm, ymin=0, ymax=105, ylabel={DR (\%)},',
     r' symbolic x coords={' + ','.join(SHORT[i] for i in IDS) + r'}, xtick=data, x tick label style={rotate=35, anchor=east, font=\scriptsize},',
     r' tick label style={font=\scriptsize}, label style={font=\footnotesize}, ymajorgrids, grid style={gray!25},',
     r' legend style={font=\tiny, at={(0.5,1.02)}, anchor=south, legend columns=4, draw=none}, enlarge x limits=0.07]']
for c, lab, sty in [('DR_orig', 'Original', 'fill=gray!70, draw=none'), ('DR_random', 'Random', 'fill=gray!25, draw=none'),
                    ('DR_pgd_transfer', 'FP-PGD transfer', 'fill=orange!70, draw=none'), ('DR_idsgan', 'IDSGAN', 'fill=red!75!black, draw=none')]:
    F.append(r'\addplot[' + sty + '] coordinates {' + ' '.join(f'({SHORT[i]},{100*M.loc[i,c]:.1f})' for i in IDS) + '};')
    F.append(r'\addlegendentry{' + lab + '}')
F += [r'\end{axis}\end{tikzpicture}', r'\caption{Detection rate of malicious flows under each attack (mean of 3 seeds).}', r'\label{fig:dr}', r'\end{figure}', '']
for t in targets:
    d = D[D.ids == t].groupby('round').mean(numeric_only=True)
    pass
F += [r'\begin{figure*}[t]\centering']
for t in targets:
    d = D[D.ids == t].groupby('round').mean(numeric_only=True)
    F += [r'\begin{tikzpicture}', r'\begin{axis}[width=0.33\textwidth, height=4.6cm, title={' + NAME[t] + r'}, title style={font=\footnotesize}, xlabel={round}, ylabel={\%}, xtick={0,1,2,3}, ymin=0, ymax=100,',
          r' tick label style={font=\scriptsize}, label style={font=\scriptsize}, grid=major, grid style={gray!25}, legend style={font=\tiny, at={(0.03,0.03)}, anchor=south west, fill opacity=0.85}]']
    for c, lab, sty in [('DR_static', 'static DR', 'gray, dashed, mark=o'), ('DR_adaptive', 'adaptive DR', 'red!75!black, very thick, mark=*'), ('clean_acc', 'clean acc.', 'black, dotted, mark=square')]:
        F.append(r'\addplot[' + sty + '] coordinates {' + ' '.join(f'({int(r)},{100*v:.1f})' for r, v in d[c].items()) + '};')
        if t == targets[0]: F.append(r'\addlegendentry{' + lab + '}')
    F += [r'\end{axis}\end{tikzpicture}']
F += [r'\caption{Adaptive Robustness Evaluation: detection of generated traffic by the hardened IDS when the attacker does not adapt (static) versus when it retrains its GAN (adaptive), and clean accuracy, over retraining rounds (mean of 3 seeds).}', r'\label{fig:are}', r'\end{figure*}']
open(os.path.join(OUT, 'figs26.tex'), 'w').write('\n'.join(F))
print('ok')

# ---------------- numeric macros for the prose ----------------
TAG = {'LogReg': 'LR', 'DecisionTree': 'DT', 'RandomForest': 'RF', 'NaiveBayes': 'NB', 'LinearSVM': 'SVM', 'kNN': 'KNN',
       'MLP (STD)': 'MLP', 'MLP (PGD-AT)': 'MLPPGD', 'MLP (ACAT)': 'MLPACAT'}
Mx = g.max(numeric_only=True).reindex(IDS); Mn = g.min(numeric_only=True).reindex(IDS)
N = []
def mac(name, v): N.append(f'\\newcommand{{\\{name}}}{{{v}}}')
f1 = lambda v: f'{100*v:.1f}'
for i in IDS:
    t = TAG[i]
    for col, nm in [('clean_acc', 'acc'), ('DR_orig', 'dro'), ('DR_idsgan', 'drg'), ('EIR_idsgan', 'eir'), ('EIR_random', 'eirrnd'),
                    ('EIR_pgd_transfer', 'eirpgd'), ('DR_pgd_transfer', 'drpgd'), ('pert_L1_idsgan', 'lone')]:
        mac(nm + t, f1(M.loc[i, col]) if nm != 'lone' else f'{M.loc[i, col]:.2f}')
    mac('eirmax' + t, f1(Mx.loc[i, 'EIR_idsgan'])); mac('eirmin' + t, f1(Mn.loc[i, 'EIR_idsgan'])); mac('eirsd' + t, f1(S.loc[i, 'EIR_idsgan']))
mac('eirrndmean', f1(M.EIR_random.mean())); mac('eirpgdmean', f1(M.EIR_pgd_transfer.mean())); mac('eirganmean', f1(M.EIR_idsgan.mean()))
mac('eirganmaxmean', f1(Mx.EIR_idsgan.mean()))
mac('loneganmean', f'{M.pert_L1_idsgan.mean():.2f}'); mac('lonerndmean', f'{M.pert_L1_random.mean():.2f}'); mac('lonepgdmean', f'{M.pert_L1_pgd.mean():.2f}')
off = TM.values[~np.eye(len(IDS), dtype=bool)]
mac('transoff', f1(off.mean())); mac('transdiag', f1(np.diag(TM.values).mean()))
for c in CATS:
    mac('catdrop' + c.replace('2', 'two'), f1((M['DR_orig_' + c] - M['DR_idsgan_' + c]).mean()))
DM_ = D.groupby(['ids', 'round']).mean(numeric_only=True)
R = int(D['round'].max()); mac('arerounds', str(R)); mac('nseeds', str(A.seed.nunique()))
for t in targets:
    tg = TAG[t]
    for r in range(R + 1):
        x = DM_.loc[(t, r)]; rr = 'ABCDEFG'[r]
        mac(f'are{tg}st{rr}', f1(x.DR_static)); mac(f'are{tg}ad{rr}', f1(x.DR_adaptive)); mac(f'are{tg}gap{rr}', f'{100*x.gap:+.1f}')
        mac(f'are{tg}acc{rr}', f1(x.clean_acc)); mac(f'are{tg}far{rr}', f1(x.clean_FAR))
    mac(f'are{tg}gapmaxB', f'{100*D[(D.ids==t)&(D["round"]==1)].gap.max():+.1f}')
r1 = DM_.xs(1, level='round'); mac('aregapmeanB', f1(r1.gap.mean()))
rl = DM_.xs(R, level='round'); mac('aregapmeanLast', f'{100*rl.gap.mean():+.1f}')
open(os.path.join(OUT, 'numbers26.tex'), 'w').write('\n'.join(N) + '\n')
print('macros', len(N))
