"""Member 3 figures. Every value is read from results/*.csv written by type_models.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R, F = ROOT / 'results', ROOT / 'figures'
F.mkdir(exist_ok=True)

INK, MUTED, GRID = '#20182F', '#625C6D', '#E4E0EA'
POOL_C, SPLIT_C = '#6A4C9C', '#0E8C74'          # validated: CVD dE 14.7, normal dE 22.3
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False})

paired = pd.read_csv(R / 'cv_paired_by_fold.csv')
sel = json.loads((R / 'selection_member3.json').read_text())
se = sel['best_se']

# ---- Figure 1: fold-by-fold paired comparison -------------------------------------------
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True,
                           gridspec_kw={'width_ratios': [1.25, 1], 'wspace': .08})
y = np.arange(len(paired))[::-1].astype(float)
off = .13                                    # small vertical offset so overlapping points stay visible
for yi, (_, r) in zip(y, paired.iterrows()):
    a.plot([r['Pooled RF'], r['Type-specific RF']], [yi + off, yi - off], color='#C9C2D6', lw=1.5, zorder=1)
a.scatter(paired['Pooled RF'], y + off, s=80, color=POOL_C, zorder=3, label='Pooled RF', edgecolor='white', linewidth=1.2)
a.scatter(paired['Type-specific RF'], y - off, s=80, color=SPLIT_C, zorder=3, label='Type-specific RF', marker='D',
          edgecolor='white', linewidth=1.2)
a.set_yticks(y, [f'Fold {int(k) + 1}' for k in paired.fold])
a.tick_params(axis='y', length=0)
a.set_xlabel('Validation log RMSE (lower is better)')
a.set_title('A. Same five folds, both designs', loc='left', fontsize=13, fontweight='bold')
a.grid(axis='x', color=GRID, lw=.8); a.set_axisbelow(True)
a.set_xlim(1.035, 1.112)
a.set_ylim(-.7, y.max() + .7)

d = paired['split_minus_pooled'].to_numpy()
b.axvspan(-se, se, color='#F1EEF6', zorder=0)
b.axvline(0, color=MUTED, lw=1)
b.axvline(d.mean(), color=SPLIT_C, lw=1.3, ls='--', zorder=1)
b.scatter(d, y, s=70, color=SPLIT_C, marker='D', zorder=3, edgecolor='white', linewidth=1.2)
for yi, v in zip(y, d):
    b.annotate(f'{v:+.4f}', (v, yi), xytext=(9, 0), textcoords='offset points', ha='left', va='center',
               fontsize=10.5, color=INK, bbox=dict(boxstyle='round,pad=.15', fc='#F1EEF6', ec='none'), zorder=4)
b.set_xlim(-se * 1.1, se * 1.1)
b.set_xticks([-0.01, -0.005, 0, 0.005, 0.01], ['-0.010', '-0.005', '0', '+0.005', '+0.010'])
b.tick_params(axis='y', length=0)
b.spines['left'].set_visible(False)
b.set_xlabel('Type-specific minus pooled (negative = split better)')
b.set_title('B. Paired difference (shaded = ±1 SE)', loc='left', fontsize=13, fontweight='bold')
b.text(se * 1.05, -.5, f'1 SE = {se:.4f}', ha='right', fontsize=9.5, color=MUTED, va='center')
b.text(d.mean() - se * .04, y.max() + .5, f'mean {d.mean():+.4f}', ha='right', fontsize=10, color=SPLIT_C, va='center')
fig.legend(*a.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .995), ncol=2, frameon=False)
fig.subplots_adjust(left=.08, right=.98, top=.83, bottom=.13)
fig.savefig(F / 'fold_paired_comparison.png', dpi=200, facecolor='white')
plt.close(fig)

# ---- Figure 2: per-type comparison (training CV, fold means) ------------------------------
s = pd.read_csv(R / 'cv_summary_by_type_member3.csv').set_index('request_group')
order = ['pothole', 'streetlight_bge', 'streetlight_city']
labels = ['Potholes', 'BGE\nstreetlights', 'City\nstreetlights*']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'wspace': .28})
for ax, metric, title, fmt in [(axes[0], 'rmse_log', 'A. CV log RMSE', '{:.3f}'),
                               (axes[1], 'mae_days', 'B. CV mean absolute error (days)', '{:.2f}')]:
    x = np.arange(len(order)); w = .36
    pv = s.loc[order, f'{metric}_pooled_mean'].to_numpy(); sv = s.loc[order, f'{metric}_split_mean'].to_numpy()
    ax.bar(x - w / 2 - .01, pv, w, color=POOL_C, label='Pooled RF')
    ax.bar(x + w / 2 + .01, sv, w, color=SPLIT_C, label='Type-specific RF')
    top = max(pv.max(), sv.max())
    for xi, v in zip(x - w / 2 - .01, pv):
        ax.text(xi, v + top * .015, fmt.format(v), ha='center', va='bottom', fontsize=10, color=INK)
    for xi, v in zip(x + w / 2 + .01, sv):
        ax.text(xi, v + top * .015, fmt.format(v), ha='center', va='bottom', fontsize=10, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, top * 1.15)
    ax.set_title(title, loc='left', fontsize=13, fontweight='bold')
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .995), ncol=2, frameon=False)
fig.text(.01, .015, '* City streetlights reuse the pooled-RF prediction, so both bars are identical. '
         'Fold means over 5 training folds (12,825 requests).', fontsize=9.5, color=MUTED)
fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.2)
fig.savefig(F / 'by_type_comparison.png', dpi=200, facecolor='white')
plt.close(fig)
print('figures written:', sorted(p.name for p in F.glob('*.png')))
