"""Compact disparity chart for slide 2: mean absolute error (days) by tract type, all requests vs BGE only.
Run after disparity_by_tract_type.py: python fig_disparity_compact.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
PURPLE, LAV, INK, GREY = '#583B85', '#B6ACD1', '#20182F', '#625C6D'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999'})
order = ['A. Majority-Black, higher poverty', 'B. Lower poverty, mostly non-Black', 'C. Hispanic enclave']
a = pd.read_csv('tables/disparity_error_by_tract_type.csv').set_index('cluster').loc[order]
b = pd.read_csv('tables/disparity_error_by_tract_type_and_request.csv').query('request_group=="streetlight_bge"').set_index('cluster').loc[order]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
x = np.arange(3); w = 0.36
for off, tab, lab, col in [(-w/2, a, 'All test requests', LAV), (w/2, b, 'BGE streetlights only', PURPLE)]:
    v = tab.mean_abs_err_days.values
    ax.bar(x + off, v, w, color=col, label=lab)
    for xi, vi in zip(x + off, v): ax.text(xi, vi + 0.5, f'{vi:.1f}', ha='center', fontsize=12, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f'{t}\n(n = {int(n):,} / {int(m):,})' for t, n, m in zip(['A. Majority-Black', 'B. Mostly non-Black', 'C. Hispanic'], a.test_requests, b.test_requests)], fontsize=11)
ax.set_ylabel('Mean absolute error (days)', fontsize=11); ax.set_ylim(0, 29)
ax.set_title('Prediction error by tract type (test set)', fontsize=12, loc='left', color=INK)
ax.legend(frameon=False, fontsize=11, loc='upper left'); ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True); ax.tick_params(axis='y', colors=GREY)
plt.tight_layout(); plt.savefig('figures/fig_disparity_compact.png', dpi=220, bbox_inches='tight')
