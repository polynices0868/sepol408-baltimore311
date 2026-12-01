import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
PURPLE, LAV, INK, GREY = '#583B85', '#B6ACD1', '#20182F', '#625C6D'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999'})
order = ['A. Majority-Black, higher poverty', 'B. Lower poverty, mostly non-Black', 'C. Hispanic enclave']
labels = ['A. Majority-Black,\nhigher poverty', 'B. Lower poverty,\nmostly non-Black', 'C. Hispanic\nenclave']
a = pd.read_csv('tables/disparity_error_by_tract_type.csv').set_index('cluster').loc[order]
b = pd.read_csv('tables/disparity_error_by_tract_type_and_request.csv').query('request_group=="streetlight_bge"').set_index('cluster').loc[order]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
for ax, tab, title, color in [(axes[0], a, 'All test requests', LAV), (axes[1], b, 'BGE streetlight test requests', PURPLE)]:
    x = np.arange(3); v = tab.mean_abs_err_days.values
    ax.bar(x, v, color=color, width=0.6)
    for xi, vi, n in zip(x, v, tab.test_requests.values): ax.text(xi, vi + 0.6, f'{vi:.1f}', ha='center', fontsize=11, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f'{l}\n(n = {int(n):,})' for l, n in zip(labels, tab.test_requests.values)], fontsize=9)
    ax.set_title(title, fontsize=11, loc='left', color=INK); ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True); ax.tick_params(axis='y', colors=GREY)
axes[0].set_ylabel('Mean absolute error (days)', fontsize=10); axes[0].set_ylim(0, 29)
plt.tight_layout(); plt.savefig('figures/fig_disparity.png', dpi=220, bbox_inches='tight')
