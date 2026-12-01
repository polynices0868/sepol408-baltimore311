import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
PURPLE, LAV, INK, GREY = '#583B85', '#B6ACD1', '#20182F', '#625C6D'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999'})
w = pd.read_csv('tables/wait_by_junzhe_cluster.csv'); m = pd.read_csv('tables/request_mix_by_junzhe_cluster.csv')
order = ['A. Majority-Black, higher poverty', 'B. Lower poverty, mostly non-Black', 'C. Hispanic enclave']
labels = ['A. Majority-Black,\nhigher poverty\n(118 tracts)', 'B. Lower poverty,\nmostly non-Black\n(70 tracts)', 'C. Hispanic\nenclave\n(11 tracts)']
bge = w[w.request_group == 'streetlight_bge'].set_index('cluster').loc[order, 'share_over_30d'] * 100
mix = m.set_index('cluster').loc[order, 'streetlight_bge'] * 100
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
for ax, v, title, color in [(axes[0], bge, 'BGE requests closed after 30 days (%)', PURPLE), (axes[1], mix, 'Share of requests that are BGE streetlights (%)', LAV)]:
    x = np.arange(3); ax.bar(x, v.values, color=color, width=0.6)
    for xi, vi in zip(x, v.values): ax.text(xi, vi + 1, f'{vi:.1f}%', ha='center', fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_title(title, fontsize=11, loc='left', color=INK)
    ax.set_ylim(0, max(v.values) * 1.25); ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True); ax.tick_params(axis='y', colors=GREY)
fig.text(0.01, -0.03, 'Tract types: k-means on poverty rate, % Black and % Hispanic (Junzhe Sun, individual assignment), reproduced exactly.', fontsize=9, color=GREY)
plt.tight_layout(); plt.savefig('figures/fig_cluster_gap.png', dpi=220, bbox_inches='tight')
