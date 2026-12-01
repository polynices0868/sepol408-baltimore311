"""Member 4: community differences and BGE long-wait diagnosis (no model needed).
Inputs: member 3's request-level merged table (16,032 rows) and the 199-tract summary.
Outputs: figures/fig_community_gap.png, figures/fig_bge_by_month.png, tables/*.csv
Run:    python community_bge_analysis.py <requests_merged.csv> <tract_summary.csv>
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

REQ, TRACT = sys.argv[1], sys.argv[2]
os.makedirs('figures', exist_ok=True); os.makedirs('tables', exist_ok=True)
PURPLE, LAV, INK, GREY = '#583B85', '#B6ACD1', '#20182F', '#625C6D'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'xtick.color': INK, 'ytick.color': GREY})

r = pd.read_csv(REQ, usecols=['sr_number', 'request_group', 'origin', 'created_month', 'wait_days', 'overdue', 'GEOID', 'council_district'], dtype={'GEOID': str})
t = pd.read_csv(TRACT, dtype={'GEOID': str})
assert len(r) == 16032 and r.GEOID.nunique() == 199

# Tract groups (described afterwards; not model inputs). 3 tracts have no income estimate.
t['income_group'] = pd.qcut(t['median_household_income'], 4, labels=['Q1\nlowest', 'Q2', 'Q3', 'Q4\nhighest'])
t['black_group'] = np.where(t['pct_black_nonhispanic'] >= 0.5, 'Majority\nBlack', 'Not majority\nBlack')
d = r.merge(t[['GEOID', 'income_group', 'black_group', 'median_household_income', 'pct_black_nonhispanic']], on='GEOID', how='left')
d['over_30d'] = d['wait_days'] > 30

def summarize(by):
    return (d.groupby([by, 'request_group'], observed=True)
             .agg(requests=('wait_days', 'size'), median_days=('wait_days', 'median'),
                  share_over_30d=('over_30d', 'mean'), overdue_share=('overdue', 'mean')).round(4).reset_index())
inc, blk = summarize('income_group'), summarize('black_group')
inc.to_csv('tables/wait_by_income_group.csv', index=False); blk.to_csv('tables/wait_by_black_group.csv', index=False)

# Tract-level check: BGE long-wait share vs income / race (tracts with >= 10 BGE requests)
bt = (d[d.request_group == 'streetlight_bge'].groupby('GEOID').agg(n=('wait_days', 'size'), share_over_30d=('over_30d', 'mean')).reset_index()
      .merge(t[['GEOID', 'median_household_income', 'pct_black_nonhispanic', 'poverty_rate']], on='GEOID'))
corr = bt[bt.n >= 10][['share_over_30d', 'median_household_income', 'pct_black_nonhispanic', 'poverty_rate']].corr(method='spearman')['share_over_30d'].round(2)
corr.to_csv('tables/bge_tract_spearman.csv')

# BGE by month, channel and council district
bge = d[d.request_group == 'streetlight_bge']
month = bge.groupby('created_month').agg(requests=('wait_days', 'size'), share_over_30d=('over_30d', 'mean'), median_days=('wait_days', 'median')).round(4)
month.to_csv('tables/bge_by_month.csv')
bge.groupby('origin').agg(requests=('wait_days', 'size'), share_over_30d=('over_30d', 'mean')).round(4).to_csv('tables/bge_by_origin.csv')
bge.groupby('council_district').agg(requests=('wait_days', 'size'), share_over_30d=('over_30d', 'mean')).round(4).sort_values('share_over_30d').to_csv('tables/bge_by_council_district.csv')

# ---- Figure 1: community gap (BGE share closed after 30 days) ----
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={'width_ratios': [4, 2.3]}, sharey=True)
for ax, tab, title in [(axes[0], inc, 'By tract income quartile'), (axes[1], blk, 'By tract racial makeup')]:
    s = tab[tab.request_group == 'streetlight_bge']
    x = np.arange(len(s)); v = s['share_over_30d'].values * 100
    ax.bar(x, v, color=PURPLE, width=0.6)
    for xi, vi in zip(x, v): ax.text(xi, vi + 0.4, f'{vi:.1f}%', ha='center', fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(s.iloc[:, 0].astype(str), fontsize=10)
    ax.set_title(title, fontsize=11, color=INK, loc='left'); ax.set_ylim(0, 20)
    ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True)
axes[0].set_ylabel('BGE streetlight requests\nclosed after 30 days (%)', fontsize=10)
fig.text(0.01, -0.02, 'Potholes: 0.1–0.2% closed after 30 days in every group. Income missing for 3 tracts.', fontsize=9, color=GREY)
plt.tight_layout(); plt.savefig('figures/fig_community_gap.png', dpi=220, bbox_inches='tight'); plt.close()

# ---- Figure 2: BGE long waits by month ----
fig, ax = plt.subplots(figsize=(9, 3.4))
mm = month.reset_index(); v = mm['share_over_30d'] * 100; small = mm['requests'] < 200
ax.plot(mm['created_month'], v, color=PURPLE, lw=2)
ax.scatter(mm.loc[~small, 'created_month'], v[~small], color=PURPLE, s=36, zorder=3)
ax.scatter(mm.loc[small, 'created_month'], v[small], facecolor='white', edgecolor=PURPLE, s=36, zorder=3, label='Fewer than 200 requests (Apr, May)')
ax.set_xticks(range(1, 13)); ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
ax.set_ylabel('Closed after 30 days (%)', fontsize=10); ax.set_ylim(0, 30)
ax.set_title('BGE streetlight requests by month filed (2025)', fontsize=11, color=INK, loc='left')
ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9, loc='upper left')
plt.tight_layout(); plt.savefig('figures/fig_bge_by_month.png', dpi=220, bbox_inches='tight'); plt.close()

print(corr.to_dict()); print(month.to_string())
