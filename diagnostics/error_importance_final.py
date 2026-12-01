"""Member 4: prediction errors and permutation importance for the FINAL model (Pooled RF).
Uses member 2's shared code (common.py, data/, fixed split) and member 3's test predictions.
Run with the team's versions: numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
    python error_importance_final.py <member2_dir> <member3_dir> <tract_summary.csv>
"""
import sys, os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

M2, M3, TRACT = sys.argv[1:4]
sys.path.insert(0, M2); import common
os.makedirs('figures', exist_ok=True); os.makedirs('tables', exist_ok=True)
PURPLE, LAV, INK, GREY = '#583B85', '#B6ACD1', '#20182F', '#625C6D'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999'})

d = common.load_data(M2); tr, te, folds, s = common.make_splits(d, M2)
model = common.fit_model('Pooled RF', d, tr)                      # selected final model (member 3)
Xte, yte = d.iloc[te][common.FEATURES], np.log1p(d.wait_days.iloc[te])
pred = np.expm1(np.maximum(model.predict(Xte), 0))

# 1) must equal member 3's test predictions
w = pd.read_csv(f'{M3}/results/test_predictions_wide.csv', dtype={'sr_number': str, 'GEOID': str})
t = pd.DataFrame({'sr_number': d.sr_number.iloc[te].values, 'request_group': d.request_group.iloc[te].values,
                  'created_month': d.created_month.iloc[te].values, 'GEOID': d.GEOID.iloc[te].values,
                  'actual_days': d.wait_days.iloc[te].values, 'pred_days': pred})
chk = t.merge(w[['sr_number', 'pred_pooled_days']], on='sr_number')
assert len(chk) == 3207 and np.allclose(chk.pred_days, chk.pred_pooled_days, atol=1e-6), 'does not match member 3'

# 2) errors by type (log RMSE for comparison; days for the audience)
rows = []
for g, x in [('ALL', t)] + list(t.groupby('request_group')):
    m = common.evaluate(x.actual_days, x.pred_days); m.update(request_group=g, n=len(x)); rows.append(m)
by_type = pd.DataFrame(rows)[['request_group', 'n', 'rmse_log', 'r2_log', 'mae_days', 'medae_days', 'bias_days']].round(3)
by_type.to_csv('tables/final_model_error_by_type.csv', index=False)

# 3) BGE: where the model misses
b = t[t.request_group == 'streetlight_bge'].copy()
b['bucket'] = pd.cut(b.actual_days, [-0.01, 7, 30, np.inf], labels=['Closed within 7 days', '7–30 days', 'Over 30 days'])
miss = b.groupby('bucket', observed=True).agg(requests=('actual_days', 'size'), mean_actual_days=('actual_days', 'mean'),
        mean_pred_days=('pred_days', 'mean'), median_abs_err_days=('pred_days', lambda p: np.median(np.abs(p - b.loc[p.index, 'actual_days'])))).round(2)
miss['share'] = (miss.requests / len(b)).round(3)
miss.to_csv('tables/bge_miss_by_actual_wait.csv')
bge_pred_max = float(b.pred_days.max()); bge_pred_p90 = float(b.pred_days.quantile(.9))

# 4) permutation importance on the test set (raw inputs, so one-hot variables move as one)
def perm(X, y, label):
    r = permutation_importance(model, X, y, scoring='neg_root_mean_squared_error', n_repeats=20, random_state=common.SEED, n_jobs=1)
    return pd.DataFrame({'input': X.columns, 'rmse_increase': r.importances_mean, 'sd': r.importances_std, 'subset': label})
imp = pd.concat([perm(Xte, yte, 'All test requests'),
                 perm(Xte[t.request_group.values == 'streetlight_bge'], yte[t.request_group.values == 'streetlight_bge'], 'BGE test requests')])
imp.round(4).to_csv('tables/permutation_importance_test.csv', index=False)

nice = {'request_group': 'Request type', 'season': 'Season', 'origin': 'Report channel', 'time_of_day': 'Time of day',
        'weekday': 'Weekday', 'pct_families_under50k': '% families under $50k', 'pct_black_nonhispanic': '% Black', 'pct_hispanic': '% Hispanic'}

# ---- Figure A: BGE actual vs predicted ----
fig, ax = plt.subplots(figsize=(6.2, 4.4))
ax.scatter(b.actual_days.clip(lower=0.05), b.pred_days.clip(lower=0.05), s=7, alpha=0.35, color=PURPLE, linewidths=0)
lim = [0.05, 600]; ax.plot(lim, lim, color='#999999', lw=1, ls='--')
ax.axvline(30, color=GREY, lw=0.8, ls=':'); ax.text(32, 0.08, '30 days', color=GREY, fontsize=9)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xticks([0.1, 1, 7, 30, 100, 500]); ax.set_xticklabels(['0.1', '1', '7', '30', '100', '500'])
ax.set_yticks([0.1, 1, 7, 30, 100, 500]); ax.set_yticklabels(['0.1', '1', '7', '30', '100', '500'])
ax.set_xlabel('Actual days to close'); ax.set_ylabel('Predicted days')
ax.set_title('BGE streetlights, test set (n = 1,650)', fontsize=11, loc='left', color=INK)
ax.text(1.5, 300, 'Dashed line = perfect prediction', fontsize=9, color=GREY)
plt.tight_layout(); plt.savefig('figures/fig_bge_errors.png', dpi=220); plt.close()

# ---- Figure B: permutation importance (all test requests) ----
a = imp[imp.subset == 'All test requests'].sort_values('rmse_increase')
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.barh([nice[c] for c in a.input], a.rmse_increase, xerr=a.sd, color=PURPLE, ecolor='#999999', height=0.6)
for y_, (v, e) in enumerate(zip(a.rmse_increase, a.sd)): ax.text(max(v, 0) + e + 0.003, y_, f'{v:.3f}', va='center', fontsize=9, color=INK)
ax.set_xlabel('Increase in test log RMSE when the input is shuffled')
ax.set_title('Permutation importance, final model (test set)', fontsize=11, loc='left', color=INK)
plt.tight_layout(); plt.savefig('figures/fig_permutation_importance.png', dpi=220); plt.close()

out = {'by_type': by_type.to_dict('records'), 'bge_miss': miss.reset_index().to_dict('records'),
       'bge_pred_max_days': round(bge_pred_max, 1), 'bge_pred_p90_days': round(bge_pred_p90, 1),
       'importance': imp.round(4).to_dict('records')}
json.dump(out, open('tables/member4_model_numbers.json', 'w'), indent=1, default=str)
print(by_type.to_string(index=False)); print(miss); print('BGE pred max', round(bge_pred_max, 1), 'p90', round(bge_pred_p90, 1))
print(imp.sort_values(['subset', 'rmse_increase'], ascending=[True, False]).round(4).to_string(index=False))
