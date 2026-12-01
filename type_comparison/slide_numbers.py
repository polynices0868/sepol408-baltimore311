"""Collect every number shown on the Member 3 slides from the result CSVs (no hand-typed values)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
R, REF = ROOT / 'results', ROOT.parent / 'models/results'
P, S = 'Pooled RF', 'Type-specific RF'

sel = json.loads((R / 'selection_member3.json').read_text())
cv = pd.read_csv(R / 'cv_folds_member3.csv')
summ = pd.read_csv(R / 'cv_summary_by_type_member3.csv').set_index('request_group')
tm = pd.read_csv(R / 'test_metrics_member3.csv').set_index(['model', 'request_group'])
grp = pd.read_csv(REF / 'group_cv.csv').groupby('model').rmse_log.mean()
noacs = pd.read_csv(REF / 'no_acs_cv_summary.csv').set_index('model').rmse_log_mean
oof = pd.read_csv(R / 'oof_predictions_wide.csv')

n = {
    'cv_pooled': cv[cv.model == P].rmse_log.mean(), 'cv_split': cv[cv.model == S].rmse_log.mean(),
    'cv_diff': sel['mean_diff_split_minus_pooled'], 'se': sel['best_se'],
    'folds_split_better': int(summ.loc['ALL', 'folds_split_better_rmse_log']),
    'train_pooled': cv[cv.model == P].train_rmse_log.mean(), 'train_split': cv[cv.model == S].train_rmse_log.mean(),
    'bge_r2_pooled': summ.loc['streetlight_bge', 'r2_log_pooled_mean'], 'bge_r2_split': summ.loc['streetlight_bge', 'r2_log_split_mean'],
    'grp_pooled': grp[P], 'grp_split': grp[S], 'noacs_pooled': noacs[P], 'noacs_split': noacs[S],
    'test_pooled': tm.loc[(P, 'ALL'), 'rmse_log'], 'test_split': tm.loc[(S, 'ALL'), 'rmse_log'],
    'test_mae_pooled': tm.loc[(P, 'ALL'), 'mae_days'], 'test_mae_split': tm.loc[(S, 'ALL'), 'mae_days'],
    'city_train_rows': int((oof.request_group == 'streetlight_city').sum()),
    'selected': sel['selected'],
}
for t in ['pothole', 'streetlight_bge']:
    for m in ['rmse_log', 'mae_days']:
        n[f'{t}_{m}_pooled'] = summ.loc[t, f'{m}_pooled_mean']
        n[f'{t}_{m}_split'] = summ.loc[t, f'{m}_split_mean']
n = {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in n.items()}
(R / 'slide_numbers.json').write_text(json.dumps(n, indent=2))
print(json.dumps(n, indent=2))
