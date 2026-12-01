"""Independent checks of Member 3 outputs.

1. Recompute every summary metric from the saved per-row predictions.
2. Structural checks: fold IDs equal data/splits.csv, City predictions identical,
   each training request predicted exactly once.
3. Reproduction: compare with Member 2's reference results in
   reference/member2_results/ (fold-level and per-type tables) and, if the
   Member 2 package folder is given, with its per-row predictions.

Usage:  python verify_member3.py [path/to/Baltimore311_Member2_final]
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import evaluate

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
REF = ROOT.parent / 'models/results'
TOL = 1e-9
POOLED, SPLIT = 'Pooled RF', 'Type-specific RF'
checks = {}


def close(a, b):
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=TOL))


rd = lambda p: pd.read_csv(p, dtype={'sr_number': str, 'GEOID': str})
oof, test = rd(R / 'oof_predictions_wide.csv'), rd(R / 'test_predictions_wide.csv')
splits = rd(ROOT / 'data/splits.csv')

# 2. structure
tr = splits[splits.split == 'train'].set_index('sr_number')
checks['oof_rows_equal_training_set'] = len(oof) == len(tr) == 12825 and oof.sr_number.is_unique and set(oof.sr_number) == set(tr.index)
checks['oof_fold_ids_match_splits'] = bool((oof.set_index('sr_number').fold == tr.cv_fold.reindex(oof.sr_number)).all())
te = splits[splits.split == 'test']
checks['test_rows_equal_test_set'] = len(test) == len(te) == 3207 and set(test.sr_number) == set(te.sr_number)
for name, f in [('oof', oof), ('test', test)]:
    c = f[f.request_group == 'streetlight_city']
    checks[f'{name}_city_identical'] = bool((c.pred_pooled_days == c.pred_split_days).all())
    checks[f'{name}_split_differs_for_pothole_bge'] = bool((f[f.request_group != 'streetlight_city'].pred_pooled_days
                                                           != f[f.request_group != 'streetlight_city'].pred_split_days).mean() > .99)

# 1. recompute summaries from per-row predictions
tf = pd.read_csv(R / 'cv_by_type_fold.csv')
ok = True
for _, r in tf.iterrows():
    f = oof[oof.fold == r.fold]
    if r.request_group != 'ALL':
        f = f[f.request_group == r.request_group]
    col = 'pred_pooled_days' if r.model == POOLED else 'pred_split_days'
    m = evaluate(f.actual_days, f[col])
    ok &= len(f) == r.n and all(close(m[k], r[k]) for k in m)
checks['fold_type_metrics_recomputed'] = bool(ok)

tm = pd.read_csv(R / 'test_metrics_member3.csv')
ok = True
for _, r in tm.iterrows():
    f = test if r.request_group == 'ALL' else test[test.request_group == r.request_group]
    m = evaluate(f.actual_days, f['pred_pooled_days' if r.model == POOLED else 'pred_split_days'])
    ok &= all(close(m[k], r[k]) for k in m)
checks['test_metrics_recomputed'] = bool(ok)

# overall RMSE = request-weighted combination of per-type MSEs (not the mean of type RMSEs)
oo = pd.read_csv(R / 'cv_oof_by_type_member3.csv')
ok = True
for mdl, g in oo.groupby('model'):
    parts = g[g.request_group != 'ALL']
    ok &= close(np.sqrt((parts.n * parts.rmse_log ** 2).sum() / parts.n.sum()), g[g.request_group == 'ALL'].rmse_log.iloc[0])
checks['overall_rmse_is_request_weighted'] = bool(ok)

# 3. reproduction of Member 2 reference results
pc, ref_pc = pd.read_csv(R / 'cv_paired_by_fold.csv'), pd.read_csv(REF / 'paired_comparison.csv')
checks['m2_paired_comparison_match'] = close(pc[[POOLED, SPLIT, 'split_minus_pooled']], ref_pc[[POOLED, SPLIT, 'split_minus_pooled']])

ref_bt = pd.read_csv(REF / 'cv_by_type.csv')
ref_bt = ref_bt[ref_bt.model.isin([POOLED, SPLIT])].sort_values(['model', 'request_group']).reset_index(drop=True)
mine = oo.sort_values(['model', 'request_group']).reset_index(drop=True)
cols = ['n', 'rmse_log', 'mae_log', 'r2_log', 'mae_days', 'medae_days', 'bias_days']
checks['m2_cv_by_type_match'] = close(mine[cols], ref_bt[cols])

ref_tm = pd.read_csv(REF / 'test_metrics.csv')
ref_tm = ref_tm[ref_tm.model.isin([POOLED, SPLIT])].sort_values(['model', 'request_group']).reset_index(drop=True)
checks['m2_test_metrics_match'] = close(tm.sort_values(['model', 'request_group']).reset_index(drop=True)[cols], ref_tm[cols])

cv = pd.read_csv(R / 'cv_folds_member3.csv')
ref_cv = pd.read_csv(REF / 'cv_summary.csv').set_index('model')
checks['m2_cv_summary_match'] = all(close(cv[cv.model == m].rmse_log.mean(), ref_cv.loc[m, 'rmse_log_mean'])
                                    and close(cv[cv.model == m].rmse_log.std(), ref_cv.loc[m, 'rmse_log_std'])
                                    and close(cv[cv.model == m].train_rmse_log.mean(), ref_cv.loc[m, 'train_rmse_log_mean'])
                                    for m in [POOLED, SPLIT])

# optional per-row check against Member 2 package
max_abs = {}
if len(sys.argv) > 1:
    m2 = Path(sys.argv[1])
    for name, mine_f, ref_f in [('oof', oof, m2 / 'results/oof_predictions.csv'), ('test', test, m2 / 'results/test_predictions.csv')]:
        ref = rd(ref_f)
        for mdl, col in [(POOLED, 'pred_pooled_days'), (SPLIT, 'pred_split_days')]:
            r = ref[ref.model == mdl].set_index('sr_number').pred_days.reindex(mine_f.sr_number)
            diff = np.abs(r.to_numpy() - mine_f[col].to_numpy())
            max_abs[f'{name}_{mdl}'] = float(np.nanmax(diff))
            checks[f'm2_rows_{name}_{mdl.replace(" ", "_")}_match'] = bool(r.notna().all() and diff.max() <= 1e-9)

out = {'status': 'PASS' if all(checks.values()) else 'FAIL', 'tolerance': TOL, 'checks': checks,
       'max_abs_day_difference_vs_member2_rows': max_abs or 'not run (Member 2 package path not given)'}
(R / 'verification_member3.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
assert out['status'] == 'PASS'
