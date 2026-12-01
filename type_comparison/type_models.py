"""Member 3 — type-specific Random Forest vs pooled Random Forest.

Uses Member 2's shared protocol unchanged (common.py, data/model_input.csv,
data/splits.csv). No hyperparameter tuning: both designs reuse the pooled-RF
parameters in common.PARAMS (300 trees, depth 10, min leaf 5, max_features .5,
seed 42).

Design
- Pooled RF: one forest on all three request types, 8 features.
- Type-specific RF: one forest for potholes and one for BGE streetlights,
  each fitted only on its own training rows, with the constant
  `request_group` column removed (7 features). City streetlights (310 rows,
  ~200 per training fold) reuse the pooled-RF prediction, row for row.
- Both designs are compared on the same 5 training folds and the same
  (previously examined) test set with common.evaluate.

Run from any folder:  python type_models.py
Outputs are written to results/ beside this script.
"""
import os
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
import json
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from common import load_data, make_splits, fit_model, evaluate, FEATURES, PARAMS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

SPLIT_TYPES = ['pothole', 'streetlight_bge']          # modelled separately
SHARED_TYPE = 'streetlight_city'                      # reuses pooled prediction
TYPE_FEATURES = [c for c in FEATURES if c != 'request_group']
TYPES = ['pothole', 'streetlight_bge', 'streetlight_city']
POOLED, SPLIT = 'Pooled RF', 'Type-specific RF'


def to_days(model, X):
    """Model predicts log1p(days); clip at 0 and back-transform with expm1."""
    return np.expm1(np.maximum(model.predict(X), 0))


def fit_predict(d, fit_idx, pred_idx):
    """Fit both designs on fit_idx; return day predictions for fit and pred rows.

    Returns dict: design -> (pred_on_fit_rows, pred_on_pred_rows).
    """
    g = d.request_group.to_numpy()
    rows = np.r_[fit_idx, pred_idx]

    pooled = fit_model(POOLED, d, fit_idx)                      # 8 features
    p_pooled = to_days(pooled, d.iloc[rows][FEATURES])

    p_split = p_pooled.copy()                                   # City keeps pooled
    for t in SPLIT_TYPES:
        sub = fit_idx[g[fit_idx] == t]
        m = fit_model(POOLED, d, sub, TYPE_FEATURES)            # same params, 7 features
        mask = g[rows] == t
        p_split[mask] = to_days(m, d.iloc[rows[mask]][TYPE_FEATURES])

    city = g[rows] == SHARED_TYPE
    assert np.array_equal(p_split[city], p_pooled[city]), 'City predictions must be identical'
    n = len(fit_idx)
    return {POOLED: (p_pooled[:n], p_pooled[n:]), SPLIT: (p_split[:n], p_split[n:])}


def metrics_by_type(frame, pred_col):
    out = []
    for t, f in [('ALL', frame), *[(t, frame[frame.request_group == t]) for t in TYPES]]:
        out.append({'request_group': t, 'n': len(f), **evaluate(f.actual_days, f[pred_col])})
    return out


def wide(d, idx, fold, p_pooled, p_split):
    f = d.iloc[idx][['sr_number', 'GEOID', 'request_group', 'wait_days']].rename(
        columns={'wait_days': 'actual_days'}).reset_index(drop=True)
    f.insert(3, 'fold', fold)
    f['pred_pooled_days'] = p_pooled
    f['pred_split_days'] = p_split
    f['err_pooled_days'] = f.pred_pooled_days - f.actual_days     # negative = under-prediction
    f['err_split_days'] = f.pred_split_days - f.actual_days
    f['abs_err_pooled_days'] = f.err_pooled_days.abs()
    f['abs_err_split_days'] = f.err_split_days.abs()
    f['log_err_pooled'] = np.log1p(f.pred_pooled_days) - np.log1p(f.actual_days)
    f['log_err_split'] = np.log1p(f.pred_split_days) - np.log1p(f.actual_days)
    return f


def main():
    t0 = time.time()
    d = load_data(ROOT)
    tr, te, folds, s = make_splits(d, ROOT)          # asserts identity with reference split
    shared = pd.read_csv(ROOT / 'data/splits.csv', dtype={'sr_number': str, 'GEOID': str})
    pd.testing.assert_frame_equal(s.reset_index(drop=True), shared)   # Member 2's file, unchanged

    # sanity check of the shared evaluation function on a hand example
    q = evaluate([0, 3], [0, 1])
    assert np.isclose(q['rmse_log'], np.log(2) / np.sqrt(2)) and q['mae_days'] == 1 and q['bias_days'] == -1

    fold_rows, type_fold_rows, oof = [], [], []
    for k, (a, b) in enumerate(folds):
        st = time.time()
        res = fit_predict(d, a, b)
        f = wide(d, b, k, res[POOLED][1], res[SPLIT][1])
        oof.append(f)
        for name, col in [(POOLED, 'pred_pooled_days'), (SPLIT, 'pred_split_days')]:
            tr_m = evaluate(d.wait_days.iloc[a], res[name][0])
            for r in metrics_by_type(f, col):
                row = {'model': name, 'fold': k, **r}
                if r['request_group'] == 'ALL':
                    fold_rows.append({**row, 'n_train': len(a), 'train_rmse_log': tr_m['rmse_log']})
                type_fold_rows.append(row)
        print(f'CV fold {k}: {time.time() - st:.1f}s', flush=True)

    cv = pd.DataFrame(fold_rows)
    cv.to_csv(OUT / 'cv_folds_member3.csv', index=False)
    tf = pd.DataFrame(type_fold_rows)
    tf.to_csv(OUT / 'cv_by_type_fold.csv', index=False)

    oof = pd.concat(oof, ignore_index=True)
    assert len(oof) == len(tr) and oof.sr_number.is_unique and set(oof.sr_number) == set(d.sr_number.iloc[tr])
    oof.to_csv(OUT / 'oof_predictions_wide.csv', index=False)

    # paired comparison, overall and by type, fold by fold
    keys = ['rmse_log', 'r2_log', 'mae_days', 'medae_days', 'bias_days']
    paired = []
    for t in ['ALL'] + TYPES:
        x = tf[tf.request_group == t].pivot(index='fold', columns='model', values=keys)
        for k in x.index:
            row = {'request_group': t, 'fold': k, 'n_valid': int(tf[(tf.request_group == t) & (tf.fold == k)].n.iloc[0])}
            for m in keys:
                row[f'{m}_pooled'] = x.loc[k, (m, POOLED)]
                row[f'{m}_split'] = x.loc[k, (m, SPLIT)]
                row[f'{m}_diff'] = x.loc[k, (m, SPLIT)] - x.loc[k, (m, POOLED)]
            paired.append(row)
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / 'cv_paired_by_type_fold.csv', index=False)
    paired[paired.request_group == 'ALL'][['fold', 'rmse_log_pooled', 'rmse_log_split', 'rmse_log_diff']].rename(
        columns={'rmse_log_pooled': POOLED, 'rmse_log_split': SPLIT, 'rmse_log_diff': 'split_minus_pooled'}
    ).to_csv(OUT / 'cv_paired_by_fold.csv', index=False)

    # fold-level summary per type: mean / sample SD of each design and of the paired difference
    summ = []
    for t, g in paired.groupby('request_group', sort=False):
        r = {'request_group': t, 'n_train_rows': int(g.n_valid.sum())}
        for m in keys:
            for suf in ['pooled', 'split', 'diff']:
                r[f'{m}_{suf}_mean'] = g[f'{m}_{suf}'].mean()
                r[f'{m}_{suf}_sd'] = g[f'{m}_{suf}'].std(ddof=1)
        r['folds_split_better_rmse_log'] = int((g.rmse_log_diff < 0).sum())
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / 'cv_summary_by_type_member3.csv', index=False)

    # pooled-OOF metrics (all 12,825 predictions at once), comparable to Member 2 cv_by_type.csv
    pooled_oof = pd.DataFrame([{'model': n, **r} for n, c in [(POOLED, 'pred_pooled_days'), (SPLIT, 'pred_split_days')]
                               for r in metrics_by_type(oof, c)])
    pooled_oof.to_csv(OUT / 'cv_oof_by_type_member3.csv', index=False)

    # selection between the two designs: one-SE rule on fold-mean CV log RMSE (training data only)
    agg = cv.groupby('model').rmse_log.agg(['mean', 'std'])
    best = agg['mean'].idxmin()
    se = agg.loc[best, 'std'] / np.sqrt(len(folds))
    threshold = agg.loc[best, 'mean'] + se
    selected = POOLED if agg.loc[POOLED, 'mean'] <= threshold else SPLIT   # pooled is the simpler design
    sel = {'best_cv': best, 'cv_log_rmse_mean': agg['mean'].to_dict(), 'cv_log_rmse_sd': agg['std'].to_dict(),
           'best_se': float(se), 'threshold': float(threshold),
           'mean_diff_split_minus_pooled': float(agg.loc[SPLIT, 'mean'] - agg.loc[POOLED, 'mean']),
           'selected': selected,
           'rule': 'Training 5-fold CV log RMSE only. Keep the simpler pooled RF if it lies within one standard error '
                   'of the lowest mean. Heuristic, not a significance test. Same rule and order as Member 2.',
           'tuning': 'None. Both designs reuse common.PARAMS["Pooled RF"].'}
    (OUT / 'selection_member3.json').write_text(json.dumps(sel, indent=2))

    # diagnostic test set (already examined earlier by the group; not used for selection)
    res = fit_predict(d, tr, te)
    tp = wide(d, te, -1, res[POOLED][1], res[SPLIT][1])
    assert len(tp) == len(te) and tp.sr_number.is_unique and set(tp.sr_number) == set(d.sr_number.iloc[te])
    tp.to_csv(OUT / 'test_predictions_wide.csv', index=False)
    tm = pd.DataFrame([{'model': n, **r} for n, c in [(POOLED, 'pred_pooled_days'), (SPLIT, 'pred_split_days')]
                       for r in metrics_by_type(tp, c)])
    tm.to_csv(OUT / 'test_metrics_member3.csv', index=False)

    env = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
           'scikit-learn': sklearn.__version__, 'params': PARAMS[POOLED], 'type_features': TYPE_FEATURES,
           'runtime_seconds': round(time.time() - t0, 1)}
    (OUT / 'run_info.json').write_text(json.dumps(env, indent=2))

    pd.set_option('display.width', 160)
    print('\nCV (fold mean / SD), log RMSE:\n', agg.round(4).to_string())
    print('\nSelection:', json.dumps({k: sel[k] for k in ['best_cv', 'mean_diff_split_minus_pooled', 'threshold', 'selected']}))
    print('\nPaired by type (fold means):\n', summ[['request_group', 'rmse_log_pooled_mean', 'rmse_log_split_mean',
          'rmse_log_diff_mean', 'rmse_log_diff_sd', 'folds_split_better_rmse_log', 'mae_days_pooled_mean',
          'mae_days_split_mean']].round(4).to_string(index=False))
    print('\nTest (diagnostic):\n', tm[['model', 'request_group', 'n', 'rmse_log', 'r2_log', 'mae_days', 'medae_days', 'bias_days']].round(4).to_string(index=False))
    print(f'\nDone in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
