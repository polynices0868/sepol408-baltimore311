"""Responsible AI: final-model test errors by tract type (Junzhe's clusters), overall and within request type.
Run: python disparity_by_tract_type.py <member3_dir> <tables/junzhe_tract_clusters.csv>
"""
import sys, numpy as np, pandas as pd
w = pd.read_csv(f'{sys.argv[1]}/results/test_predictions_wide.csv', dtype={'sr_number': str, 'GEOID': str})
c = pd.read_csv(sys.argv[2], dtype={'GEOID': str})
d = w.merge(c, on='GEOID', how='left'); assert d.cluster.notna().all() and len(d) == 3207
d['abs_err'] = (d.pred_pooled_days - d.actual_days).abs(); d['bias'] = d.pred_pooled_days - d.actual_days
d['loge2'] = d.log_err_pooled ** 2
d['missed_long'] = (d.actual_days > 30) & (d.pred_pooled_days < 30)
def summ(g):
    return pd.Series({'test_requests': len(g), 'median_abs_err_days': g.abs_err.median(), 'mean_abs_err_days': g.abs_err.mean(),
                      'mean_bias_days': g.bias.mean(), 'rmse_log': np.sqrt(g.loge2.mean()),
                      'share_actual_over_30d': (g.actual_days > 30).mean()})
allg = d.groupby('cluster').apply(summ, include_groups=False).round(3)
byt = d[d.request_group.isin(['pothole', 'streetlight_bge'])].groupby(['request_group', 'cluster']).apply(summ, include_groups=False).round(3)
allg.to_csv('tables/disparity_error_by_tract_type.csv'); byt.to_csv('tables/disparity_error_by_tract_type_and_request.csv')
pd.set_option('display.width', 220); print(allg); print(byt)
