from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
cv=pd.read_csv(ROOT/'results/cv_summary.csv').set_index('model').loc[['Global mean','Type mean','Type median','Ridge','HGB','Pooled RF','Type-specific RF']]
fig,ax=plt.subplots(figsize=(9,4.8)); ax.errorbar(cv.rmse_log_mean,range(len(cv)),xerr=cv.rmse_log_std,fmt='o',capsize=4);ax.set_yticks(range(len(cv)),cv.index);ax.invert_yaxis();ax.set_xlabel('5-fold CV log RMSE (mean ± sample SD)');ax.set_title('Splitting by service type yields negligible improvement');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(ROOT/'figures/model_comparison.png',dpi=180);plt.close(fig)
t=pd.read_csv(ROOT/'results/test_metrics.csv').query('model == "Pooled RF" and request_group != "ALL"').set_index('request_group').loc[['pothole','streetlight_bge','streetlight_city']];t.index=['Potholes','BGE streetlights','City streetlights'];fig,ax=plt.subplots(figsize=(9,4.8));t[['mae_days','medae_days']].rename(columns={'mae_days':'Mean absolute error','medae_days':'Median absolute error'}).plot.bar(ax=ax,rot=0);ax.set_ylabel('Absolute error (days)');ax.set_title('BGE requests are especially difficult to predict');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(ROOT/'figures/day_errors.png',dpi=180);plt.close(fig)
