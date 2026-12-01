"""Sensitivity check: omit ACS unavailable in 2025. Historical random split, not a new blind test."""
import os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT
sys.path.insert(0,str(SOURCE))
from common import load_data,make_splits,evaluate,CATS,PARAMS
d=load_data(SOURCE); tr,te,folds,s=make_splits(d,SOURCE)
y=d.wait_days.to_numpy(); g=d.request_group.to_numpy()
def fit(name,a,b,cols):
    cls={'Ridge':Ridge,'Pooled RF':RandomForestRegressor,'HGB':HistGradientBoostingRegressor}[name]
    m=make_pipeline(OneHotEncoder(handle_unknown='ignore',sparse_output=False),cls(**PARAMS[name]))
    m.fit(d.iloc[a][cols],np.log1p(y[a]))
    return np.expm1(np.maximum(m.predict(d.iloc[b][cols]),0))
rows=[]
for k,(a,b) in enumerate(folds):
    p={n:fit(n,a,b,CATS) for n in ['Ridge','Pooled RF','HGB']}
    split=p['Pooled RF'].copy()
    for t in ['pothole','streetlight_bge']:
        mask=g[b]==t; split[mask]=fit('Pooled RF',a[g[a]==t],b[mask],CATS[1:])
    p['Type-specific RF']=split
    med={t:np.median(y[a[g[a]==t]]) for t in np.unique(g[a])}
    p['Type median']=np.array([med[t] for t in g[b]])
    for name,v in p.items(): rows.append({'model':name,'fold':k,**evaluate(y[b],v)})
    print('Completed fold',k,flush=True)
f=pd.DataFrame(rows); f.to_csv(ROOT/'results/no_acs_cv_folds.csv',index=False)
agg=f.groupby('model')[['rmse_log','r2_log','mae_days','medae_days']].agg(['mean','std']); agg.columns=['_'.join(c) for c in agg.columns]; agg.to_csv(ROOT/'results/no_acs_cv_summary.csv'); print(agg.to_string(),flush=True)
