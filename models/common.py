"""Shared protocol for Members 2 and 3; no post-closure predictors."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split, KFold
SEED=42
CATS=['request_group','season','weekday','time_of_day','origin']
NUMS=['pct_families_under50k','pct_black_nonhispanic','pct_hispanic']
FEATURES=CATS+NUMS
MODELS=['Global mean','Type mean','Type median','Ridge','Pooled RF','HGB','Type-specific RF']
PARAMS={'Ridge':dict(alpha=100),'Pooled RF':dict(n_estimators=300,max_depth=10,min_samples_leaf=5,max_features=.5,random_state=SEED,n_jobs=3),'HGB':dict(learning_rate=.03,max_depth=6,min_samples_leaf=100,max_iter=300,random_state=SEED)}
def load_data(root):
    d=pd.read_csv(Path(root)/'data/model_input.csv',dtype={'sr_number':str,'GEOID':str})
    assert len(d)==16032 and d.sr_number.is_unique and d.GEOID.nunique()==199
    assert d.GEOID.str.fullmatch(r'\d{11}').all() and d.wait_days.notna().all() and d.wait_days.ge(0).all()
    assert d.request_group.value_counts().to_dict()=={'streetlight_bge':8191,'pothole':7531,'streetlight_city':310}
    d['season']=d.created_month.map({12:'winter',1:'winter',2:'winter',3:'spring',4:'spring',5:'spring',6:'summer',7:'summer',8:'summer',9:'fall',10:'fall',11:'fall'})
    d['time_of_day']=pd.cut(d.created_hour,[-1,5,11,17,23],labels=['night','morning','afternoon','evening']).astype(str)
    d['weekday']=d.created_day_of_week
    d['origin']=d.origin.where(d.origin.isin(['Phone','API']),'Other')
    assert d[CATS].notna().all().all()
    return d

def make_splits(d,root):
    tr,te=train_test_split(np.arange(len(d)),test_size=.2,random_state=SEED)
    fid=np.full(len(d),-1);order=np.full(len(d),-1);order[tr]=np.arange(len(tr));order[te]=np.arange(len(te))
    folds=[]
    for k,(a,b) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(tr)):
        fid[tr[b]]=k;folds.append((tr[a],tr[b]))
    s=pd.DataFrame({'sr_number':d.sr_number,'GEOID':d.GEOID,'split':np.where(fid<0,'test','train'),'cv_fold':fid,'split_order':order,'source_row':np.arange(len(d))})
    ref=pd.read_csv(Path(root)/'data/reference_splits.csv',dtype={'sr_number':str,'GEOID':str})
    pd.testing.assert_frame_equal(s[ref.columns],ref)
    assert len(tr)==12825 and len(te)==3207 and not set(tr)&set(te)
    assert d.iloc[te].request_group.value_counts().to_dict()=={'streetlight_bge':1650,'pothole':1496,'streetlight_city':61}
    assert sorted(np.concatenate([b for a,b in folds]))==sorted(tr)
    return tr,te,folds,s

def fit_model(name,d,idx,cols=FEATURES):
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),[c for c in CATS if c in cols]),('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),NUMS)])
    cls={'Ridge':Ridge,'Pooled RF':RandomForestRegressor,'HGB':HistGradientBoostingRegressor}[name]
    return make_pipeline(pre,cls(**PARAMS[name])).fit(d.iloc[idx][cols],np.log1p(d.wait_days.iloc[idx]))

def evaluate(actual,pred):
    a=np.asarray(actual,dtype=float);p=np.asarray(pred,dtype=float)
    assert np.isfinite(a).all() and np.isfinite(p).all() and (a>=0).all() and (p>=0).all()
    y=np.log1p(a);h=np.log1p(p)
    return {'rmse_log':float(np.sqrt(mean_squared_error(y,h))),'mae_log':mean_absolute_error(y,h),'r2_log':r2_score(y,h),'mae_days':mean_absolute_error(a,p),'medae_days':median_absolute_error(a,p),'bias_days':float(np.mean(p-a))}

def predict_fold(d,a,b,names=MODELS):
    """Return day predictions for fit and validation rows. City branch is identical."""
    both=np.r_[a,b];y=d.wait_days.to_numpy();g=d.request_group.to_numpy();out={}
    for name in names:
        if name=='Global mean':p=np.repeat(np.expm1(np.log1p(y[a]).mean()),len(both))
        elif name in ['Type mean','Type median']:
            values={t:np.expm1(np.log1p(y[a[g[a]==t]]).mean()) if name=='Type mean' else np.median(y[a[g[a]==t]]) for t in np.unique(g[both])};p=np.array([values[t] for t in g[both]])
        elif name=='Type-specific RF':
            if 'Pooled RF' not in out:
                pooled=fit_model('Pooled RF',d,a);p=np.expm1(np.maximum(pooled.predict(d.iloc[both][FEATURES]),0))
            else:p=out['Pooled RF'].copy()
            cols=FEATURES[1:]
            for t in ['pothole','streetlight_bge']:
                sub=a[g[a]==t];mask=g[both]==t;m=fit_model('Pooled RF',d,sub,cols);p[mask]=np.expm1(np.maximum(m.predict(d.iloc[both[mask]][cols]),0))
        else:
            m=fit_model(name,d,a);p=np.expm1(np.maximum(m.predict(d.iloc[both][FEATURES]),0))
        out[name]=p
    if 'Type-specific RF' in out and 'Pooled RF' in out:
        mask=g[both]=='streetlight_city';assert np.array_equal(out['Type-specific RF'][mask],out['Pooled RF'][mask])
    return {n:(p[:len(a)],p[len(a):]) for n,p in out.items()}
