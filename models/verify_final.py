"""Check shared fold assignments, per-type metrics and sensitivity summaries."""
from pathlib import Path
import pandas as pd,numpy as np,json
from common import load_data,make_splits,FEATURES,CATS,NUMS,evaluate
from verify import check
ROOT=Path(__file__).resolve().parent; R=ROOT/'results'
def final_check():
    d=load_data(ROOT); tr,te,folds,s=make_splits(d,ROOT)
    assert FEATURES==CATS+NUMS and len(FEATURES)==8 and len(CATS)==5
    saved=pd.read_csv(ROOT/'data/splits.csv',dtype={'sr_number':str,'GEOID':str})
    pd.testing.assert_frame_equal(s,saved)
    oo=pd.read_csv(R/'oof_predictions.csv',dtype={'sr_number':str,'GEOID':str})
    p=oo.merge(s[['sr_number','cv_fold','GEOID']],on='sr_number',validate='many_to_one',suffixes=('','_expected'))
    assert (p.fold==p.cv_fold).all() and (p.GEOID==p.GEOID_expected).all()
    test=pd.read_csv(R/'test_predictions.csv',dtype={'sr_number':str,'GEOID':str})
    for pred,file in [(oo,'cv_by_type.csv'),(test,'test_metrics.csv')]:
        tab=pd.read_csv(R/file)
        for (m,t),f in pred.groupby(['model','request_group']):
            row=tab[(tab.model==m)&(tab.request_group==t)].iloc[0]
            assert len(f)==row.n and all(np.isclose(row[c],v,atol=1e-10) for c,v in evaluate(f.actual_days,f.pred_days).items())
    a=pd.read_csv(R/'no_acs_cv_folds.csv'); b=pd.read_csv(R/'no_acs_cv_summary.csv').set_index('model')
    assert len(a)==25 and a.groupby('model').fold.nunique().eq(5).all()
    for c in ['rmse_log','r2_log','mae_days','medae_days']:
        for stat in ['mean','std']:
            assert np.allclose(a.groupby('model')[c].agg(stat).reindex(b.index),b[c+'_'+stat])
    shared=len(set(d.GEOID.iloc[tr])&set(d.GEOID.iloc[te]))
    out={'status':'PASS','input_rows':len(d),'shared_tracts_random_split':shared,'oof_fold_ids_match':True,'per_type_metrics_match':True,'no_acs_aggregate_match':True,'no_acs_fold_evaluations':len(a),'note':'No direct target or preprocessing leakage found in inspected code. Same-year random splits, retrospective ACS, reused test set, and selected closed cases limit interpretation.'}
    (R/'final_checks.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':
    print(check().to_string(index=False));print(final_check())
