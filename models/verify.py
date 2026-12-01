"""Independently recompute saved metrics from individual predictions."""
from pathlib import Path
import numpy as np,pandas as pd,json
ROOT=Path(__file__).resolve().parent;R=ROOT/'results'
def check():
    s=pd.read_csv(ROOT/'data/splits.csv',dtype={'sr_number':str,'GEOID':str});d=pd.read_csv(ROOT/'data/model_input.csv',dtype={'sr_number':str,'GEOID':str});cv=pd.read_csv(R/'cv_folds.csv');test=pd.read_csv(R/'test_metrics.csv');checks=[]
    for name,file,table,is_cv in [('OOF','oof_predictions.csv',cv,True),('Test','test_predictions.csv',test.query('request_group=="ALL"'),False)]:
        p=pd.read_csv(R/file,dtype={'sr_number':str,'GEOID':str});k=p.merge(d[['sr_number','wait_days']],on='sr_number',validate='many_to_one');assert np.allclose(k.actual_days,k.wait_days)
        expected=set(s.loc[s.split.eq('train' if is_cv else 'test'),'sr_number']);assert all(set(f.sr_number)==expected and f.sr_number.is_unique for _,f in p.groupby('model'))
        for (model,fold),g in p.groupby(['model','fold']):
            y=np.log1p(g.actual_days);h=np.log1p(g.pred_days);e=g.pred_days-g.actual_days;calc={'rmse_log':np.sqrt(np.mean((y-h)**2)),'mae_log':np.mean(abs(y-h)),'r2_log':1-((y-h)**2).sum()/((y-y.mean())**2).sum(),'mae_days':np.mean(abs(e)),'medae_days':np.median(abs(e)),'bias_days':np.mean(e)}
            ref=table.loc[table.model.eq(model)&(table.fold.eq(fold) if is_cv else True)].iloc[0]
            assert all(np.isclose(ref[c],v,atol=1e-10) for c,v in calc.items())
        c=p.query('request_group=="streetlight_city"').pivot(index='sr_number',columns='model',values='pred_days');assert np.array_equal(c['Pooled RF'],c['Type-specific RF'])
        checks.append({'check':name+' metrics independently recomputed; City predictions identical; IDs match split','status':'PASS','prediction_rows':len(p)})
    checks.append({'check':'Input data, IDs, counts, missingness and tract totals checked in prepare_data.py','status':'PASS','prediction_rows':len(d)})
    pd.DataFrame(checks).to_csv(R/'verification.csv',index=False);return pd.DataFrame(checks)
if __name__=='__main__':print(check().to_string(index=False))
