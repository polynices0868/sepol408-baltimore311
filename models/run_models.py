"""Execute SPEC S2–S6. Run from any folder; outputs are written beside this script."""
import os
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
from common import *
from sklearn.model_selection import GroupKFold
import json,time
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
def frame(d,idx,p,model,fold):
    f=d.iloc[idx][['sr_number','GEOID','request_group','wait_days']].rename(columns={'wait_days':'actual_days'}).copy();f['pred_days']=p;f['model']=model;f['fold']=fold;return f

def bytype(pred):
    rows=[]
    for name,f in pred.groupby('model',sort=False):
        for typ,g in [('ALL',f),*list(f.groupby('request_group'))]:
            rows.append({'model':name,'request_group':typ,'n':len(g),**evaluate(g.actual_days,g.pred_days)})
    return pd.DataFrame(rows)

def main():
    d=load_data(ROOT);tr,te,folds,s=make_splits(d,ROOT);s.to_csv(ROOT/'data/splits.csv',index=False)
    s.assign(request_group=d.request_group).groupby(['split','cv_fold','request_group']).size().rename('n').to_csv(OUT/'fold_counts.csv')
    q=evaluate([0,3],[0,1]);assert np.isclose(q['rmse_log'],np.log(2)/np.sqrt(2)) and q['mae_days']==1 and q['bias_days']==-1
    rows=[];pred=[]
    for k,(a,b) in enumerate(folds):
        start=time.time();res=predict_fold(d,a,b)
        for name,(pa,pb) in res.items():
            rows.append({'model':name,'fold':k,'n_train':len(a),'n_valid':len(b),'train_rmse_log':evaluate(d.wait_days.iloc[a],pa)['rmse_log'],**evaluate(d.wait_days.iloc[b],pb)})
            pred.append(frame(d,b,pb,name,k))
        print('CV fold',k,'seconds',round(time.time()-start,1),flush=True)
    cv=pd.DataFrame(rows);cv.to_csv(OUT/'cv_folds.csv',index=False)
    oo=pd.concat(pred,ignore_index=True);assert all(len(f)==len(tr) and f.sr_number.is_unique for _,f in oo.groupby('model'));oo.to_csv(OUT/'oof_predictions.csv',index=False);bytype(oo).to_csv(OUT/'cv_by_type.csv',index=False)
    metrics=list(evaluate([0,3],[0,1]))+['train_rmse_log'];agg=cv.groupby('model')[metrics].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg=agg.sort_values('rmse_log_mean');agg.to_csv(OUT/'cv_summary.csv')
    pair=cv.pivot(index='fold',columns='model',values='rmse_log')[['Pooled RF','Type-specific RF']];pair['split_minus_pooled']=pair['Type-specific RF']-pair['Pooled RF'];pair.to_csv(OUT/'paired_comparison.csv')
    best=agg.index[0];se=agg.iloc[0].rmse_log_std/np.sqrt(5);threshold=agg.iloc[0].rmse_log_mean+se
    chosen=next(n for n in MODELS if agg.loc[n,'rmse_log_mean']<=threshold)
    sel={'best_cv':best,'best_mean':float(agg.iloc[0].rmse_log_mean),'best_se':float(se),'threshold':float(threshold),'selected':chosen,'rule':'Lowest mean CV log RMSE; select simplest model within one standard error of minimum, using predefined MODELS ordering. Heuristic, not significance test.','test_note':'Previously examined reconstructed test set; not independent blind test.'};(OUT/'selection.json').write_text(json.dumps(sel,indent=2));print(sel,flush=True)
    testnames=list(dict.fromkeys(['Global mean','Type mean','Type median','Pooled RF','Type-specific RF',chosen]));tp=pd.concat([frame(d,te,p,n,-1) for n,(_,p) in predict_fold(d,tr,te,testnames).items()],ignore_index=True)
    assert all(len(f)==len(te) and f.sr_number.is_unique and set(f.sr_number)==set(d.sr_number.iloc[te]) for _,f in tp.groupby('model'));tp.to_csv(OUT/'test_predictions.csv',index=False);bytype(tp).to_csv(OUT/'test_metrics.csv',index=False)
    print('Test complete',flush=True)
    rows=[]
    for k,(aa,bb) in enumerate(GroupKFold(5).split(tr,groups=d.GEOID.iloc[tr])):
        a,b=tr[aa],tr[bb];assert not set(d.GEOID.iloc[a])&set(d.GEOID.iloc[b])
        for n,(_,p) in predict_fold(d,a,b,['Pooled RF','Type-specific RF']).items():rows.append({'model':n,'fold':k,'n_valid':len(b),**evaluate(d.wait_days.iloc[b],p)})
        print('Grouped fold',k,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'group_cv.csv',index=False)
    print(agg.to_string(),flush=True)
if __name__=='__main__':main()
