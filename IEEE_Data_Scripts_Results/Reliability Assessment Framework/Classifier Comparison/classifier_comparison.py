from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.base import clone
p=Path(__file__).parent
tr=pd.read_csv(p/'final_recalibration/ieee_calibration_654.csv'); te=pd.read_csv(p/'final_validation/solutions.csv'); th=pd.read_csv(p/'final_recalibration/ieee_joint_thresholds.csv')
keys=['category','pv','noise','seed','shift','scenario','fraction','missing_fraction']; features=['agreement','stability','imbalance']
for d in [tr,te]:
 g=d.groupby(keys,dropna=False); assert len(d)==654 and len(g)==109 and (g.size()==6).all() and (g.method.nunique()==6).all(); assert (g[['stability','imbalance']].nunique()==1).all().all(); assert d[features+['accuracy','overall_accuracy']].notna().all().all()
X=tr[features]; Z=te[features]; groups=tr.groupby(keys,dropna=False).ngroup(); results=[]; tuning=[]; preds=[]
def metrics(y,pred):
 tn,fp,fn,tp=np.bincount(2*np.asarray(y,dtype=int)+np.asarray(pred,dtype=int),minlength=4); return dict(TP=tp,FP=fp,TN=tn,FN=fn,BA=(tp/(tp+fn)+tn/(tn+fp))/2,precision=tp/(tp+fp) if tp+fp else 0,sensitivity=tp/(tp+fn),FAR=fp/(fp+tn),accuracy=(tp+tn)/len(y))
models={'Logistic Regression':[(str(c),make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=2026))) for c in [.01,.1,1,10,100]],'Decision Tree':[(f'depth={d},leaf={l}',DecisionTreeClassifier(max_depth=d,min_samples_leaf=l,random_state=2026)) for d in [2,3,5,None] for l in [3,10,20]],'Random Forest':[(f'depth={d},leaf={l}',RandomForestClassifier(n_estimators=100,max_depth=d,min_samples_leaf=l,random_state=2026,n_jobs=2)) for d in [3,6,None] for l in [3,10]]}
for target in ['accuracy','overall_accuracy']:
 y=(tr[target]>=90).astype(int); z=(te[target]>=90).astype(int); folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(X,y,groups)); assert all(len(set(groups.iloc[a])&set(groups.iloc[b]))==0 for a,b in folds)
 t=th[(th.target==target)&(th.rule=='optimized ASI')].iloc[0]; rule=lambda d: (d.agreement>=t.A)&(d.stability>=t.S)&(d.imbalance<=t.I)
 for split,d,truth in [('IEEE',tr,y),('OpenDSS',te,z)]:
  pred=rule(d); results.append(dict(target=target,model='ASI',split=split,**metrics(truth,pred)))
 for name,candidates in models.items():
  best=None
  for setting,model in candidates:
   prob=cross_val_predict(model,X,y,cv=folds,method='predict_proba')[:,1]
   for cut in np.unique(np.r_[0,prob,np.nextafter(prob.max(),np.inf)]):
    m=metrics(y,prob>=cut); key=(m['BA'],-m['FP'],m['TP'],-abs(cut-.5))
    if best is None or key>best[0]: best=(key,setting,model,cut,m)
  _,setting,model,cut,m=best; tuning.append(dict(target=target,model=name,setting=setting,cutoff=cut,**m)); fitted=clone(model).fit(X,y)
  for split,data,truth in [('IEEE',X,y),('OpenDSS',Z,z)]:
   prob=fitted.predict_proba(data)[:,1]; pred=prob>=cut; results.append(dict(target=target,model=name,split=split,**metrics(truth,pred)))
   if split=='OpenDSS': preds.extend(dict(target=target,model=name,row=j,truth=int(v),probability=q,prediction=int(r)) for j,(v,q,r) in enumerate(zip(truth,prob,pred)))
pd.DataFrame(results).to_csv(p/'classifier_comparison_results.csv',index=False); pd.DataFrame(tuning).to_csv(p/'classifier_comparison_tuning.csv',index=False); pd.DataFrame(preds).to_csv(p/'classifier_comparison_predictions.csv',index=False)
print(pd.DataFrame(results).to_string(index=False)); print(pd.DataFrame(tuning).to_string(index=False))
