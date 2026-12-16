import numpy as np,pandas as pd
from pathlib import Path
root=Path(__file__).parent
p=root/'final_ablation'; train=pd.read_csv(p/'ieee_calibration_654.csv'); test=pd.concat([pd.read_csv(p/f'opendss_validation_{k}.csv').assign(category=k) for k in ['pv_noise','async','missing','ntl','mixed']],ignore_index=True)
cols=['agreement','stability','imbalance']; a,s,i=train[cols].to_numpy().T
assert len(train)==len(test)==654
assert train[cols+['accuracy','overall_accuracy']].notna().all().all() and test[cols+['accuracy','overall_accuracy']].notna().all().all()
av=np.unique(np.r_[0,a,np.nextafter(a.max(),np.inf)]);sv=np.unique(np.r_[0,s,np.nextafter(s.max(),np.inf)]);iv=np.unique(np.r_[-1,i,1.]);order=np.argsort(i);ends=np.searchsorted(i[order],iv,side='right'); rows=[]
for eta in [80,85,90,95]:
 for target in ['accuracy','overall_accuracy']:
  y=train[target].to_numpy()>=eta; P=y.sum();N=(~y).sum();yo=y[order];best=None
  for A in av:
   for S in sv:
    q=((a>=A)&(s>=S))[order];tp=np.r_[0,np.cumsum(q&yo)][ends];fp=np.r_[0,np.cumsum(q&~yo)][ends];score=tp*N-fp*P
    j=np.lexsort((-iv,-tp,fp,-score))[0];key=(score[j],-fp[j],tp[j],-A,-S,iv[j]);
    if best is None or key>best[0]:best=(key,A,S,iv[j])
  _,A,S,I=best
  for network,d in [('IEEE',train),('OpenDSS',test)]:
   y=d[target].to_numpy()>=eta;q=(d.agreement>=A)&(d.stability>=S)&(d.imbalance<=I);tp=sum(q&y);fp=sum(q&~y);tn=sum(~q&~y);fn=sum(~q&y)
   rows.append(dict(eta=eta,target=target,network=network,A=A,S=S,I=I,TP=tp,FP=fp,TN=tn,FN=fn,BA=100*(tp/(tp+fn)+tn/(tn+fp))/2,precision=100*tp/(tp+fp),sensitivity=100*tp/(tp+fn),FAR=100*fp/(fp+tn)))
r=pd.DataFrame(rows);r.to_csv(root/'sensitivity_targets.csv',index=False);print(r.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
