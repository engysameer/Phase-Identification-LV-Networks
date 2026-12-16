import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).parent
d=pd.read_csv(p/'ols_pv100_test/ols_reference_audit_updated_solutions.csv'); t=pd.read_csv(p/'final_ablation/ieee_joint_thresholds.csv').query("rule=='optimized ASI'")
rows=[]
for _,r in t.iterrows():
 q=r.target; ref='reference_accuracy' if q=='accuracy' else 'reference_overall'
 for net in ['IEEE','OpenDSS']:
  for low in [True,False]:
   g=d[(d.network==net)&d[ref].notna()&((d[ref]<90)==low)]; y=g[q]>=90
   a=g.agreement>=r.A;s=g.stability>=r.S;i=g.imbalance<=r.I
   for rule,z in [('A',a),('AS',a&s),('AI',a&i),('ASI',a&s&i)]:
    tp=(z&y).sum();fp=(z&~y).sum();tn=(~z&~y).sum();fn=(~z&y).sum();sens=tp/(tp+fn);far=fp/(fp+tn)
    rows.append(dict(network=net,target=q,reference_below_90=low,rule=rule,n=len(g),TP=tp,FP=fp,TN=tn,FN=fn,FAR=100*far,sensitivity=100*sens,precision=100*tp/(tp+fp),BA=50*(sens+1-far)))
out=pd.DataFrame(rows);out.to_csv(p/'ols_conditional_ablation.csv',index=False);print(out.query("network=='OpenDSS' and reference_below_90").round(2).to_string(index=False));print(d.groupby(['network','method']).agreement.agg(['min','max','mean']).to_string())
