import Regression_diagnostics_IEEE_15min as m
import numpy as np,pandas as pd,warnings
from pathlib import Path
m.SCENARIO_ROOT='/mnt/data/diag_inputs'
out=Path('/mnt/data'); rows=[]; details=[]; regs=[]
for pv in [10,50,100]:
 a,*raw=m.load_and_prepare_scenario(m.scenario_folder_from_pv(pv)); names=a.load_name.tolist(); t=a.true_phase.to_numpy(int); ix=np.arange(len(t)); clean=m.make_noisy_copy(*raw,0,0); C0,F0=m.build_wavelet_feature_matrix_profiles(clean[0],clean[2]); base={}
 for noise,seed in [(0,0)]+[(n,s) for n in [5,10] for s in range(1,6)]:
  P,Q,F,TQ=m.make_noisy_copy(*raw,noise,seed); key=dict(pv=pv,noise=noise,seed=seed)
  for method,fn in [('Pearson',m.iterative_phase_assignment),('KR',m.iterative_phase_assignment_knowledge_reasoning),('Wavelet',m.wavelet_phase_assignment)]:
   d=fn(P,F,names,t)[0].sort_values('load_index'); pred=d.pred_phase.to_numpy(); ok=pred==t; cols='score' if method=='KR' else 'corr'; scores=d[[f'{cols}_phase{i}' for i in [1,2,3]]].to_numpy(); other=scores.copy();other[ix,t-1]=-np.inf; margin=scores[ix,t-1]-other.max(1); r=dict(**key,method=method,accuracy=100*ok.mean(),margin=margin.mean());
   if noise==0:base[method]=ok.copy()
   r.update(corrected=int((ok&~base[method]).sum()),new_wrong=int((~ok&base[method]).sum()))
   if method=='Wavelet':
    C,G=m.build_wavelet_feature_matrix_profiles(P,F);r.update(detail_perturbation=np.linalg.norm(C-C0)/np.linalg.norm(C0),transformer_perturbation=np.linalg.norm(G-F0)/np.linalg.norm(F0))
   if method in ['Pearson','KR']:
    R=F.copy(); oracle=[]
    for i in np.argsort(-P.mean(1)):
     sc=[m.safe_corr(P[i],R[:,j]) if method=='Pearson' else m.knowledge_reasoning_score(P[i],R[:,j])[0] for j in range(3)];oracle.append(np.argmax(sc)+1==t[i]);R[:,t[i]-1]-=P[i]
    r['oracle_accuracy']=100*np.mean(oracle)
   rows.append(r); d['margin']=margin; details.extend(d.assign(**key,method=method).to_dict('records'))
  pd.DataFrame(rows).to_csv(out/'remaining_summary.csv',index=False);pd.DataFrame(details).to_csv(out/'remaining_customers.csv',index=False)
  print(key,flush=True)
  if pv==100 and noise in [0,10]:
   for method,params in [('Lasso',[.01,1,100,10000]),('ENet',[.0015,1,100,10000])]:
    for p in params:
     with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter('always'); res=m.global_sparse_phase_assignment(P,F,names,t,method='lasso',alpha=p,positive=True) if method=='Lasso' else m.paper_elasticnet_phase_assignment(P,F,names,t,lambda_penalty=p)
     d,B,fit,_,_=res; oth=B.copy();oth[ix,t-1]=-np.inf; regs.append(dict(**key,method=method,parameter=p,accuracy=100*np.mean(d.pred_phase.to_numpy()==t),margin=np.mean(B[ix,t-1]-oth.max(1)),warnings=len(w),r2=np.mean(1-((F-fit)**2).sum(0)/((F-F.mean(0))**2).sum(0))));pd.DataFrame(regs).to_csv(out/'remaining_regression.csv',index=False)
