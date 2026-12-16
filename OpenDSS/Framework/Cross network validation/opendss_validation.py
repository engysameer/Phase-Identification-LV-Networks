import importlib.util, pathlib, numpy as np, pandas as pd, warnings
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
root=pathlib.Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('original',root/'IEEE_15min_PV100_regression_diagnostics.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[]; runs=[]
for pv,ids in [(0,(2,2,3))]:
 a=m.load_scenario_loads_csv(root/f'loads_with_pv_assignment({ids[0]}).csv'); P=m.load_wide_profiles_csv(root/f'net_profiles_W({ids[1]}).csv',a); Y,_=m.load_transformer_csv(root/f'transformer_phase_power_and_q({ids[2]}).csv'); truth=a.true_phase.to_numpy(int)-1
 print(pv, a.has_pv.sum(),flush=True)
 for res in [1,15]:
  X=m.aggregate_load_profiles(P,res); T=m.aggregate_transformer_profiles(Y,res)
  for noise in [0,5,10]:
   for seed in ([0] if not noise else range(1,6)):
    x=m.add_gaussian_percentage_noise(X,noise,seed*10+1); y=m.add_gaussian_percentage_noise(T,noise,seed*10+3); z=x.T
    with warnings.catch_warnings(record=True) as w:
     warnings.simplefilter('always',ConvergenceWarning)
     l=m.global_sparse_phase_assignment(x,y,method='lasso',alpha=m.GLOBAL_LASSO_ALPHA,positive=True)[1]
     b=m.global_bayesian_phase_assignment(x,y,lambda_prior=m.GLOBAL_BAYES_LAMBDA_PRIOR,positive=True)[1]
    s=np.linalg.svd(z,compute_uv=False); q=s/s.sum(); lp=l.argmax(1);bp=b.argmax(1)
    rows.append(dict(pv=pv,res=res,noise=noise,seed=seed,condition=np.log10(s[0]/s[-1]),rank=np.exp(-sum(q*np.log(q))),similarity=np.mean(np.abs(np.corrcoef(z.T)[np.triu_indices(len(a),1)])),agreement=np.mean(lp==bp),margin=np.mean(np.sort(l,axis=1)[:,-1]-np.sort(l,axis=1)[:,-2]),residual=np.linalg.norm(y-z@np.eye(3)[lp])/np.linalg.norm(y),accuracy=100*np.mean(lp==truth),warnings=len(w)))

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
tr=pd.read_csv(root/'feasibility/runs.csv'); te=pd.DataFrame(rows)
features=['condition','rank','similarity','agreement','margin','residual']
for name,cols in [('mean',[]),*[(f,[f]) for f in features],('combined',features)]:
 pred=np.full(len(te),tr.accuracy.mean()) if not cols else np.clip(make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(tr[cols],tr.accuracy).predict(te[cols]),0,100)
 te[name+'_prediction']=pred
 print(name,'MAE',np.mean(abs(pred-te.accuracy)),flush=True)
te.to_csv(root/'feasibility/opendss_validation.csv',index=False)
print(te.groupby(['res','noise'])[['accuracy','combined_prediction','agreement_prediction']].mean());print('warnings',te.warnings.sum())
