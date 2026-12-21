import importlib.util,pathlib,numpy as np,pandas as pd
r=pathlib.Path(__file__).parent;root=r.parent
spec=importlib.util.spec_from_file_location('original',root/'IEEE_15min_PV100_regression_diagnostics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[]
for pv,ids in [(0,(1,1,2)),(10,(7,6,7)),(50,(8,5,6)),(100,(6,4,5))]:
 a=m.load_scenario_loads_csv(root/f'loads_with_pv_assignment({ids[0]}).csv');X=m.aggregate_load_profiles(m.load_wide_profiles_csv(root/f'net_profiles_W({ids[1]}).csv',a),15);Y,_=m.load_transformer_csv(root/f'transformer_phase_power_and_q({ids[2]}).csv');T=m.aggregate_transformer_profiles(Y,15)
 for noise in [0,5,10]:
  for seed in ([0] if not noise else [1,2,3]):
   z=m.add_gaussian_percentage_noise(X,noise,seed*10+1).T;y=m.add_gaussian_percentage_noise(T,noise,seed*10+3);ref=np.linalg.lstsq(z,y,rcond=None)[0].argmax(1)+1
   rows.append(dict(network='IEEE',pv=pv,noise=noise,seed=seed,imbalance=np.linalg.norm(y.sum(1)-z.sum(1))/np.linalg.norm(y.sum(1)),check_accuracy=100*np.mean(ref==a.true_phase.to_numpy(int))))
keys=['network','pv','noise','seed'];d=pd.read_csv(r/'reference_complete.csv').query("network=='IEEE'").merge(pd.read_csv(r/'reference_stability_features.csv')[keys+['stability']],on=keys,validate='many_to_one').merge(pd.DataFrame(rows),on=keys,validate='many_to_one');assert len(d)==168 and not d.duplicated(keys+['method']).any() and np.allclose(d.reference_accuracy,d.check_accuracy)
d=d.drop(columns='check_accuracy');d.to_csv(r/'unified_ieee_pv_noise.csv',index=False)
print(pd.DataFrame(rows).groupby(['pv','noise']).imbalance.agg(['mean','min','max']).mul(100).round(3));print('rows',len(d),'reliable',sum(d.accuracy>=90));p=(d.agreement>=.8363636363636363)&(d.stability>=.7957575757575757);t=d.accuracy>=90
for i in [None,.05,.15]:
 q=p if i is None else p&(d.imbalance<=i);print(i, sum(q&t),sum(q&~t),sum(~q&~t),sum(~q&t))
