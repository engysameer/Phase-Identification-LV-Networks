import pandas as pd,numpy as np, pathlib,zipfile, tempfile,importlib.util,ast
root=pathlib.Path(__file__).parent;p=root/'final_ablation'; cats=['pv_noise','async','missing','ntl','mixed']; d=pd.concat([pd.read_csv(p/'ieee_calibration_654.csv'),*[pd.read_csv(p/f'opendss_validation_{c}.csv').assign(category=c) for c in cats]],ignore_index=True);d['coverage']=d.coverage.fillna(1)
keys=['network','category','pv','noise','shift','scenario','fraction','seed']; assert (d.groupby(keys,dropna=False).size()==6).all()
spec=importlib.util.spec_from_file_location('original',root/'files/IEEE_15min_PV100_regression_diagnostics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def extract(file,names,ns):
 tree=ast.parse((root/'files'/file).read_text());exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),file,'exec'),ns);return tree
ns={'np':np};extract('IEEE_15min_Missing_NTL_corrected_30seeds.py',['add_missing_intervals_subset_meters','interpolate_1d','interpolate_missing','add_ntl_underreport_subset_meters','add_ntl_no_data_subset_meters'],ns)
mx=dict(np=np,RESAMPLE_MINUTES=15,aggregate_load_profiles=m.aggregate_load_profiles,aggregate_transformer_profiles=m.aggregate_transformer_profiles);tree=extract('Mixed_scenarios_corrected.py',['make_time_shifted_copy','add_gaussian_percentage_noise','add_missing_intervals_subset_meters','add_ntl_underreport_subset_meters','make_mixed_copy','interpolate_1d'],mx)
for n in tree.body:
 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['MIXED_SCENARIOS','NTL_BY_SCENARIO'] for t in n.targets):exec(compile(ast.Module(body=[n],type_ignores=[]),'config','exec'),mx)
with tempfile.TemporaryDirectory() as tmp:
 for f in ['Data needed.zip','Opendss.zip']:zipfile.ZipFile(root/f).extractall(tmp)
 for k,g in d.groupby(keys,dropna=False):
  if g.reference_accuracy.notna().all():continue
  net,cat,pv,noise,shift,scenario,f,seed=k;pv=int(pv);seed=int(seed)
  if net=='IEEE' and pv==0:continue
  path=pathlib.Path(tmp)/('Opendss' if net=='OpenDSS' else 'Data needed')/(f'Opendss {pv}' if net=='OpenDSS' else {10:'IEEE 10PV',50:'IEEE 50V',100:'IEEE 100V'}[pv]);a=m.load_scenario_loads_csv(path/'loads_with_pv_assignment.csv');P=m.load_wide_profiles_csv(path/'net_profiles_W.csv',a);Y,Q=m.load_transformer_csv(path/'transformer_phase_power_and_q.csv');truth=a.true_phase.to_numpy(int)
  if cat=='mixed':
   cfg=next(c for c in mx['MIXED_SCENARIOS'] if c['name']==scenario);c,_,y,*_=mx['make_mixed_copy'](P,P,Y,Q,cfg,seed);obs=~np.isnan(c).all(1);x=np.array([mx['interpolate_1d'](r) for r in c[obs]])
  else:
   P=m.aggregate_load_profiles(P,15);y=m.aggregate_transformer_profiles(Y,15)
   if cat=='missing':
    if scenario=='intermittent':c,_,_=ns['add_missing_intervals_subset_meters'](P,f,.25,2,12,seed);obs=np.ones(len(a),bool);x=ns['interpolate_missing'](c)
    else:obs=np.ones(len(a),bool);obs[np.random.default_rng(seed).permutation(len(a))[:round(f*len(a))]]=False;x=P[obs]
   else:
    c,_,_=ns['add_ntl_underreport_subset_meters'](P,f,.5,seed) if scenario=='underreport' else ns['add_ntl_no_data_subset_meters'](P,f,seed);obs=~np.isnan(c).all(1);x=c[obs]
  z=x.T;ref=np.linalg.lstsq(z,y,rcond=None)[0].argmax(1)+1; rng=np.random.default_rng(2026);scores=[]
  for _ in range(30):
   ix=np.sort(rng.choice(len(z),int(.8*len(z)),replace=False));scores.append(np.mean(np.linalg.lstsq(z[ix],y[ix],rcond=None)[0].argmax(1)+1==ref))
  if not (np.allclose(g.stability,np.mean(scores)) and np.allclose(g.imbalance,np.linalg.norm(y.sum(1)-z.sum(1))/np.linalg.norm(y.sum(1))) and np.allclose(g.coverage,obs.mean())): print('mismatch',k);continue
  d.loc[g.index,'reference_accuracy']=100*np.mean(ref==truth[obs])
d['reference_overall']=d.reference_accuracy*d.coverage
threshold=pd.read_csv(p/'ieee_joint_thresholds.csv').query("rule=='optimized ASI'")
for _,t in threshold.iterrows():
 q=t.target;d[q+'_accept']=(d.agreement>=t.A)&(d.stability>=t.S)&(d.imbalance<=t.I);d[q+'_outcome']=np.select([d[q+'_accept']&(d[q]>=90),d[q+'_accept']&(d[q]<90),~d[q+'_accept']&(d[q]>=90)],['TP','FP','FN'],default='TN')
d.to_csv(root/'ols_reference_audit_solutions.csv',index=False)
valid=d.dropna(subset=['reference_accuracy']); config=valid.drop_duplicates(keys);print('coverage',config.groupby('network').size());print(config.groupby(['network','category']).reference_accuracy.agg(['count','mean','min','max']).round(2));print(valid.groupby(['network','category','method']).accuracy.mean().unstack().round(2));
for q,ref in [('accuracy','reference_accuracy'),('overall_accuracy','reference_overall')]:
 print(q);print(valid.groupby(['network',q+'_outcome'])[ref].agg(['count','mean','min','max']).round(2));print(pd.crosstab([valid.network,valid[q+'_outcome']],valid[ref]>=90))
config.to_csv(root/'ols_reference_audit_configurations.csv',index=False)
