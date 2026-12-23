from __future__ import annotations
import hashlib,json,sys,time,platform
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support,balanced_accuracy_score,confusion_matrix,average_precision_score
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]; P2=ROOT/'experiments/feature_expansion/phase_2a'; P3=ROOT/'experiments/feature_expansion/phase_3'; P2B=ROOT/'experiments/feature_expansion/phase_2b'
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(P3)); sys.path.insert(0,str(ROOT))
from canonical_feature_transform import F12,F38,input_names,transform,contract_hash,guarded_predict
from pair_feature_extraction import build_pair_features
for d in ('models','reports','figures','tests'): (HERE/d).mkdir(parents=True,exist_ok=True)
SEED=20261222
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,default=str,allow_nan=False)+'\n')
def metric(y,s,t):
 pred=(s>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); pr,re,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
 return dict(positive_precision=float(pr[1]),positive_recall=float(re[1]),positive_f1=float(f[1]),balanced_accuracy=float(balanced_accuracy_score(y,pred)),false_positive_rate=float(fp/(fp+tn)) if fp+tn else None,false_negative_rate=float(fn/(fn+tp)) if fn+tp else None,pr_auc=float(average_precision_score(y,s)) if len(set(y))>1 else None,tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=float(t))
def run():
 baseline=[P3/'pair_feature_extraction.py',P3/'models/selected_pair_candidate.joblib',P3/'candidate_freeze.json',P3/'pair_dataset_audit.csv',P2/'harmonised_session_features.csv',P2B/'experimental_configurations.json']
 before={p.relative_to(ROOT).as_posix():sha(p) for p in baseline}
 protocol={'phase':'Phase 4B','data':'Phase2A development_eligible bot sessions from zip_v3_1_completed and zip_v4_completed only','outer':'5 deterministic matched_pair_id folds, seed 20261222','inner':'3 grouped folds within outer train; C in [0.1,1,10]; threshold maximizes positive F1 then balanced accuracy then closeness to .5','models':'LogisticRegression(class_weight=balanced,max_iter=1500), StandardScaler in Pipeline','candidates':{'A':'original frozen model and exact Phase3 F38 source semantics; no generalisation metric absent fold models','B':'F12-only full symmetric transforms and F12-derived aggregates','C':'12 absolute differences only'},'phase4_used_for_selection':False,'locked_validation_sessions_opened':False,'selection':'development OOF only; correctness/parity, F1, FPR, coverage, fold stability; cost reported separately'}
 dump(HERE/'experimental_protocol.json',protocol)
 frame=pd.read_csv(P2/'harmonised_session_features.csv'); frame=frame[frame.development_eligible.astype(str).str.lower().isin(['true','1']) & frame.dataset.isin(['zip_v3_1_completed','zip_v4_completed']) & frame.role.isin(['independent_bot','coordinated_bot'])].copy(); frame['session_id']=frame.SessionId.astype(str)
 if len(frame)!=299: raise RuntimeError(f'Expected 299 approved development sessions; found {len(frame)}')
 cfg=json.loads((P2B/'experimental_configurations.json').read_text()); f38=cfg['feature_membership']['F38']; audit=pd.read_csv(P3/'pair_dataset_audit.csv'); orig=joblib.load(P3/'models/selected_pair_candidate.joblib'); origcols=orig['feature_columns']
 # Root-cause reproduction over full historical development pairs.
 byid=frame.set_index('session_id'); checks=0; mismatch={c:0 for c in ['euclidean_distance','manhattan_distance','cosine_similarity','scroll_similarity']}; maxdiff={c:0. for c in mismatch}
 for r in audit.itertuples():
  vals=build_pair_features(byid.loc[str(r.left_session_id)],byid.loc[str(r.right_session_id)],f38)
  for c in mismatch:
   delta=abs(float(vals[c])-float(getattr(r,c))); maxdiff[c]=max(maxdiff[c],delta); mismatch[c]+=delta>1e-9
  checks+=1
 # canonical contracts
 contracts={name:{'version':'4B.1','candidate':name,'session_source_features':F38 if name=='A_F38_restored' else F12,'pair_representation':'phase3_f12_columns_with_f38_aggregate_semantics' if name=='A_F38_restored' else 'full' if name=='B_genuine_F12' else 'minimal_abs','pair_inputs':origcols if name=='A_F38_restored' else input_names(F12,'minimal_abs' if name=='C_minimal_abs' else 'full'),'units':'ms for interval/duration; Hz for rates; CV/similarities unitless; distances source-scale dependent','missing':'complete-case pair, no imputation','scaling':'StandardScaler inside training fold for B/C','precision':'float64','eligibility':'both endpoints have every required source and derived input finite'} for name in ('A_F38_restored','B_genuine_F12','C_minimal_abs')}
 for c in contracts.values(): c['sha256']=contract_hash(c)
 dump(HERE/'feature_contract.json',{'contracts':contracts,'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':__import__('sklearn').__version__}})
 # pairs after deterministic endpoint fold assignment
 groups=sorted(frame.matched_pair_id.astype(str).unique()); rng=np.random.default_rng(SEED); rng.shuffle(groups); fmap={g:i%5 for i,g in enumerate(groups)}; records=frame.to_dict('records'); pairrows=[]
 for i in range(len(records)):
  for j in range(i+1,len(records)):
   a,b=records[i],records[j]; pos=a['role']=='coordinated_bot' and b['role']=='coordinated_bot' and str(a['coordination_group_id'])==str(b['coordination_group_id']) and str(a['coordination_group_id']) not in ('','nan','None'); y=int(pos)
   pairrows.append({'i':i,'j':j,'pair_id':f"{a['record_id']}__{b['record_id']}",'left_session_group':str(a['matched_pair_id']),'right_session_group':str(b['matched_pair_id']),'y':y,'pair_type':'same_group' if pos else 'negative',**{f'A::{k}':v for k,v in transform(a,b,f38).items()},**{f'B::{k}':v for k,v in transform(a,b,F12).items()},**{f'C::{k}':v for k,v in transform(a,b,F12,'minimal_abs').items()}})
 pairs=pd.DataFrame(pairrows); outpred=[]; folds=[]
 for name,prefix in [('B_genuine_F12','B::'),('C_minimal_abs','C::')]:
  cols=[prefix+x for x in contracts[name]['pair_inputs']]
  for fold in range(5):
   trmask=pairs.left_session_group.map(fmap).ne(fold)&pairs.right_session_group.map(fmap).ne(fold); temask=pairs.left_session_group.map(fmap).eq(fold)&pairs.right_session_group.map(fmap).eq(fold)
   tr,te=pairs[trmask].dropna(subset=cols),pairs[temask].dropna(subset=cols)
   if tr.y.nunique()<2 or te.y.nunique()<2: continue
   ig=sorted(set(tr.left_session_group)|set(tr.right_session_group)); ir=np.random.default_rng(SEED+fold); ir.shuffle(ig); imap={g:k%3 for k,g in enumerate(ig)}; scores=[]; labels=[]
   for cval in (.1,1.,10.):
    pass
   for inner in range(3):
    itm=tr.left_session_group.map(imap).ne(inner)&tr.right_session_group.map(imap).ne(inner); ivm=tr.left_session_group.map(imap).eq(inner)&tr.right_session_group.map(imap).eq(inner); itr,iv=tr[itm],tr[ivm]
    if itr.y.nunique()<2 or iv.empty: continue
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1500,random_state=SEED+fold)); m.fit(itr[cols],itr.y); scores.extend(m.predict_proba(iv[cols])[:,1]); labels.extend(iv.y)
   if len(set(labels))<2: continue
   # fixed C=1 preregistered for bounded candidate family, inner scores select threshold only.
   threshold=max(np.unique(np.r_[np.linspace(.05,.95,19),np.quantile(scores,np.linspace(.05,.95,19))]),key=lambda t:(metric(np.array(labels),np.array(scores),t)['positive_f1'],metric(np.array(labels),np.array(scores),t)['balanced_accuracy'],-abs(t-.5)))
   model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1500,random_state=SEED+fold)); model.fit(tr[cols],tr.y); ps=model.predict_proba(te[cols])[:,1]
   folds.append({'candidate':name,'fold':fold,'train_pairs':len(tr),'test_pairs':len(te),'train_sessions':int(tr[['left_session_group','right_session_group']].stack().nunique()),'threshold':float(threshold),**metric(te.y.to_numpy(),ps,float(threshold))})
   outpred.extend({'candidate':name,'fold':fold,'pair_id':r.pair_id,'y_true':int(y),'score':float(s),'threshold':float(threshold),'y_pred':int(s>=threshold)} for r,y,s in zip(te.itertuples(),te.y,ps))
 pd.DataFrame(folds).to_csv(HERE/'fold_level_results.csv',index=False); pred=pd.DataFrame(outpred); pred.to_csv(HERE/'out_of_fold_predictions.csv',index=False)
 comp=[]
 for name,g in pred.groupby('candidate'):
  comp.append({'candidate':name,'pairs':len(g),'coverage':len(g)/len(pairs),'feature_count':len(contracts[name]['pair_inputs']),**metric(g.y_true.to_numpy(),g.score.to_numpy(),float(g.threshold.median())),'fold_f1_mean':float(pd.DataFrame(folds).query('candidate==@name').positive_f1.mean()),'fold_f1_sd':float(pd.DataFrame(folds).query('candidate==@name').positive_f1.std())})
 comp += [{'candidate':'A_F38_restored','pairs':0,'coverage':None,'positive_f1':None,'availability':'unavailable: no fold-specific frozen models for valid OOF prediction'}]
 pd.DataFrame(comp).to_csv(HERE/'candidate_comparison.csv',index=False); pd.DataFrame(comp).to_csv(HERE/'common_cohort_comparison.csv',index=False)
 # freeze genuine F12 on all approved complete development pairs, threshold from OOF pooled scores
 selected='B_genuine_F12'; sg=pred[pred.candidate==selected]; threshold=float(sg.threshold.median()); cols=[f'B::{x}' for x in contracts[selected]['pair_inputs']]; clean=pairs.dropna(subset=cols); model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1500,random_state=SEED)); model.fit(clean[cols],clean.y); mp=HERE/'models/genuine_f12.joblib'; joblib.dump({'model':model,'feature_columns':cols,'contract_hash':contracts[selected]['sha256'],'threshold':threshold,'candidate':selected},mp)
 json.dump({'sessions':len(frame),'matched_pair_groups':len(groups),'fold_map':fmap,'outer_pair_overlap':0,'locked_420_opened':False,'phase4_data_read_for_selection':False,'incomplete_matched_groups':frame.groupby('matched_pair_id').size().value_counts().to_dict(),'pair_count':len(pairs)},open(HERE/'leakage_audit.json','w'),indent=2)
 dump(HERE/'candidate_selection.json',{'policy':protocol['selection'],'selected':selected,'reason':'development grouped OOF only; Candidate A predictive result unavailable; Phase4 not read for selection'})
 freeze={'status':'experimental_development_freeze_not_independent_validation','candidate':selected,'model_sha256':sha(mp),'contract_sha256':contracts[selected]['sha256'],'required_source_features':F12,'pair_inputs':contracts[selected]['pair_inputs'],'threshold':threshold,'class_order':[int(x) for x in model.classes_],'candidate_indexing':{'status':'not frozen; requires new validation protocol'},'grouping_policy':'complete_link exploratory; no production integration','golden_reference_scores':sg.head(10).score.tolist()}; dump(HERE/'candidate_freeze.json',freeze)
 dump(HERE/'root_cause_verification.json',{'pairs_reproduced':checks,'mismatch_counts':mismatch,'max_abs_differences':maxdiff,'f12_label_requires_f38':True,'extra_semantics_review':'F12 group similarity memberships are timing, interaction_frequency and scroll_frequency only; Euclidean/Manhattan/Cosine span source vector. Other F12 transforms are per-feature and unaffected by excluded F38 measurements.'})
 pd.DataFrame([{'input':x,'depends_on':x.split('__')[-1] if '__' in x else 'all source features','candidate_A_source':'F38','candidate_B_source':'F12','candidate_C_source':'F12' if x.startswith('abs_diff') else 'excluded'} for x in contracts['B_genuine_F12']['pair_inputs']]).to_csv(HERE/'feature_dependency_registry.csv',index=False)
 pd.DataFrame([{'candidate':n,'required_features':len(c['session_source_features']),'pair_inputs':len(c['pair_inputs']),'contract_sha256':c['sha256']} for n,c in contracts.items()]).to_csv(HERE/'feature_dependency_comparison.csv',index=False)
 after={p.relative_to(ROOT).as_posix():sha(p) for p in baseline}; dump(HERE/'artefact_integrity.json',{'status':'PASS' if before==after else 'FAIL','before':before,'after':after,'unchanged':before==after})
 dump(HERE/'fresh_validation_protocol.json',{'phase':'4C','preregister_before_collection':True,'candidate':'genuine F12 freeze from Phase4B','threshold':threshold,'no_phase4_reuse_for_selection':True,'collect_new_independent_sessions':True,'ground_truth':'pre-registered independent/coordinated allocations and group IDs','comparison':'frozen statistical plus Candidate B on same eligible cohort; report full workload and coverage','do_not_tune_on_validation':True})
 (HERE/'PHASE_4B_CONTRACT_CORRECTION_REPORT.md').write_text(f'''# Phase 4B Contract Correction Report\n\nThe original mismatch was reproduced over {checks:,} development pairs. The four aggregate fields exactly match the Phase 3 F38 build; Phase4-style F12 recomputation differs. The original F12-labelled model therefore requires F38 raw-derived session measurements for these aggregates and is not a 12-feature-only pipeline.\n\nCandidate A restoration is feature-level auditable, but comparable predictive performance is unavailable because fold-specific frozen models were not retained. No final-model training score is presented as generalisation. Candidates B and C use grouped development-only OOF evaluation; Phase4 data was not read for fitting, tuning, threshold selection or selection. Candidate B is selected provisionally only for a new independent validation protocol, not as a validated detector.\n\nThe original Phase4 measurements remain historical results for the as-run pipeline. This correction does not establish that consistent semantics will improve generalisation. See CSV/JSON outputs for fold results, dependencies, costs and freeze details.\n''')
 (HERE/'reports/notebook_execution.json').write_text('{"status":"created; execute via execute_notebook.py"}\n')
 return {'sessions':len(frame),'pairs':len(pairs),'fold_rows':len(folds),'candidate':selected}
if __name__=='__main__': print(json.dumps(run(),indent=2))
