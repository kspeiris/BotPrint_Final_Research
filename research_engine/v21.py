"""Nested, group-isolated interval-only two-stage evaluation."""
import csv
import hashlib
import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PROCESSED, REPORTS, ROOT
from .fingerprinting import FEATURES, fingerprint

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def write(path,obj):path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')

def sessions():
    meta={m['SessionId']:m for m in read(PROCESSED/'session_metadata.csv')}
    by=defaultdict(list)
    for row in read(PROCESSED/'human_dataset.csv'):by[('Human',row.get('SourceWorksheet',''),row['SessionId'])].append(row)
    for row in read(PROCESSED/'final_bot_dataset.csv'):by[('Bot','',row['SessionId'])].append(row)
    result=[]
    for (label,schema,sid),events in sorted(by.items()):
        values=fingerprint(events)
        if any(x is None for x in values.values()):continue
        m=meta.get(sid,{})
        result.append({'id':sid,'label':label,'schema':schema,'pair':m.get('MatchedPairId') if label=='Bot' else 'human:'+schema+':'+sid,
                       'group':m.get('CoordinationGroupId',''),'condition':m.get('condition',''),
                       'profile':m.get('BehaviourProfile',''),'batch':m.get('RunId',''),'x':np.asarray([values[k] for k in FEATURES],dtype=float)})
    return result

def bot_truth(a,b):return bool(a['group'] and a['group']==b['group'] and a['condition']=='synchronized' and b['condition']=='synchronized')

def candidate_pair_data(items,scaler):
    """Transform every supplied candidate; never inspect labels or experimental IDs."""
    X=np.asarray([r['x'] for r in items]);Z=scaler.transform(X) if len(X) else np.empty((0,len(FEATURES)))
    pairs=list(combinations(range(len(items)),2))
    values=np.asarray([np.abs(Z[i]-Z[j]) for i,j in pairs])
    if not len(pairs):values=np.empty((0,len(FEATURES)))
    return list(items),pairs,values

def pair_data(items,scaler):
    bots=[r for r in items if r['label']=='Bot']
    bots,pairs,values=candidate_pair_data(bots,scaler)
    y=np.asarray([int(bot_truth(bots[i],bots[j])) for i,j in pairs])
    return bots,pairs,values,y

def threshold_from_training(items):
    bots=[r for r in items if r['label']=='Bot']
    X=np.asarray([r['x'] for r in bots]);y=np.asarray([int(r['condition']=='synchronized') for r in bots]);groups=[r['pair'] for r in bots]
    splits=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=41)
    scores=[];labels=[];audit=[]
    for tr,va in splits.split(X,y,groups):
        train=[bots[i] for i in tr];valid=[bots[i] for i in va]
        if set(r['pair'] for r in train)&set(r['pair'] for r in valid):raise AssertionError('inner group leakage')
        scaler=StandardScaler().fit(np.asarray([r['x'] for r in train]))
        _,_,tx,ty=pair_data(train,scaler);_,_,vx,vy=pair_data(valid,scaler)
        model=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=41).fit(tx,ty)
        scores.extend(model.predict_proba(vx)[:,1]);labels.extend(vy)
        audit.append({'train_sessions':len(train),'validation_sessions':len(valid),'train_pairs':len(set(r['pair'] for r in train)),
                      'validation_pairs':len(set(r['pair'] for r in valid)),'scaler_mean':scaler.mean_.tolist()})
    candidates=np.arange(.1,.91,.05)
    chosen=max(candidates,key=lambda t:(f1_score(labels,np.asarray(scores)>=t,zero_division=0),t))
    return float(chosen),audit

def mutual_groups(bots,pairs,scores,threshold,k=3):
    neighbours=defaultdict(list)
    for (i,j),score in zip(pairs,scores):
        if score>=threshold:neighbours[i].append((score,j));neighbours[j].append((score,i))
    top={i:{j for _,j in sorted(v,reverse=True)[:k]} for i,v in neighbours.items()}
    parent=list(range(len(bots)))
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    edges=[]
    for (i,j),score in zip(pairs,scores):
        if score>=threshold and j in top.get(i,set()) and i in top.get(j,set()):
            parent[root(j)]=root(i);edges.append((i,j,float(score)))
    groups=defaultdict(list)
    for i in range(len(bots)):groups[root(i)].append(i)
    return [g for g in groups.values() if len(g)>1],edges

def classification(y,pred,classes):
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    return {'classes':classes,'confusion':confusion_matrix(y,pred,labels=classes).tolist(),
            'per_class':{name:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,name in enumerate(classes)},
            'macro_f1':float(f1_score(y,pred,labels=classes,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred))}

def run():
    REPORTS.mkdir(parents=True,exist_ok=True)
    rows=sessions();bots=[r for r in rows if r['label']=='Bot'];humans=[r for r in rows if r['label']=='Human']
    if len(bots)!=300 or len(set(r['pair'] for r in bots))!=30:raise ValueError('Dataset or pair reconstruction changed')
    X=np.asarray([r['x'] for r in rows]);y=np.asarray([r['label'] for r in rows]);groups=[r['pair'] for r in rows]
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=17)
    output=[];audits=[];latency=[]
    ablations=[]
    for fold,(tr,te) in enumerate(folds.split(X,y,groups),1):
        train=[rows[i] for i in tr];test=[rows[i] for i in te]
        train_ids={r['id'] for r in train};test_ids={r['id'] for r in test}
        if train_ids&test_ids or {r['pair'] for r in train}&{r['pair'] for r in test}:raise AssertionError('outer leakage')
        start=time.perf_counter()
        stage1=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=17))
        stage1.fit(np.asarray([r['x'] for r in train]),[r['label'] for r in train])
        test_prob=stage1.predict_proba(np.asarray([r['x'] for r in test]))
        human_col=list(stage1.classes_).index('Human');human_scores=test_prob[:,human_col]
        for variant,cols in (('click_only',(0,1)),('keyboard_only',(2,3)),('combined',(0,1,2,3))):
            ablation_model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=17))
            ablation_model.fit(np.asarray([r['x'][list(cols)] for r in train]),[r['label'] for r in train])
            ablation_pred=ablation_model.predict(np.asarray([r['x'][list(cols)] for r in test]))
            ablations.append({'fold':fold,'subset':variant,'macro_f1':float(f1_score([r['label'] for r in test],ablation_pred,average='macro',zero_division=0))})
        pred_bot=[r for r,s in zip(test,human_scores) if s<=.2]
        held_bot=[r for r in test if r['label']=='Bot']
        threshold,inner_audit=threshold_from_training(train)
        train_bot=[r for r in train if r['label']=='Bot']
        scaler=StandardScaler().fit(np.asarray([r['x'] for r in train_bot]))
        _,_,tx,ty=pair_data(train_bot,scaler)
        pair_model=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=17).fit(tx,ty)
        _,held_pairs,hx,hy=pair_data(held_bot,scaler)
        held_scores=pair_model.predict_proba(hx)[:,1]
        # Deployment-like candidate scope: every predicted bot is compared; labels never select pairs.
        pred_bots,pred_pairs,px=candidate_pair_data(pred_bot,scaler)
        pred_scores=pair_model.predict_proba(px)[:,1] if len(pred_pairs) else np.asarray([])
        components,edges=mutual_groups(pred_bots,pred_pairs,pred_scores,threshold)
        coord_ids={pred_bots[i]['id'] for group in components for i in group}
        group_purity=[max(Counter(pred_bots[i]['group'] or 'independent' for i in group).values())/len(group) for group in components]
        stage2=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=17,n_jobs=1))
        stage2.fit(np.asarray([r['x'] for r in train_bot]),[r['condition']=='synchronized' for r in train_bot])
        stage2_scores={r['id']:float(s) for r,s in zip(pred_bot,stage2.predict_proba(np.asarray([r['x'] for r in pred_bot]))[:,list(stage2.classes_).index(True)])} if pred_bot else {}
        integrated=[];truth=[]
        for r,hs in zip(test,human_scores):
            actual='Human' if r['label']=='Human' else 'Coordinated Bot' if r['condition']=='synchronized' else 'Individual Bot'
            truth.append(actual)
            if hs>=.8:out='Human'
            elif hs>.2:out='Inconclusive'
            elif r['id'] in coord_ids:out='Coordinated Bot'
            elif stage2_scores.get(r['id'],.5)<=.2:out='Individual Bot'
            else:out='Inconclusive'
            integrated.append(out)
        truth_pair=np.asarray(hy);pred_pair=np.asarray(held_scores)>=threshold
        tp=int(np.sum(pred_pair & (truth_pair==1)));fp=int(np.sum(pred_pair & (truth_pair==0)));fn=int(np.sum(~pred_pair & (truth_pair==1)));tn=int(np.sum(~pred_pair & (truth_pair==0)))
        controlled_index=np.asarray([held_bot[a]['pair']==held_bot[b]['pair'] for a,b in held_pairs])
        controlled_truth=truth_pair[controlled_index];controlled_pred=pred_pair[controlled_index];controlled_scores=held_scores[controlled_index]
        ctp=int(np.sum(controlled_pred & (controlled_truth==1)));cfp=int(np.sum(controlled_pred & (controlled_truth==0)))
        cfn=int(np.sum(~controlled_pred & (controlled_truth==1)));ctn=int(np.sum(~controlled_pred & (controlled_truth==0)))
        baseline=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=17,n_jobs=1))
        baseline.fit(np.asarray([r['x'] for r in train]),['Human' if r['label']=='Human' else 'Coordinated Bot' if r['condition']=='synchronized' else 'Individual Bot' for r in train])
        baseline_pred=baseline.predict(np.asarray([r['x'] for r in test]))
        classes=['Human','Individual Bot','Coordinated Bot','Inconclusive']
        stage1_pred=['Human' if p>=.8 else 'Bot' if p<=.2 else 'Inconclusive' for p in human_scores]
        covered=[i for i,p in enumerate(integrated) if p!='Inconclusive']
        target_metrics=classification(truth,integrated,classes[:3])
        output.append({'fold':fold,'test_sessions':len(test),'test_humans':sum(r['label']=='Human' for r in test),
                       'test_bot_pairs':len({r['pair'] for r in held_bot}),'threshold':threshold,
                       'stage1':classification([r['label'] for r in test],stage1_pred,['Human','Bot','Inconclusive']),
                       'pair_unrestricted':{'comparisons':len(hy),'positives':int(sum(hy)),'tp':tp,'fp':fp,'tn':tn,'fn':fn,
                            'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,
                            'positive_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                            'false_positive_rate':fp/(fp+tn) if fp+tn else None,
                            'pr_auc':float(average_precision_score(hy,held_scores)) if len(set(hy))==2 else None},
                       'pair_controlled':{'comparisons':int(sum(controlled_index)),'positives':int(sum(controlled_truth)),
                            'tp':ctp,'fp':cfp,'tn':ctn,'fn':cfn,'precision':ctp/(ctp+cfp) if ctp+cfp else None,
                            'recall':ctp/(ctp+cfn) if ctp+cfn else None,'positive_f1':2*ctp/(2*ctp+cfp+cfn) if 2*ctp+cfp+cfn else None,
                            'pr_auc':float(average_precision_score(controlled_truth,controlled_scores)) if len(set(controlled_truth))==2 else None},
                       'candidate_edges':len(edges),'candidate_groups':len(components),'candidate_group_sizes':[len(g) for g in components],
                       'candidate_group_purity':group_purity,'candidate_session_coverage':len(coord_ids)/len(test),
                       'integrated':classification(truth,integrated,classes),'target_class_macro_f1_with_abstentions_as_errors':target_metrics['macro_f1'],
                       'covered_macro_f1':classification([truth[i] for i in covered],[integrated[i] for i in covered],classes[:3])['macro_f1'] if covered else None,
                       'prediction_coverage':len(covered)/len(test),'baseline_three_class':classification(truth,baseline_pred,classes[:3]),
                       'abstentions':integrated.count('Inconclusive'),'covered_errors':sum(t!=p for t,p in zip(truth,integrated) if p!='Inconclusive'),
                       'individual_false_coordination_alarms':sum(t=='Individual Bot' and p=='Coordinated Bot' for t,p in zip(truth,integrated))})
        audits.append({'fold':fold,'train_sessions':len(train),'heldout_sessions':len(test),'train_pair_ids_sha256':hashlib.sha256('|'.join(sorted({r['pair'] for r in train})).encode()).hexdigest(),
                       'heldout_pair_ids_sha256':hashlib.sha256('|'.join(sorted({r['pair'] for r in test})).encode()).hexdigest(),
                       'disjoint':True,'stage1_scaler_mean':stage1.named_steps['standardscaler'].mean_.tolist(),
                       'pair_scaler_mean':scaler.mean_.tolist(),'inner':inner_audit})
        latency.append((time.perf_counter()-start)*1000)
    write(REPORTS/'leakage_audit_v2_1.json',{'outer_folds':audits,'normalization':'all scalers fit on respective training fold only','threshold':'selected by inner training folds only'})
    write(REPORTS/'unrestricted_candidate_evaluation_v2_1.json',{'folds':[x['pair_unrestricted'] for x in output],'candidate_scope':'all held-out bot pairs for metrics; all stage-1 predicted bots for integrated candidate generation'})
    write(REPORTS/'controlled_pair_evaluation_v2_1.json',{'folds':[x['pair_controlled'] for x in output],
          'scope':'known matched experimental pairs; deployment candidate generation cannot use this scope'})
    write(REPORTS/'coordination_group_evaluation_v2_1.json',{'folds':[{'fold':x['fold'],'candidate_edges':x['candidate_edges'],'candidate_groups':x['candidate_groups'],'sizes':x['candidate_group_sizes'],'purity':x['candidate_group_purity'],'session_coverage':x['candidate_session_coverage']} for x in output],
          'limitation':'group fragmentation and false merging require further dedicated evaluation'})
    write(REPORTS/'human_bot_evaluation_v2_1.json',{'folds':[x['stage1'] for x in output],'classes':['Human','Bot','Inconclusive']})
    write(REPORTS/'three_class_evaluation_v2_1.json',{'folds':[x['baseline_three_class'] for x in output]})
    write(REPORTS/'integrated_detection_evaluation_v2_1.json',{'folds':[{'fold':x['fold'],'metrics':x['integrated'],'target_class_macro_f1_with_abstentions_as_errors':x['target_class_macro_f1_with_abstentions_as_errors'],'covered_macro_f1':x['covered_macro_f1'],'prediction_coverage':x['prediction_coverage'],'abstentions':x['abstentions'],'covered_errors':x['covered_errors'],'individual_false_coordination_alarms':x['individual_false_coordination_alarms']} for x in output],
          'policy':'Human if stage1 score >=0.8; bot if <=0.2; coordination via mutual-neighbour pair evidence; individual requires session model score <=0.2; otherwise abstain',
          'limitations':['internal matched-pair CV','human participants not independently identified','fixed confidence bounds are conservative policy, not calibrated real-world probabilities']})
    write(REPORTS/'performance_evaluation_v2_1.json',{'outer_fold_end_to_end_ms':latency,'median_ms':statistics.median(latency),'p95_ms':sorted(latency)[int(.95*(len(latency)-1))],
          'software':{'python':platform.python_version()},'note':'offline training and evaluation included; not inference latency'})
    write(REPORTS/'ablation_study_v2_1.json',{'stage1_feature_subsets':ablations,'absolute_synchronization':'disabled due clock uncertainty',
          'sequence_and_relative_timing':'Detection V1 matched-scope ablation retained in coordination_evaluation.json; not promoted as unrestricted V2.1 results'})
    model_dir=ROOT/'models'/'research_v2_1';model_dir.mkdir(parents=True,exist_ok=True)
    full_stage1=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=17)).fit(X,y)
    full_scaler=StandardScaler().fit(np.asarray([r['x'] for r in bots]))
    _,_,full_pair_X,full_pair_y=pair_data(bots,full_scaler)
    full_pair_model=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=17).fit(full_pair_X,full_pair_y)
    full_session_model=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=17,n_jobs=1)).fit(np.asarray([r['x'] for r in bots]),[r['condition']=='synchronized' for r in bots])
    full_threshold,_=threshold_from_training(rows)
    artifact={'stage1':full_stage1,'pair_scaler':full_scaler,'pair_model':full_pair_model,'session_model':full_session_model,'pair_threshold':full_threshold,
              'feature_order':list(FEATURES),'units':['ms']*len(FEATURES),'version':'v2.1-provisional'}
    model_path=model_dir/'integrated_interval.joblib';joblib.dump(artifact,model_path)
    from .inference_v2_1 import infer_batch
    sample=[{'SessionId':'benchmark-'+str(i),**dict(zip(FEATURES,r['x']))} for i,r in enumerate(rows[:20])]
    inference_ms=[]
    for _ in range(12):
        start=time.perf_counter();infer_batch(sample,model_path);inference_ms.append((time.perf_counter()-start)*1000)
    perf=json.loads((REPORTS/'performance_evaluation_v2_1.json').read_text())
    ordered=sorted(inference_ms)
    perf['batch_inference_20_sessions']={'runs':len(ordered),'median_ms':statistics.median(ordered),'p95_ms':ordered[int(.95*(len(ordered)-1))],'max_ms':ordered[-1]}
    perf['artifact_bytes']=model_path.stat().st_size
    perf['hardware']=platform.platform()
    perf['method_note']='Single process; model is loaded from disk on every inference measurement; no deployment network overhead'
    write(REPORTS/'performance_evaluation_v2_1.json',perf)
    write(REPORTS/'final_model_selection_v2_1.json',{'status':'provisional fixed lightweight architecture; not selected against an untouched test set',
          'stage1':'class-weighted logistic regression','pair':'class-weighted logistic regression','session_backstop':'class-weighted random forest',
          'threshold':full_threshold,'model_file_bytes':model_path.stat().st_size,'feature_order':list(FEATURES),
          'limitations':['no independent human test participants','interval-only features','no absolute clock features','fold results were inspected during development']})
    measurement=json.loads((REPORTS/'measurement_verification.json').read_text())
    clock=json.loads((REPORTS/'clock_verification.json').read_text())
    write(REPORTS/'measurement_verification_v2_1.json',{'source_assertions':measurement['source_assertions'],'raw_formula_audit':measurement['raw_formula_audit'],
          'decision':'interval features only; V1 recorded speed rows are not uniformly consistent with source formula','acceleration':'stored V2 excluded'})
    write(REPORTS/'clock_verification_v2_1.json',{'per_run':clock['per_run'],'absolute_synchronization_enabled':False,
          'decision':'checkpoint proximity supports common epoch but does not prove millisecond-level browser/collector clock equivalence'})
    with (REPORTS/'feature_registry_v2_1.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['feature','formula','event_type','unit','minimum_observations','missing_policy','status']);writer.writeheader()
        writer.writerows([{'feature':name,'formula':agg+'(positive '+field+' values)','event_type':event,'unit':'ms','minimum_observations':2,
                           'missing_policy':'missing stays missing; first-event placeholder excluded','status':'implemented'} for field,event in [('ClickIntervalMs','click'),('InterKeyIntervalMs','keypress')] for agg,name in [('mean',field+'_mean'),('median',field+'_median')]])
    write(REPORTS/'feature_coverage_v2_1.json',{'human_interval_eligible_sessions':len(humans),'bot_interval_eligible_sessions':len(bots),
          'human_by_schema':dict(Counter(r['schema'] for r in humans)),'features':list(FEATURES),
          'speed_status':'source unit verified px/ms; historical V1 row-level consistency insufficient for inclusion'})
    with (REPORTS/'model_comparison_v2_1.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['model','task','status']);writer.writeheader();writer.writerows([
            {'model':'Logistic Regression','task':'Stage 1 and pair','status':'executed in grouped nested V2.1 evaluation'},
            {'model':'Random Forest','task':'session backstop and three-class baseline','status':'executed in grouped V2.1 evaluation'},
            {'model':'Majority/Tree/SVM','task':'historical baselines','status':'preserved in V2 reports; not reselected on V2.1 holdout'}])
    (REPORTS/'research_engine_v2_1_summary.md').write_text('# Detection Engine V2.1 internal evaluation\n\n'+json.dumps({'dataset_sessions':len(rows),'human_sessions':len(humans),'bot_sessions':len(bots),'outer_folds':len(output),'folds':output},indent=2)+'\n')
    return {'folds':len(output),'human_sessions':len(humans),'bot_sessions':len(bots),
            'mean_integrated_target_class_macro_f1':statistics.mean(x['target_class_macro_f1_with_abstentions_as_errors'] for x in output),
            'mean_three_class_baseline_macro_f1':statistics.mean(x['baseline_three_class']['macro_f1'] for x in output),
            'mean_prediction_coverage':statistics.mean(x['prediction_coverage'] for x in output),
            'mean_unrestricted_pair_f1':statistics.mean(x['pair_unrestricted']['positive_f1'] or 0 for x in output)}

if __name__=='__main__':print(json.dumps(run(),indent=2))
