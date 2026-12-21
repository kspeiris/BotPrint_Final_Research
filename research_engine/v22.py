"""Group-isolated comparison of session, original two-stage and hybrid policies."""
import csv
import hashlib
import json
import platform
import statistics
import time
import joblib
from collections import Counter,defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import REPORTS, PROCESSED, ROOT
from .fingerprinting import FEATURES
from .fusion import decide,TARGETS
from .v21 import sessions,pair_data

POLICIES=('original','confirm','hybrid','conservative')

def truth(row):return 'Human' if row['label']=='Human' else 'Coordinated Bot' if row['condition']=='synchronized' else 'Individual Bot'

def fit_components(rows):
    X=np.asarray([r['x'] for r in rows]);y=[r['label'] for r in rows]
    stage1=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=22)).fit(X,y)
    three=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=22,n_jobs=1)).fit(X,[truth(r) for r in rows])
    bots=[r for r in rows if r['label']=='Bot'];bx=np.asarray([r['x'] for r in bots])
    scaler=StandardScaler().fit(bx);_,_,px,py=pair_data(bots,scaler)
    pair=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=22).fit(px,py)
    session=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=22,n_jobs=1)).fit(bx,[r['condition']=='synchronized' for r in bots])
    return stage1,three,scaler,pair,session

def scores(rows,stage1,session):
    X=np.asarray([r['x'] for r in rows]);h=stage1.predict_proba(X)[:,list(stage1.classes_).index('Human')]
    s=session.predict_proba(X);individual=s[:,list(session.classes_).index(False)];coord=s[:,list(session.classes_).index(True)]
    return h,np.column_stack((individual,coord))

def metric(actual,pred,labels=TARGETS):
    labels=tuple(labels)
    p,r,f,s=precision_recall_fscore_support(actual,pred,labels=labels,zero_division=0)
    covered=[i for i,x in enumerate(pred) if x!='Inconclusive']
    return {'labels':list(labels),'confusion_matrix':confusion_matrix(actual,pred,labels=(*labels,'Inconclusive')).tolist(),
            'per_class':{c:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,c in enumerate(labels)},
            'macro_f1':float(f1_score(actual,pred,labels=labels,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(actual,pred,)),
            'coverage':len(covered)/len(pred),
            'selective_error':sum(actual[i]!=pred[i] for i in covered)/len(covered) if covered else None,
            'false_coordination_alarms':sum(a=='Individual Bot' and b=='Coordinated Bot' for a,b in zip(actual,pred)),
            'individual_support':sum(a=='Individual Bot' for a in actual)}

def parameter_grid():
    for policy in POLICIES:
        for h in (.7,.8):
            for p in (.5,.7):
                for k in (2,3):
                    yield {'policy':policy,'human_threshold':h,'pair_threshold':p,'k':k,'weight':.5}

def select_policy(train):
    X=np.asarray([r['x'] for r in train]);y=[r['label'] for r in train];groups=[r['pair'] for r in train]
    split=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=22)
    partitions=[];audit=[]
    for tr,va in split.split(X,y,groups):
        inner_train=[train[i] for i in tr];inner_valid=[train[i] for i in va]
        if {r['pair'] for r in inner_train}&{r['pair'] for r in inner_valid}:raise AssertionError('inner leakage')
        fitted=fit_components(inner_train);h,s=scores(inner_valid,fitted[0],fitted[4])
        partitions.append((inner_valid,h,s,fitted[2],fitted[3]))
        audit.append({'train_sessions':len(inner_train),'validation_sessions':len(inner_valid),'pair_disjoint':True,
                      'pair_scaler_training_mean':fitted[2].mean_.tolist()})
    ranking=[]
    for params in parameter_grid():
        values=[]
        for rows,h,s,scaler,pair in partitions:
            pred,_=decide(rows,h,s,scaler,pair,**params)
            m=metric([truth(r) for r in rows],[r['outcome'] for r in pred])
            alarm_rate=m['false_coordination_alarms']/m['individual_support'] if m['individual_support'] else 0
            values.append(m['macro_f1']-.15*alarm_rate+.02*m['coverage'])
        ranking.append((statistics.mean(values),params))
    ranking.sort(key=lambda x:(x[0],-x[1]['pair_threshold']),reverse=True)
    return ranking[0][1],audit,[{'score':float(score),**params} for score,params in ranking[:5]]

def run():
    REPORTS.mkdir(parents=True,exist_ok=True)
    all_rows=sessions();X=np.asarray([r['x'] for r in all_rows]);y=[r['label'] for r in all_rows];groups=[r['pair'] for r in all_rows]
    if len(all_rows)!=328:raise ValueError('Dataset eligibility changed; investigate before comparison')
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=17)
    out=[];audits=[];timings=[];errors=defaultdict(Counter);pool=defaultdict(list)
    for fold,(tr,te) in enumerate(outer.split(X,y,groups),1):
        train=[all_rows[i] for i in tr];test=[all_rows[i] for i in te]
        if {r['pair'] for r in train}&{r['pair'] for r in test}:raise AssertionError('outer leakage')
        start=time.perf_counter()
        params,inner_audit,top=select_policy(train)
        stage1,three,scaler,pair,session=fit_components(train)
        h,s=scores(test,stage1,session)
        actual=[truth(r) for r in test]
        baseline=list(three.predict(np.asarray([r['x'] for r in test])))
        predictions={'session_baseline':baseline};evidence={}
        for policy in POLICIES:
            config={**params,'policy':policy}
            values,details=decide(test,h,s,scaler,pair,**config)
            predictions[policy]=[v['outcome'] for v in values];evidence[policy]=(values,details)
        candidate_values=evidence['confirm'][0]
        true_groups=defaultdict(set);pred_groups=defaultdict(set)
        for idx,r in enumerate(test):
            if r['group']:true_groups[r['group']].add(idx)
            gid=candidate_values[idx]['candidate_group_id']
            if gid:pred_groups[gid].add(idx)
        group_tp=group_fp=group_fn=0
        for i in range(len(test)):
            for j in range(i+1,len(test)):
                actual_same=bool(test[i]['group'] and test[i]['group']==test[j]['group'])
                predicted_same=bool(candidate_values[i]['candidate_group_id'] and candidate_values[i]['candidate_group_id']==candidate_values[j]['candidate_group_id'])
                group_tp+=actual_same and predicted_same;group_fp+=predicted_same and not actual_same;group_fn+=actual_same and not predicted_same
        group_quality={'pair_precision':group_tp/(group_tp+group_fp) if group_tp+group_fp else None,
                       'pair_recall':group_tp/(group_tp+group_fn) if group_tp+group_fn else None,
                       'false_merging_pairs':group_fp,'fragmented_true_groups':sum(len({candidate_values[i]['candidate_group_id'] for i in members})>1 for members in true_groups.values()),
                       'independent_candidate_alarms':sum(r['condition']=='concurrent_control' and candidate_values[i]['candidate_group_member'] for i,r in enumerate(test)),
                       'candidate_group_purity':[max(Counter(test[i]['group'] or 'independent' for i in members).values())/len(members) for members in pred_groups.values()]}
        for i,r in enumerate(test):
            if actual[i]=='Individual Bot' and predictions['original'][i]=='Coordinated Bot':
                key=(r['profile'] or 'unknown',r['batch'] or 'unknown')
                errors[key]['original_false_coordination']+=1
                ev=evidence['original'][0][i]
                if ev['individual_score']>=.8:errors[key]['override_strong_individual_score']+=1
                pool['false_alarm_pair_max'].append(ev['max_pair_score'])
            if actual[i]=='Individual Bot':errors[(r['profile'] or 'unknown',r['batch'] or 'unknown')]['individual_support']+=1
        out.append({'fold':fold,'train_sessions':len(train),'test_sessions':len(test),'selected_policy':params,'top_inner_policies':top,
                    'metrics':{name:metric(actual,pred) for name,pred in predictions.items()},
                    'pooled_actual':actual,'pooled_predictions':predictions,
                    'candidate_details':{name:details for name,(_,details) in evidence.items()},'group_quality':group_quality})
        audits.append({'fold':fold,'outer_pair_disjoint':True,'inner':inner_audit,'selected_on':'inner validation only','scaler_training_mean':scaler.mean_.tolist()})
        timings.append((time.perf_counter()-start)*1000)
    pooled_actual=[x for f in out for x in f['pooled_actual']]
    architecture={name:metric(pooled_actual,[x for f in out for x in f['pooled_predictions'][name]]) for name in ('session_baseline',*POLICIES)}
    ranking=sorted(architecture.items(),key=lambda x:(x[1]['macro_f1'],-x[1]['false_coordination_alarms']),reverse=True)
    selected=ranking[0][0]
    full_stage1,full_three,full_scaler,full_pair,full_session=fit_components(all_rows)
    full_params,_,_=select_policy(all_rows)
    artifact={'stage1':full_stage1,'session_primary':full_three,'pair_scaler':full_scaler,'pair_model':full_pair,'session_model':full_session,
              'policy':full_params,'feature_order':list(FEATURES),'units':['ms']*len(FEATURES),'version':'v2.2-internal','primary_architecture':selected}
    model_dir=ROOT/'models/research_v2_2';model_dir.mkdir(parents=True,exist_ok=True)
    model_path=model_dir/'session_primary_with_evidence.joblib';joblib.dump(artifact,model_path)
    from .inference_v2_2 import infer_batch
    benchmarks={}
    for size in (5,20,50):
        sample=[{'SessionId':'benchmark-'+str(i),**dict(zip(FEATURES,r['x']))} for i,r in enumerate(all_rows[:size])]
        for mode,source in (('warm',artifact),('cold',model_path)):
            measurements=[]
            for _ in range(8):
                tick=time.perf_counter();infer_batch(sample,source);measurements.append((time.perf_counter()-tick)*1000)
            ordered=sorted(measurements)
            benchmarks[str(size)+'_sessions_'+mode]={'runs':len(ordered),'median_ms':statistics.median(ordered),
                'p95_ms':ordered[int(.95*(len(ordered)-1))],'max_ms':ordered[-1]}
    clean_folds=[{k:v for k,v in f.items() if k not in ('pooled_actual','pooled_predictions')} for f in out]
    def dump(name,data):(REPORTS/name).write_text(json.dumps(data,indent=2,default=str,allow_nan=False)+'\n')
    dump('leakage_audit_v2_2.json',{'folds':audits})
    dump('hybrid_evaluation_v2_2.json',{'folds':clean_folds,'pooled_architectures':architecture,'caveat':'repeatedly inspected internal folds; no independent external test'})
    batch_names={name:'Batch-'+str(i+1).zfill(2) for i,name in enumerate(sorted({k[1] for k in errors}))}
    dump('error_analysis_v2_2.json',{'by_profile_and_batch':[{'profile':k[0],'batch':batch_names[k[1]],**v} for k,v in sorted(errors.items())],
         'original_false_alarm_pair_max_summary':{'n':len(pool['false_alarm_pair_max']),'mean':statistics.mean(x for x in pool['false_alarm_pair_max'] if x is not None) if any(x is not None for x in pool['false_alarm_pair_max']) else None},
         'pooled_original_false_coordination_alarms':architecture['original']['false_coordination_alarms']})
    dump('threshold_analysis_v2_2.json',{'folds':[{'fold':f['fold'],'selected':f['selected_policy'],'top_inner':f['top_inner_policies']} for f in out],
         'objective':'inner macro-F1 minus 0.15 × individual false-coordination rate plus 0.02 × coverage'})
    dump('coordination_group_evaluation_v2_2.json',{'folds':[{'fold':f['fold'],'candidate_details':f['candidate_details'],'quality':f['group_quality']} for f in out],
         'limitation':'mutual-neighbour grouping evaluated; complete-linkage not executed'})
    dump('performance_evaluation_v2_2.json',{'outer_fold_training_and_evaluation_ms':timings,'median_ms':statistics.median(timings),
         'p95_ms':sorted(timings)[int(.95*(len(timings)-1))],'inference_benchmarks':benchmarks,'model_file_bytes':model_path.stat().st_size,
         'hardware':platform.platform(),'note':'single-process repeated measurements; warm excludes artifact load, cold includes it; no network overhead'})
    dump('final_model_selection_v2_2.json',{'internal_best_architecture':selected,'ranking':[{'architecture':n,'macro_f1':m['macro_f1'],'false_coordination_alarms':m['false_coordination_alarms']} for n,m in ranking],
         'selection_status':'provisional internal comparison; all-data artifact fitted after grouped evaluation; no independent untouched test',
         'artifact_bytes':model_path.stat().st_size,'feature_order':list(FEATURES),'supporting_policy':full_params})
    with (REPORTS/'architecture_comparison_v2_2.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=['architecture','macro_f1','balanced_accuracy','coverage','selective_error','false_coordination_alarms'])
        writer.writeheader();writer.writerows([{'architecture':name,**{k:m[k] for k in ('macro_f1','balanced_accuracy','coverage','selective_error','false_coordination_alarms')}} for name,m in architecture.items()])
    with (REPORTS/'feature_registry_v2_2.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=['feature','source','unit','status']);writer.writeheader()
        writer.writerows([{'feature':f,'source':'click or keypress interval observations','unit':'ms','status':'implemented'} for f in FEATURES]+[
            {'feature':'pair_absolute_scaled_difference','source':'four interval features; scaler fitted on training bots','unit':'standardized absolute difference','status':'implemented'},
            {'feature':'absolute_synchronization','source':'browser timestamps','unit':'ms','status':'disabled: cross-host clock validation incomplete'}])
    dump('ablation_study_v2_2.json',{'architectures':{n:{'macro_f1':m['macro_f1'],'false_coordination_alarms':m['false_coordination_alarms']} for n,m in architecture.items()},
         'sequence_and_timing_features':'not added to V2.2 pair model; V1 matched-scope ablation retained separately'})
    bot_rows=[r for r in all_rows if r['label']=='Bot']
    batch_results=[]
    for index,batch in enumerate(sorted({r['batch'] for r in bot_rows}),1):
        train=[r for r in bot_rows if r['batch']!=batch];test=[r for r in bot_rows if r['batch']==batch]
        estimator=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=22,n_jobs=1))
        estimator.fit(np.asarray([r['x'] for r in train]),[truth(r) for r in train])
        result=metric([truth(r) for r in test],list(estimator.predict(np.asarray([r['x'] for r in test]))),labels=('Individual Bot','Coordinated Bot'))
        batch_results.append({'batch':'Batch-'+str(index).zfill(2),'train_sessions':len(train),'test_sessions':len(test),
                              'macro_f1':result['macro_f1'],'labels':result['labels'],'confusion_matrix':result['confusion_matrix'],
                              'false_coordination_alarms':result['false_coordination_alarms']})
    dump('leave_batch_out_evaluation_v2_2_corrected.json',{'task':'bot individual versus coordinated, session-level RF','metric_correction':'Binary macro-F1 uses only Individual Bot and Coordinated Bot labels; the historical report used shared three-class labels.','folds':batch_results,
          'mean_macro_f1':statistics.mean(r['macro_f1'] for r in batch_results),
          'limitation':'Human cross-environment leave-batch-out cannot be established from these bot-only batches'})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=REPORTS/'figures';figures.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,name in zip(axes,('session_baseline','confirm')):
        data=architecture[name]['confusion_matrix'];picture=ax.imshow(data,cmap='Blues')
        ax.set(title=name.replace('_',' ').title(),xlabel='Predicted',ylabel='Actual')
        for i,row in enumerate(data):
            for j,value in enumerate(row):ax.text(j,i,str(value),ha='center',va='center',color='black')
    fig.tight_layout();fig.savefig(figures/'v2_2_confusion_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for name,m in architecture.items():ax.scatter(m['coverage'],m['selective_error'] or 0,label=name)
    ax.set(xlabel='Prediction coverage',ylabel='Selective error rate',title='V2.2 coverage and error')
    ax.legend(fontsize=7);fig.tight_layout();fig.savefig(figures/'v2_2_coverage_error.png',dpi=150);plt.close(fig)
    (REPORTS/'research_engine_v2_2_summary.md').write_text('# V2.2 hybrid internal comparison\n\n'+json.dumps({'selected':selected,'architectures':architecture},indent=2)+'\n')
    return {'selected_internal':selected,'architectures':{n:{'macro_f1':m['macro_f1'],'false_coordination_alarms':m['false_coordination_alarms']} for n,m in architecture.items()}}

if __name__=='__main__':print(json.dumps(run(),indent=2))
