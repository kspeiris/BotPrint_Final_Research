"""Controlled, local supervised baselines using verified interval measurements."""
import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, average_precision_score)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from .config import PROCESSED, REPORTS, ROOT, FEATURES as FEATURE_DIR
from .fingerprinting import FEATURES, fingerprint

MODEL_DIR=ROOT/'models'/'research_v2'

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def save(path,obj):path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')

def models():
    return {'majority':DummyClassifier(strategy='most_frequent'),
            'logistic':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=7),
            'tree':DecisionTreeClassifier(max_depth=4,class_weight='balanced',random_state=7),
            'forest':RandomForestClassifier(n_estimators=100,max_depth=6,class_weight='balanced',random_state=7,n_jobs=1),
            'svm':SVC(probability=True,class_weight='balanced',random_state=7)}

def pipeline(estimator):return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),estimator)

def metrics(y,pred,classes,prob=None):
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=classes,zero_division=0)
    result={'classes':list(classes),'confusion_matrix':confusion_matrix(y,pred,labels=classes).tolist(),
            'per_class':{str(c):{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'support':int(support[i])} for i,c in enumerate(classes)},
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred))}
    if prob is not None and len(classes)==2 and len(set(y))==2:
        positive=classes[1];truth=np.asarray(y)==positive
        result['roc_auc']=float(roc_auc_score(truth,prob))
        result['pr_auc']=float(average_precision_score(truth,prob))
    return result

def evaluate(X,y,groups=None,folds=5):
    classes=sorted(set(y));X=np.asarray(X,dtype=float);y=np.asarray(y)
    cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=7) if groups is not None else StratifiedKFold(n_splits=folds,shuffle=True,random_state=7)
    splits=list(cv.split(X,y,groups)) if groups is not None else list(cv.split(X,y))
    result={}
    for name,estimator in models().items():
        fold=[]
        for train,test in splits:
            model=pipeline(clone(estimator));model.fit(X[train],y[train]);pred=model.predict(X[test])
            prob=None
            if len(classes)==2 and hasattr(model,'predict_proba'):
                prob=model.predict_proba(X[test])[:,list(model.classes_).index(classes[1])]
            fold.append(metrics(y[test],pred,classes,prob))
        result[name]={'folds':fold,'mean_macro_f1':float(np.mean([x['macro_f1'] for x in fold])),
                      'sd_macro_f1':float(np.std([x['macro_f1'] for x in fold],ddof=1))}
    return result

def run():
    MODEL_DIR.mkdir(parents=True,exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    human=read(PROCESSED/'human_dataset.csv');bot=read(PROCESSED/'final_bot_dataset.csv');metadata=read(PROCESSED/'session_metadata.csv')
    by=defaultdict(list)
    for r in human:by[('human',r.get('SourceWorksheet',''),r['SessionId'])].append(r)
    for r in bot:by[('bot','',r['SessionId'])].append(r)
    labels={m['SessionId']:m for m in metadata}
    rows=[]
    for (kind,sheet,sid),events in sorted(by.items()):
        f=fingerprint(events)
        if any(v is None for v in f.values()):continue
        rows.append({'kind':kind,'SessionId':sid,'SourceWorksheet':sheet,'features':[f[k] for k in FEATURES],
                     'BotType':labels.get(sid,{}).get('BotType'),
                     'MatchedPairId':labels.get(sid,{}).get('MatchedPairId')})
    h=[r for r in rows if r['kind']=='human'];b=[r for r in rows if r['kind']=='bot']
    if len(b)!=300 or len(h)<10:raise ValueError('Feature eligibility or bot reconstruction changed; inspect source')
    X=[r['features'] for r in h+b];y=['Human']*len(h)+['Bot']*len(b)
    all_groups=['human:'+r['SourceWorksheet']+':'+r['SessionId'] for r in h]+[r['MatchedPairId'] for r in b]
    human_eval=evaluate(X,y,groups=all_groups)
    save(REPORTS/'human_bot_ml_evaluation.json',{'sample_counts':dict(Counter(y)),'features':list(FEATURES),'models':human_eval,
         'limitation':'Session-wise folds do not prove participant independence; historical speed unavailable for verification'})
    three_y=['Human']*len(h)+['Coordinated Bot' if r['BotType']=='CoordinatedBot' else 'Individual Bot' for r in b]
    three_eval=evaluate(X,three_y,groups=all_groups)
    save(REPORTS/'three_class_baseline_evaluation.json',{'sample_counts':dict(Counter(three_y)),'features':list(FEATURES),'models':three_eval,
         'limitation':'Matched bot pairs stay in one fold; human participant independence remains unverified'})
    bot_X=[r['features'] for r in b];bot_y=np.asarray([1 if r['BotType']=='CoordinatedBot' else 0 for r in b]);groups=[r['MatchedPairId'] for r in b]
    coord_eval=evaluate(bot_X,bot_y,groups=groups)
    pair_rows=read(FEATURE_DIR/'matched_pair_evidence.csv')
    label_rows=read(PROCESSED/'pairwise_evaluation_labels.csv')
    pair_labels={(r['SessionA'],r['SessionB']):r for r in label_rows if r['scope']=='within_pair'}
    pair_fields=('behaviour_score','sequence_score','relative_timing_score')
    pair_X=[];pair_y=[];pair_groups=[]
    for row in pair_rows:
        key=(row['SessionA'],row['SessionB']);label=pair_labels[key]
        if any(row.get(k) in ('',None) for k in pair_fields):continue
        pair_X.append([float(row[k]) for k in pair_fields]);pair_y.append(int(label['same_coordinated_group']=='True'));pair_groups.append(label['MatchedPairId'])
    pair_eval=evaluate(pair_X,pair_y,groups=pair_groups)
    save(REPORTS/'coordination_ml_evaluation.json',{'sample_counts':dict(Counter(map(str,bot_y))),'features':list(FEATURES),'unit':'session-level controlled baseline','models':coord_eval,
         'pair_level':{'sample_counts':dict(Counter(map(str,pair_y))),'features':list(pair_fields),'grouping':'entire matched pair per fold; no session crosses folds','models':pair_eval,
                       'limitation':'Pair examples are restricted to known experimental pair scopes; open-world candidate quality evaluated separately'}})
    # Persist an exploratory model trained on all currently available sessions; CV results above remain separate.
    selected='logistic'
    fitted=pipeline(models()[selected]).fit(np.asarray(X,dtype=float),np.asarray(y))
    model_path=MODEL_DIR/'human_bot_interval_logistic.joblib';joblib.dump(fitted,model_path)
    pair_model=pipeline(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=7)).fit(np.asarray(pair_X,dtype=float),np.asarray(pair_y))
    joblib.dump(pair_model,MODEL_DIR/'matched_pair_interval_logistic.joblib')
    save(MODEL_DIR/'matched_pair_interval_logistic.json',{'feature_order':list(pair_fields),'classes':[0,1],
         'training_pairs':len(set(pair_groups)),'training_examples':len(pair_y),'evaluation':'internal grouped cross-validation only',
         'limitations':['not an open-world candidate generator','training pair scopes depend on experimental metadata']})
    metadata_out={'model':selected,'feature_order':list(FEATURES),'units':['ms']*len(FEATURES),
                  'classes':list(fitted.classes_),'training_sessions':len(X),'dataset':'local processed BotPrint research datasets',
                  'software':{'python':platform.python_version(),'sklearn':__import__('sklearn').__version__},
         'limitations':['no verified human participant IDs','historical V1 raw speed mismatches source formula','tracker deployment provenance unverified','internal cross-validation only','not a production detector']}
    save(MODEL_DIR/'human_bot_interval_logistic.json',metadata_out)
    comparison=[{'task':task,'model':name,'mean_macro_f1':item['mean_macro_f1'],'sd_macro_f1':item['sd_macro_f1']} for task,data in [('human_bot',human_eval),('three_class',three_eval),('bot_session',coord_eval),('matched_pair',pair_eval)] for name,item in data.items()]
    with (REPORTS/'model_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,comparison[0]);w.writeheader();w.writerows(comparison)
    save(REPORTS/'integrated_detection_evaluation.json',{'status':'unavailable','reason':'Stage 2 pair-level model and leakage-free integrated evaluation not yet implemented'})
    save(REPORTS/'ablation_study.json',{'status':'interval-only baseline','reason':'source archive and clock provenance absent; speed and absolute synchronization ablations blocked'})
    save(REPORTS/'human_feature_coverage_v2.json',{'interval_eligible_humans':len(h),'bot_sessions':len(b),'feature_order':list(FEATURES)})
    (REPORTS/'research_engine_v2_summary.md').write_text('# Exploratory interval-only supervised baselines\n\n'+json.dumps({'humans':len(h),'bots':len(b),'pair_examples':len(pair_y),'model':str(model_path),'blockers':['historical V1 speed formula mismatches','integrated evaluation','participant identity'], 'verification_reports':['measurement_verification.json','clock_verification.json']},indent=2)+'\n')
    return {'human_sessions':len(h),'bot_sessions':len(b),'pair_examples':len(pair_y),'models_compared':len(comparison),'saved_model':str(model_path)}

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();print(json.dumps(run(),indent=2))
