"""Cautious batch inference from trusted V2.1 local artifacts."""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path
import joblib
import numpy as np
from .config import ROOT
from .fingerprinting import FEATURES
from .v21 import mutual_groups

MODEL=ROOT/'models/research_v2_1/integrated_interval.joblib'

def infer_batch(records,model_path=MODEL):
    artifact=joblib.load(model_path)
    if artifact.get('feature_order')!=list(FEATURES) or artifact.get('units')!=['ms']*len(FEATURES):
        raise ValueError('Model feature contract mismatch')
    ids=[str(r.get('SessionId','')) for r in records]
    if not all(ids) or len(ids)!=len(set(ids)):raise ValueError('Unique SessionId required for batch correlation')
    valid=[];out={}
    for i,r in enumerate(records):
        try:
            vector=[float(r[k]) for k in FEATURES]
            if not all(math.isfinite(x) and x>0 for x in vector):raise ValueError('Nonpositive or nonfinite interval')
            valid.append((i,vector))
        except (KeyError,TypeError,ValueError):
            out[i]={'SessionId':ids[i],'outcome':'Inconclusive','reason':'missing or invalid interval measurements','model_version':artifact['version']}
    if not valid:return [out[i] for i in range(len(records))]
    X=np.asarray([x for _,x in valid]);probs=artifact['stage1'].predict_proba(X)
    human_col=list(artifact['stage1'].classes_).index('Human')
    candidates=[]
    for (i,_),p in zip(valid,probs[:,human_col]):
        if p>=.8:out[i]={'SessionId':ids[i],'outcome':'Human','human_score':float(p),'model_version':artifact['version'],'evidence_available':['intervals']}
        elif p>.2:out[i]={'SessionId':ids[i],'outcome':'Inconclusive','reason':'stage-1 score in abstention band','human_score':float(p),'model_version':artifact['version']}
        else:candidates.append((i,records[i],float(p)))
    if len(candidates)<2:
        for i,_,p in candidates:out[i]={'SessionId':ids[i],'outcome':'Inconclusive','reason':'insufficient concurrent sessions for coordination evidence','human_score':p,'model_version':artifact['version']}
        return [out[i] for i in range(len(records))]
    botX=np.asarray([[float(r[k]) for k in FEATURES] for _,r,_ in candidates]);Z=artifact['pair_scaler'].transform(botX)
    pairs=list(combinations(range(len(candidates)),2));pairX=np.asarray([np.abs(Z[a]-Z[b]) for a,b in pairs])
    pair_scores=artifact['pair_model'].predict_proba(pairX)[:,list(artifact['pair_model'].classes_).index(1)]
    groups,edges=mutual_groups([{'id':ids[i]} for i,_,_ in candidates],pairs,pair_scores,artifact['pair_threshold'])
    assigned={j:(g,max(score for a,b,score in edges if a==j or b==j)) for g,group in enumerate(groups) for j in group}
    session_scores=artifact['session_model'].predict_proba(botX)[:,list(artifact['session_model'].classes_).index(True)]
    for j,(i,_,human_score) in enumerate(candidates):
        base={'SessionId':ids[i],'human_score':human_score,'model_version':artifact['version'],'threshold':artifact['pair_threshold'],'evidence_available':['intervals','concurrent session comparisons']}
        if j in assigned:
            group,score=assigned[j];out[i]={**base,'outcome':'Coordinated Bot','coordination_score':float(score),'candidate_group_id':'candidate-'+str(group)}
        elif session_scores[j]<=.2:
            out[i]={**base,'outcome':'Individual Bot','coordination_score':float(session_scores[j]),'reason':'session model supports individual condition; no candidate group edge'}
        else:out[i]={**base,'outcome':'Inconclusive','coordination_score':float(session_scores[j]),'reason':'coordination evidence insufficient'}
    return [out[i] for i in range(len(records))]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('batch_json',type=Path,help='JSON array of sessions with SessionId and interval feature fields')
    a=p.parse_args();print(json.dumps(infer_batch(json.loads(a.batch_json.read_text())),indent=2))
