"""V2.2 session-primary inference with separate coordination evidence."""
import argparse
import json
import math
import time
from pathlib import Path
import joblib
import numpy as np
from .config import ROOT
from .fingerprinting import FEATURES
from .fusion import decide

DEFAULT_MODEL=ROOT/'models/research_v2_2/session_primary_with_evidence.joblib'

def infer_batch(records,model_path=DEFAULT_MODEL,timings=None):
    """Infer a batch; optional timings receives aggregate stage durations in ms.

    The caller owns the dictionary. No records or feature values are copied to it.
    """
    model=model_path if isinstance(model_path,dict) else joblib.load(model_path)
    if model.get('feature_order')!=list(FEATURES) or model.get('units')!=['ms']*len(FEATURES):raise ValueError('Model contract mismatch')
    ids=[str(r.get('SessionId','')) for r in records]
    if not all(ids) or len(ids)!=len(set(ids)):raise ValueError('Unique nonempty SessionId required')
    valid=[];out={}
    for i,r in enumerate(records):
        try:
            values=[float(r[k]) for k in FEATURES]
            if not all(math.isfinite(v) and v>0 for v in values):raise ValueError('Invalid interval')
            valid.append((i,{'id':ids[i],'x':np.asarray(values)}))
        except (KeyError,ValueError,TypeError):
            out[i]={'SessionId':ids[i],'outcome':'Inconclusive','reason':'required positive finite intervals unavailable','model_version':model['version']}
    if not valid:return [out[i] for i in range(len(records))]
    X=np.asarray([r['x'] for _,r in valid])
    primary_started=time.perf_counter()
    stage1=model['stage1'].predict_proba(X)[:,list(model['stage1'].classes_).index('Human')]
    primary=model['session_primary'].predict_proba(X)
    bot_scores=model['session_model'].predict_proba(X)
    if timings is not None:timings['rf_primary_ms']=(time.perf_counter()-primary_started)*1000
    individual=bot_scores[:,list(model['session_model'].classes_).index(False)]
    coordinated=bot_scores[:,list(model['session_model'].classes_).index(True)]
    evidence_started=time.perf_counter()
    supporting,_=decide([r for _,r in valid],stage1,np.column_stack((individual,coordinated)),model['pair_scaler'],model['pair_model'],**model['policy'])
    if timings is not None:timings['coordination_evidence_ms']=(time.perf_counter()-evidence_started)*1000
    for j,(i,_) in enumerate(valid):
        label=str(model['session_primary'].classes_[int(np.argmax(primary[j]))])
        evidence=supporting[j]
        out[i]={'SessionId':ids[i],'outcome':label,'model_version':model['version'],'primary_model':'three-class session classifier',
                'session_class_score':float(max(primary[j])),'human_bot_score':float(stage1[j]),
                'coordination_evidence_score':evidence['max_pair_score'],'candidate_group_id':evidence['candidate_group_id'],
                'supporting_policy_outcome':evidence['outcome'],'evidence_available':evidence['evidence_available'],
                'limitation':'Coordinated Bot is a controlled session class; a real coordinated group is not confirmed by this output'}
    return [out[i] for i in range(len(records))]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('batch_json',type=Path)
    a=p.parse_args();print(json.dumps(infer_batch(json.loads(a.batch_json.read_text())),indent=2))
