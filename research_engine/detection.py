"""Reproducible exploratory coordination evaluation; no supervised classifier training."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from collections import Counter, defaultdict
from pathlib import Path
from .config import PROCESSED, FEATURES as FEATURE_DIR, REPORTS
from .fingerprinting import FEATURES, Standardizer, fingerprint, sequence, relative_times
from .coordination import numeric_similarity, pair_evidence, candidate_components

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def write(path,rows):
    fields=sorted({k for row in rows for k in row}) or ['empty']
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')

def confusion(pairs,threshold):
    tp=fp=tn=fn=0
    for p in pairs:
        actual=p['same_coordinated_group'];pred=p['score'] is not None and p['score']>=threshold
        if actual and pred:tp+=1
        elif actual:fn+=1
        elif pred:fp+=1
        else:tn+=1
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None,
            'false_positive_rate':fp/(fp+tn) if fp+tn else None}

def run():
    for p in (FEATURE_DIR,PROCESSED,REPORTS):p.mkdir(parents=True,exist_ok=True)
    events=read(PROCESSED/'final_bot_dataset.csv'); metadata=read(PROCESSED/'session_metadata.csv')
    by=defaultdict(list)
    for row in events:by[row['SessionId']].append(row)
    meta={m['SessionId']:m for m in metadata}
    if set(by)!=set(meta):raise ValueError('Event and manifest membership mismatch')
    pairs=defaultdict(list)
    for m in metadata:pairs[m['MatchedPairId']].append(m)
    if len(pairs)!=30 or any(len(v)!=10 for v in pairs.values()):raise ValueError('Matched-pair structure mismatch')
    if Counter(m['condition'] for m in metadata)!={'synchronized':150,'concurrent_control':150}:raise ValueError('Condition imbalance')
    for pid,ms in pairs.items():
        if len({m['BehaviourProfile'] for m in ms})!=1:raise ValueError('Profile mismatch: '+pid)
        seeds=defaultdict(set)
        for m in ms:seeds[m['condition']].add(m['seed'])
        if seeds['synchronized']!=seeds['concurrent_control']:raise ValueError('Seed mismatch: '+pid)
    ids=sorted(by); pair_ids=sorted(pairs)
    # Entire experimental pairs are assigned together. No group appears in both sets.
    train_pairs=set(pid for i,pid in enumerate(pair_ids) if i%5!=0)
    split={sid:('train' if meta[sid]['MatchedPairId'] in train_pairs else 'holdout') for sid in ids}
    tracemalloc.start(); cpu_start=time.process_time(); timings=defaultdict(list)
    raw={};seq={};elapsed={}
    for sid in ids:
        start=time.perf_counter_ns();raw[sid]=fingerprint(by[sid]);seq[sid]=sequence(by[sid]);elapsed[sid]=relative_times(by[sid]);timings['fingerprint_ms'].append((time.perf_counter_ns()-start)/1e6)
    normalizer=Standardizer().fit([raw[s] for s in ids if split[s]=='train'])
    scaled=dict(zip(ids,normalizer.transform([raw[s] for s in ids])))
    write(FEATURE_DIR/'behavioural_fingerprints.csv',[{'row_index':i,**raw[sid]} for i,sid in enumerate(ids)])
    write(PROCESSED/'fingerprint_metadata.csv',[{'row_index':i,'SessionId':sid,'MatchedPairId':meta[sid]['MatchedPairId'],'Condition':meta[sid]['condition'],'CoordinationGroupId':meta[sid]['CoordinationGroupId'],'BotType':meta[sid]['BotType'],'split':split[sid]} for i,sid in enumerate(ids)])
    samepair=[];allpairs=[]
    for i,a in enumerate(ids):
        for b in ids[i+1:]:
            start=time.perf_counter_ns()
            score=numeric_similarity(scaled[a],scaled[b],FEATURES)
            timings['pairwise_ms'].append((time.perf_counter_ns()-start)/1e6)
            pair_same=meta[a]['MatchedPairId']==meta[b]['MatchedPairId']
            result={'SessionA':a,'SessionB':b,'behaviour_score':score,'split':'within_pair' if pair_same else 'other_pair'}
            if pair_same:
                evidence=pair_evidence(scaled[a],scaled[b],seq[a],seq[b],elapsed[a],elapsed[b])
                result.update({k+'_score':v for k,v in evidence.items() if k!='score'})
                result['same_coordinated_group']=meta[a]['condition']=='synchronized' and meta[b]['condition']=='synchronized' and meta[a]['CoordinationGroupId']==meta[b]['CoordinationGroupId']
                result['combined_evidence_score']=evidence['score'];result['score']=score;result['pair_id']=meta[a]['MatchedPairId'];samepair.append(result)
            allpairs.append(result)
    write(FEATURE_DIR/'pairwise_similarity.csv',[{'SessionA':p['SessionA'],'SessionB':p['SessionB'],'behaviour_score':p['behaviour_score']} for p in allpairs])
    write(FEATURE_DIR/'matched_pair_evidence.csv',[{k:v for k,v in p.items() if k.endswith('_score') or k in ('SessionA','SessionB')} for p in samepair])
    write(PROCESSED/'pairwise_evaluation_labels.csv',[{'row_index':i,'SessionA':p['SessionA'],'SessionB':p['SessionB'],'same_coordinated_group':p.get('same_coordinated_group'),'MatchedPairId':p.get('pair_id'),'scope':p['split']} for i,p in enumerate(allpairs)])
    training=[p for p in samepair if p['pair_id'] in train_pairs]
    heldout=[p for p in samepair if p['pair_id'] not in train_pairs]
    threshold_candidates=[i/100 for i in range(20,96)]
    threshold=max(threshold_candidates,key=lambda t:(confusion(training,t)['f1'] or 0,-t))
    heldout_metrics=confusion(heldout,threshold)
    ablations={}
    for name,field in (('behaviour','score'),('sequence','sequence_score'),('relative_timing','relative_timing_score'),('combined','combined_evidence_score')):
        train_variant=[{**p,'score':p.get(field)} for p in training]
        hold_variant=[{**p,'score':p.get(field)} for p in heldout]
        selected=max(threshold_candidates,key=lambda t:(confusion(train_variant,t)['f1'] or 0,-t))
        ablations[name]={'training_threshold':selected,'holdout':confusion(hold_variant,selected)}
    hold_ids=[s for s in ids if split[s]=='holdout']
    start=time.perf_counter_ns()
    components=candidate_components(hold_ids,[(p['SessionA'],p['SessionB'],p['behaviour_score']) for p in allpairs if split[p['SessionA']]=='holdout' and split[p['SessionB']]=='holdout'],threshold)
    timings['grouping_ms'].append((time.perf_counter_ns()-start)/1e6)
    write(PROCESSED/'coordination_candidates.csv',[{'candidate_group':i,'SessionId':sid,'threshold':threshold,'evidence':'behavioural fingerprint similarity'} for i,g in enumerate(components) for sid in g])
    candidate_purity=[max(Counter(meta[s]['CoordinationGroupId'] or 'independent' for s in group).values())/len(group) for group in components]
    scaling=[]
    for size in (50,100,300):
        sample=ids[:size];start=time.perf_counter()
        count=0
        for i,a in enumerate(sample):
            for b in sample[i+1:]:numeric_similarity(scaled[a],scaled[b],FEATURES);count+=1
        scaling.append({'sessions':size,'pairs':count,'elapsed_ms':(time.perf_counter()-start)*1000})
    cpu_seconds=time.process_time()-cpu_start
    peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    validation={'fingerprint_fields':list(FEATURES),'units':'intervals in ms; historical speed omitted','sessions':len(ids),'feature_missing':{f:sum(raw[s][f] is None for s in ids) for f in FEATURES},'train_pairs':len(train_pairs),'holdout_pairs':len(pair_ids)-len(train_pairs),'normalizer_fit_split':'train only','clock_consistency':'unverified; relative elapsed times only','sequence_evidence':'within matched pairs only'}
    dump(REPORTS/'fingerprint_validation.json',validation)
    evaluation={'threshold_selected_on':'training pairs only','threshold':threshold,'training_pair_edges':len(training),'holdout_pair_edges':len(heldout),'train':confusion(training,threshold),'holdout':heldout_metrics,'ablation':ablations,'candidate_components':len(components),'candidate_group_sizes':[len(g) for g in components],'candidate_group_ground_truth_purity':candidate_purity,'scope':'held-out pairwise evaluation; graph candidates use all held-out edges without pair IDs','limitations':['No cross-device clock verification','Behavioural similarity does not establish ground truth','No final supervised model trained']}
    dump(REPORTS/'coordination_evaluation.json',evaluation)
    def timing(values):
        a=sorted(values);return {'n':len(a),'mean_ms':statistics.mean(a),'p50_ms':a[len(a)//2],'p95_ms':a[int(.95*(len(a)-1))],'max_ms':a[-1]}
    perf={'latency':{k:timing(v) for k,v in timings.items()},'cpu_process_seconds':cpu_seconds,'peak_python_tracemalloc_bytes':peak,'scaling':scaling,'platform':platform.platform(),'python':platform.python_version(),'pair_count':len(allpairs),'complexity':'O(N^2) pairwise comparisons; O(N+E) grouping','note':'Single-run timings; tracemalloc excludes native allocations'}
    dump(REPORTS/'performance_evaluation.json',perf)
    (REPORTS/'detection_engine_summary.md').write_text('# Detection engine V1\n\n'+json.dumps({'validation':validation,'evaluation':evaluation,'performance':perf},indent=2)+'\n')
    return evaluation

if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args();print(json.dumps(run(),indent=2))
