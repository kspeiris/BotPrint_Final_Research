"""Reproducible, provenance-preserving dataset audit and feature pipeline."""
import argparse, csv, hashlib, json, math, re, statistics, zipfile, io, sys
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from .config import RAW, PROCESSED, FEATURES, REPORTS
from .recovery import diagnostics, feature_eligibility, observations, MEASURES as RECOVERY_MEASURES
from .analysis import coverage, human_analysis as deep_human_analysis, comparison as deep_comparison, matched

def canon(k):
    k = re.sub(r"[^A-Za-z0-9]", "", str(k).lstrip("\ufeff"))
    return {"EventID":"EventId","SessionID":"SessionId","BotID":"BotId","RunID":"RunId","CoordinationGroupID":"CoordinationGroupId"}.get(k, k[:1].upper()+k[1:])

def rows_csv(data):
    return [{canon(k): v for k,v in r.items()} for r in csv.DictReader(data.splitlines())]

def xlsx_rows(path):
    out={}
    for sheet in ('Events','Events_V2'):
        df=pd.read_excel(path,sheet_name=sheet,dtype=object,engine='openpyxl')
        out[sheet]=[{**{canon(k):'' if pd.isna(v) else str(v) for k,v in row.items()},'SourceWorksheet':sheet,'CollectorVersion':'V1' if sheet=='Events' else 'V2'} for row in df.to_dict('records')]
    return out

def stat(vals):
    vals=[float(x) for x in vals if x not in ('',None) and math.isfinite(float(x))]
    if not vals:return {"n":0}
    vals.sort(); q=lambda p: vals[min(len(vals)-1,int((len(vals)-1)*p))]
    mean=statistics.mean(vals); sd=statistics.stdev(vals) if len(vals)>1 else 0
    return {"n":len(vals),"mean":mean,"median":statistics.median(vals),"sd":sd,"min":vals[0],"max":vals[-1],"p25":q(.25),"p75":q(.75),"iqr":q(.75)-q(.25),"cv":sd/mean if mean else None}

def discover():
    inv=[]; zip_path=RAW/'BotPrint-Final-Bot-Data.zip'
    inv.append({"path":str(RAW/'BotPrint Research Dataset (8).xlsx'),"kind":"xlsx","sha256":hashlib.sha256((RAW/'BotPrint Research Dataset (8).xlsx').read_bytes()).hexdigest()})
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            if i.is_dir(): continue
            inv.append({"path":i.filename,"kind":Path(i.filename).suffix.lstrip('.') or 'file',"size":i.file_size,"sha256":hashlib.sha256(z.read(i.filename)).hexdigest()})
    return inv

MEASURES={'Speed':'mousemove','ClickIntervalMs':'click','ScrollSpeed':'scroll','InterKeyIntervalMs':'keypress','IdleMs':'idle'}
def extract(rs):
    f={}
    for col in RECOVERY_MEASURES:
        vals=observations(rs,col)
        if len(vals)>=2:
            for k,v in stat(vals).items():f[col+'_'+k]=v
    return f

def human_quality(sid,rs):
    types=Counter(r.get('EventType','').lower() for r in rs); reasons=[]
    if not sid:reasons.append('missing_session_id')
    if {r.get('UserType','').lower() for r in rs}!={'human'}:reasons.append('mixed_labels')
    if pd.to_datetime([r.get('Timestamp','') for r in rs],errors='coerce',utc=True,format='mixed').isna().any():reasons.append('invalid_timestamp')
    if sum(types[x] for x in MEASURES.values())<3:reasons.append('insufficient_behaviour')
    if types['session_start']!=1 or types['session_end']!=1:reasons.append('incomplete_boundaries')
    if any(r.get('SourceWorksheet')=='Events_V2' for r in rs) and not any('submit' in t for t in types):reasons.append('missing_submission')
    seq=[r.get('EventSequenceNumber') for r in rs]
    if all(seq):
        try:
            nums=sorted(int(float(x)) for x in seq)
            if nums!=list(range(nums[0],nums[0]+len(nums))):reasons.append('sequence_gap')
        except ValueError:reasons.append('invalid_sequence')
    critical={'missing_session_id','mixed_labels','invalid_timestamp','insufficient_behaviour','sequence_gap','invalid_sequence'}
    tier='C' if critical.intersection(reasons) else ('B' if reasons else 'A')
    return {'SessionId':sid,'record_count':len(rs),'quality_tier':tier,'eligibility_reasons':';'.join(reasons),'complete_session_eligible':tier=='A','partial_feature_eligible':tier in ('A','B')}

def main(audit_only=False, validate=False):
    for d in (PROCESSED, FEATURES, REPORTS, REPORTS/'figures'): d.mkdir(parents=True,exist_ok=True)
    inv=discover(); json.dump({"sources":inv},open(REPORTS/'source_inventory.json','w'),indent=2)
    accepted=[]; excluded=[]; metadata=[]; raw_human=[]
    excel=xlsx_rows(RAW/'BotPrint Research Dataset (8).xlsx')
    with zipfile.ZipFile(RAW/'BotPrint-Final-Bot-Data.zip') as z:
        for n in sorted(x for x in z.namelist() if x.endswith(('completed_sessions_v31.json','completed_sessions_v4.json'))):
            run=n.split('/')[1]; version='V3.1' if 'v31' in n else 'V4'
            d=json.loads(z.read(n)); ms=[{**r,"SessionId":r.get('session'),"BotId":r.get('bot'),"RunId":r.get('run'),"BotType":r.get('profile'),"CoordinationGroupId":r.get('group'),"MatchedPairId":r.get('matched_pair'),"BehaviourProfile":r.get('behaviour_profile'),"SourceFile":n,"accepted":True} for r in d.get('sessions',[])]
            metadata.extend(ms); allowed={m['SessionId'] for m in ms}
            if version=='V3.1': source=[{**r,'SourceFile':'BotPrint Research Dataset (8).xlsx'} for r in excel['Events_V2'] if r.get('RunId')==run]
            else:
                csvname=n.rsplit('/',1)[0]+'/accepted_events_v4.csv'
                source=[{**r,'SourceFile':csvname,'CollectorVersion':version} for r in rows_csv(z.read(csvname).decode('utf-8-sig'))]
            for r in source:
                if r.get('SessionId') in allowed and r.get('RunId')==run: accepted.append(r)
                else: excluded.append({**r,'ExclusionReason':'not_in_completed_manifest_or_wrong_run'})
    for r in excel['Events']+excel['Events_V2']:
        if str(r.get('UserType','')).lower() in ('human','user','participant'): raw_human.append({**r,"SourceFile":"BotPrint Research Dataset (8).xlsx"})
    seen=set(); clean=[]
    for r in accepted:
        key=r.get('EventId')
        if key in seen: excluded.append({**r,"ExclusionReason":"duplicate_event"})
        else: seen.add(key); clean.append(r)
    accepted=clean
    def write(name, rows):
        keys=sorted({k for r in rows for k in r});
        with open(name,'w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    write(PROCESSED/'final_bot_dataset.csv',accepted); write(PROCESSED/'excluded_records.csv',excluded); write(PROCESSED/'human_dataset.csv',raw_human); write(PROCESSED/'historical_dataset.csv',excel['Events']); write(PROCESSED/'session_metadata.csv',metadata)
    by=defaultdict(list)
    for r in accepted: by[r.get('SessionId','')].append(r)
    if audit_only:
        audit={'accepted_events':len(accepted),'accepted_sessions':len(by),'excluded_events':len(excluded),
               'manifest_sessions':len(metadata),'human_records':len(raw_human)}
        (REPORTS/'audit_report.json').write_text(json.dumps(audit,indent=2)+'\n')
        print(json.dumps(audit,indent=2));return audit
    feats=[]; eligibility=[]
    for sid, rs in sorted(by.items()):
        f={"SessionId":sid,"BotType":rs[0].get('BotType'),"UserType":rs[0].get('UserType'),"EventCount":len(rs),**extract(rs)}
        f['EventTypes']=len(set(r.get('EventType') for r in rs)); feats.append(f)
    human_by=defaultdict(list)
    for r in raw_human: human_by[(r.get('SourceWorksheet',''),r.get('SessionId',''))].append(r)
    diagnostics_rows=[]; feature_rows=[]; human_features=[]
    for (sheet,sid),rs in sorted(human_by.items()):
        d=diagnostics(rs); diagnostics_rows.append(d); feature_rows.extend(feature_eligibility(d))
        e={'SessionId':sid,'SourceWorksheet':sheet,'record_count':len(rs),'quality_tier':d['quality_tier'],
           'structural_quality':d['structural_quality'],'eligibility_reasons':';'.join(d['reasons']),
           'complete_session_eligible':d['structural_quality']=='complete','partial_feature_eligible':d['feature_eligible']}
        eligibility.append(e)
        if d['feature_eligible']:
            f={'SessionId':sid,'SourceWorksheet':sheet,'UserType':'Human','SchemaVersion':d['SchemaVersion'],'EventCount':len(rs)}
            for field in RECOVERY_MEASURES:
                vals=observations(rs,field)
                if len(vals)>=2:
                    for k,v in stat(vals).items():f[field+'_'+k]=v
            feats.append(f);human_features.append(f)
    write(PROCESSED/'human_session_diagnostics.csv',[{**d,'event_counts':json.dumps(d['event_counts'],sort_keys=True),'valid_measurements':json.dumps(d['valid_measurements'],sort_keys=True),'reasons':';'.join(d['reasons'])} for d in diagnostics_rows])
    write(PROCESSED/'human_feature_eligibility.csv',feature_rows)
    write(FEATURES/'human_session_features.csv',human_features)
    write(FEATURES/'human_common_features.csv',[{k:v for k,v in f.items() if k in ('SessionId','SourceWorksheet') or k.startswith(tuple(RECOVERY_MEASURES))} for f in human_features])
    write_json_path=REPORTS/'human_recovery_report.json'
    write_json_path.write_text(json.dumps({'total_sessions':len(diagnostics_rows),'structural_quality':dict(Counter(d['structural_quality'] for d in diagnostics_rows)),'quality_tiers':dict(Counter(d['quality_tier'] for d in diagnostics_rows)),'recoverable_sessions':sum(d['feature_eligible'] for d in diagnostics_rows),'eligible_sessions_per_feature':dict(Counter(x['feature'] for x in feature_rows if x['eligible'])),'valid_observations_per_feature':{f:sum(x['valid_observations'] for x in feature_rows if x['feature']==f) for f in RECOVERY_MEASURES},'limitations':['SessionID does not establish unique participant identity']},indent=2)+'\n')
    registry=[]
    for name,cat,unit in [('Speed','mouse','unverified historical speed unit'),('ClickIntervalMs','click','ms'),('ScrollSpeed','scroll','unverified historical speed unit'),('InterKeyIntervalMs','keyboard','ms'),('IdleMs','session','ms')]: registry.append({'feature_name':name,'category':cat,'definition':f'session summary of {name} on {MEASURES[name]} events','unit':unit,'minimum_sample_requirements':'2 valid observations for eligible human session','missing_value_policy':'retain missing; exclude first-event placeholder zeros','implementation_status':'exploratory; cross-schema unit verification pending' if name in ('Speed','ScrollSpeed') else 'implemented'})
    write(FEATURES/'session_features.csv',feats); write(FEATURES/'common_behavioural_features.csv',feats); write(FEATURES/'feature_registry.csv',registry); write(PROCESSED/'human_session_eligibility.csv',eligibility)
    human_features=[f for f in feats if f.get('UserType')=='Human'];bot_features=[f for f in feats if f.get('UserType')!='Human']
    coverage_rows,coverage_report=coverage({'Human':human_features,'Bot':bot_features},feature_rows)
    write(PROCESSED/'human_feature_coverage.csv',coverage_rows)
    (REPORTS/'common_feature_coverage.json').write_text(json.dumps(coverage_report,indent=2)+'\n')
    deep_human=deep_human_analysis(human_by,human_features)
    (REPORTS/'human_deep_analysis.json').write_text(json.dumps(deep_human,indent=2)+'\n')
    comparisons=deep_comparison(human_features,bot_features,('FastBot','RandomBot','MimicBot','CoordinatedBot'))
    (REPORTS/'comparative_analysis_report.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    pair_rows,pair_report=matched(metadata,by,bot_features)
    write(FEATURES/'matched_pair_statistics.csv',pair_rows)
    (REPORTS/'matched_coordination_analysis.json').write_text(json.dumps(pair_report,indent=2)+'\n')
    numeric_fields=['ClickIntervalMs_mean','ClickIntervalMs_median','InterKeyIntervalMs_mean','InterKeyIntervalMs_median']
    def matrix(items):return [{k:r.get(k) for k in numeric_fields} for r in items]
    experiment=[r for r in human_features if next((c['core_complete'] for c in coverage_rows if c['SessionId']==r['SessionId'] and c['SourceWorksheet']==r['SourceWorksheet']),False)]+[r for r in bot_features if all(r.get(k) is not None for k in numeric_fields)]
    write(FEATURES/'human_bot_predictors.csv',matrix(experiment))
    write(PROCESSED/'human_bot_labels.csv',[{'row_index':i,'SessionId':r['SessionId'],'UserType':r['UserType'],'BotType':r.get('BotType','')} for i,r in enumerate(experiment)])
    historical=[r for r in human_features if r.get('SchemaVersion')=='V1']
    write(FEATURES/'historical_human_predictors.csv',matrix(historical))
    write(PROCESSED/'historical_human_metadata.csv',[{'row_index':i,'SessionId':r['SessionId'],'SchemaVersion':r['SchemaVersion']} for i,r in enumerate(historical)])
    coordinated=bot_features
    write(FEATURES/'coordination_predictors.csv',matrix(coordinated))
    meta_lookup={m['SessionId']:m for m in metadata}
    write(PROCESSED/'coordination_labels.csv',[{'row_index':i,'SessionId':r['SessionId'],'Condition':meta_lookup[r['SessionId']].get('condition',''),'CoordinationGroupId':meta_lookup[r['SessionId']].get('CoordinationGroupId',''),'MatchedPairId':meta_lookup[r['SessionId']].get('MatchedPairId','')} for i,r in enumerate(coordinated)])
    groups=len(set(r.get('CoordinationGroupId') for r in metadata if r.get('CoordinationGroupId'))); pairs=len(set(r.get('MatchedPairId') for r in metadata if r.get('MatchedPairId')))
    bybatch=Counter(m['SourceFile'] for m in metadata); bytype=Counter(m['BotType'] for m in metadata)
    problems=[]
    ids=[r.get('EventId') for r in accepted]
    if len(ids)!=len(set(ids)) or not all(ids):problems.append('event_id_uniqueness')
    if len(metadata)!=len({m['SessionId'] for m in metadata}):problems.append('duplicate_manifest_session')
    lookup={m['SessionId']:m for m in metadata}
    for sid,rs in by.items():
        m=lookup.get(sid)
        if not m:problems.append('unmanifested_session:'+sid);continue
        for col in ('RunId','BotId','BotType','CoordinationGroupId'):
            if any(r.get(col,'')!=(m.get(col) or '') for r in rs):problems.append('metadata_mismatch:'+sid+':'+col)
        types=Counter(r.get('EventType','').lower() for r in rs)
        if types['session_start']!=1 or types['session_end']!=1:problems.append('session_boundary:'+sid)
        if not any('submit' in t for t in types):problems.append('missing_submission:'+sid)
        try:
            seq=sorted(int(float(r['EventSequenceNumber'])) for r in rs)
            if seq!=list(range(seq[0],seq[0]+len(seq))):problems.append('sequence_gap:'+sid)
        except (KeyError,ValueError):problems.append('invalid_sequence:'+sid)
    pair_members=defaultdict(list);group_members=defaultdict(list)
    for m in metadata:
        pair_members[m.get('MatchedPairId')].append(m)
        if m.get('CoordinationGroupId'):group_members[m['CoordinationGroupId']].append(m)
    for pid,ms in pair_members.items():
        if not pid or len(ms)!=10:problems.append('matched_pair_size:'+str(pid))
        if len({m.get('BehaviourProfile') for m in ms})!=1:problems.append('matched_profile:'+str(pid))
        seeds=defaultdict(set)
        for m in ms:seeds[m.get('condition')].add(str(m.get('seed')))
        if seeds.get('synchronized')!=seeds.get('concurrent_control'):problems.append('matched_seed_set:'+str(pid))
    for gid,ms in group_members.items():
        if len(ms)!=5 or any(m.get('condition')!='synchronized' for m in ms):problems.append('coordination_group_membership:'+gid)
    report={'raw_bot_events':len(accepted)+len(excluded),'accepted_bot_events':len(accepted),'excluded_events':len(excluded),'accepted_sessions':len(by),'batch_sessions':dict(bybatch),'bot_types':dict(bytype),'human_records':len(raw_human),'human_quality_tiers':dict(Counter(x['quality_tier'] for x in eligibility)),'feature_eligible_human_sessions':sum(x['partial_feature_eligible'] for x in eligibility),'coordination_groups':groups,'matched_pairs':pairs,'integrity_problems':problems,'expected_targets_comparison':{'sessions':{'actual':len(by),'expected':300},'events':{'actual':len(accepted),'expected':36074},'coordination_groups':{'actual':groups,'expected':30}},'limitations':['Human participant identity and participant-wise splitting are not verifiable from supplied identifiers.','No ML training or synthetic data generation performed.']}
    json.dump(report,open(REPORTS/'data_quality_report.json','w'),indent=2); json.dump({'features':registry,'session_count':len(feats),'event_level_note':'event counts are not participant counts'},open(REPORTS/'bot_analysis_report.json','w'),indent=2); json.dump({'human_records':len(raw_human),'quality_tiers':dict(Counter(x['quality_tier'] for x in eligibility)),'eligibility_rules':'A requires a SessionId and at least two event categories; otherwise C pending manual boundary review. No participant identity inferred.'},open(REPORTS/'human_analysis_report.json','w'),indent=2)
    human_features=[f for f in feats if f.get('UserType')=='Human']; bot_features=[f for f in feats if f.get('UserType')!='Human']
    fields=[x+'_mean' for x in MEASURES]
    human_analysis={'eligible_sessions':len(human_features),'session_level_distributions':{k:stat([f.get(k) for f in human_features]) for k in fields},'event_level_distributions':{x:stat([r.get(x) for r in raw_human if r.get('EventType','').lower()==t and r.get(x)]) for x,t in MEASURES.items()},'by_schema':dict(Counter(f.get('SchemaVersion','V1') for f in human_features))}
    json.dump(human_analysis,open(REPORTS/'human_analysis_report.json','w'),indent=2)
    bot_analysis={'eligible_sessions':len(bot_features),'by_type':{t:{k:stat([f.get(k) for f in bot_features if f.get('BotType')==t]) for k in fields} for t in sorted(bytype)}}
    json.dump(bot_analysis,open(REPORTS/'bot_analysis_report.json','w'),indent=2)
    comparison={'human_sessions':len(human_features),'bot_sessions':len(bot_features),'human':human_analysis['session_level_distributions'],'bots':bot_analysis['by_type'],'confounders':['limited human sample','schema differences','collection workflow and storage differences','participant identity unavailable']}
    comparison=comparisons
    json.dump({'eligible_human_sessions':len(human_features),'core_complete_human_sessions':coverage_report['core_complete_human_sessions'],'accepted_bot_sessions':len(bot_features),'bot_to_human_ratio':len(bot_features)/len(human_features) if human_features else None,'feature_coverage':coverage_report['class_coverage'],'smote_suitable':False,'reason':'small human sample and unverified participant independence','alternatives':['no augmentation','class weighting','oversampling within training partitions only','undersampling within training partitions only'],'held_out_data':'remain unchanged','leakage_controls':['keep matched pairs and coordination groups in one split','fit resampling, scaling, imputation and feature selection in training folds only']},open(REPORTS/'augmentation_readiness_report.json','w'),indent=2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.hist([f['Speed_mean'] for f in human_features if f.get('Speed_mean') is not None],bins=12);ax.set(xlabel='Recorded mean mouse speed (historical unit unverified)',ylabel='Human sessions');fig.savefig(REPORTS/'figures'/'human_mouse_speed.png');plt.close(fig)
    (REPORTS/'dataset_summary.md').write_text(f'# Dataset Engine V1\n\nAccepted bot events: {len(accepted)}\n\nAccepted sessions: {len(by)}\n\nHuman records: {len(raw_human)}\n\nRaw data remain unchanged. See JSON reports for limitations and provenance.\n')
    print(json.dumps(report,indent=2));
    if validate and (problems or (len(by),len(accepted),groups,pairs)!=(300,36074,30,30)):raise SystemExit(1)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--audit-only',action='store_true'); p.add_argument('--validate',action='store_true'); main(p.parse_args().audit_only,p.parse_args().validate)
