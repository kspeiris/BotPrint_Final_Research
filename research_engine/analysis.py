"""Descriptive research analyses. No model fitting or data augmentation."""
import math
import statistics
from collections import Counter, defaultdict
from .recovery import MEASURES, observations, timestamp

CORE=('Speed','ClickIntervalMs','InterKeyIntervalMs','ScrollSpeed')

def summary(values):
    a=sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not a:return {'n':0}
    q=lambda p:a[int((len(a)-1)*p)]
    med=statistics.median(a); iqr=q(.75)-q(.25)
    return {'n':len(a),'mean':statistics.mean(a),'median':med,'sd_sample':statistics.stdev(a) if len(a)>1 else None,
            'min':a[0],'max':a[-1],'p05':q(.05),'p25':q(.25),'p75':q(.75),'p95':q(.95),'iqr':iqr,
            'tukey_outliers':sum(x<q(.25)-1.5*iqr or x>q(.75)+1.5*iqr for x in a)}

def coverage(rows, eligibility):
    by=defaultdict(dict)
    for e in eligibility:by[(e['SourceWorksheet'],e['SessionId'])][e['feature']]=bool(e['eligible'])
    output=[]
    for (sheet,sid), flags in sorted(by.items()):
        output.append({'SourceWorksheet':sheet,'SessionId':sid,**{f+'_eligible':flags.get(f,False) for f in MEASURES},
                       'core_complete':all(flags.get(f,False) for f in CORE)})
    classes={}
    for label, subset in rows.items():
        classes[label]={f:{'sessions_with_mean':sum(r.get(f+'_mean') is not None for r in subset),
                           'missing_rate':1-sum(r.get(f+'_mean') is not None for r in subset)/len(subset) if subset else None} for f in CORE}
    return output,{'human_sessions':len(output),'core_features':list(CORE),'core_complete_human_sessions':sum(r['core_complete'] for r in output),
                   'eligible_by_feature':dict(Counter(e['feature'] for e in eligibility if e['eligible'])),'class_coverage':classes}

def human_analysis(human_by, feature_rows):
    out={'event_level':{},'session_level':{},'by_schema':{},'within_session_variability':{},'between_session_variability':{},'correlations':{}}
    for field in MEASURES:
        vals=[]; contributors=0; within=[]
        for rs in human_by.values():
            v=observations(rs,field)
            if len(v)>=2:
                vals.extend(v);contributors+=1;within.append(statistics.stdev(v))
        out['event_level'][field]={**summary(vals),'contributing_sessions':contributors,
                                    'missing_rate':None if not human_by else 1-contributors/len(human_by)}
        session_vals=[r.get(field+'_mean') for r in feature_rows]
        out['session_level'][field]=summary(session_vals)
        out['within_session_variability'][field]=summary(within)
        out['between_session_variability'][field]=out['session_level'][field].get('sd_sample')
        out['by_schema'][field]={schema:summary([r.get(field+'_mean') for r in feature_rows if r.get('SchemaVersion')==schema]) for schema in ('V1','V2')}
    for i,left in enumerate(CORE):
        for right in CORE[i+1:]:
            pairs=[(r[left+'_mean'],r[right+'_mean']) for r in feature_rows if r.get(left+'_mean') is not None and r.get(right+'_mean') is not None]
            out['correlations'][left+'__'+right]={'sessions':len(pairs),'pearson_r':statistics.correlation([p[0] for p in pairs],[p[1] for p in pairs]) if len(pairs)>=3 and len({p[0] for p in pairs})>1 and len({p[1] for p in pairs})>1 else None}
    return out

def comparison(humans,bots,types):
    result={'unit':'session','by_bot_type':{},'confounders':['human participant identity unavailable','schema and interface differ','cloud versus local-first storage','automated workflow differs','small human sample']}
    for t in types:
        group=[r for r in bots if r.get('BotType')==t]
        result['by_bot_type'][t]={}
        for field in CORE:
            h=summary([r.get(field+'_mean') for r in humans]);b=summary([r.get(field+'_mean') for r in group])
            pooled=math.sqrt(((h.get('sd_sample') or 0)**2+(b.get('sd_sample') or 0)**2)/2)
            result['by_bot_type'][t][field]={'human':h,'bot':b,'standardized_mean_difference':((h['mean']-b['mean'])/pooled if h['n'] and b['n'] and pooled else None)}
    return result

def matched(metadata, bot_by, bot_features):
    pairs=defaultdict(list);fmap={r['SessionId']:r for r in bot_features}
    for m in metadata:
        if m.get('MatchedPairId'):pairs[m['MatchedPairId']].append(m)
    out=[]
    for pid, members in sorted(pairs.items()):
        conditions=defaultdict(list)
        for m in members:conditions[m.get('condition','')].append(m)
        profiles={m.get('BehaviourProfile') for m in members}
        seeds={c:{str(m.get('seed')) for m in ms} for c,ms in conditions.items()}
        row={'MatchedPairId':pid,'session_count':len(members),'conditions':';'.join(sorted(conditions)),
             'behaviour_profile_consistent':len(profiles)==1,'seed_sets_match':len({frozenset(x) for x in seeds.values()})==1}
        for condition,ms in conditions.items():
            row[condition+'_mouse_speed_mean']=summary([fmap.get(m['SessionId'],{}).get('Speed_mean') for m in ms]).get('mean')
            starts=[]
            for m in ms:
                t=[timestamp(r.get('Timestamp')) for r in bot_by.get(m['SessionId'],[]) if r.get('EventType')=='session_start']
                starts.extend(x for x in t if x)
            row[condition+'_start_spread_ms']=(max(starts)-min(starts)).total_seconds()*1000 if len(starts)>1 else None
        if 'concurrent_control' in conditions and 'synchronized' in conditions:
            a=row.get('concurrent_control_mouse_speed_mean');b=row.get('synchronized_mouse_speed_mean')
            row['paired_mouse_speed_difference']=b-a if a is not None and b is not None else None
            a=row.get('concurrent_control_start_spread_ms');b=row.get('synchronized_start_spread_ms')
            row['paired_start_spread_difference_ms']=b-a if a is not None and b is not None else None
        out.append(row)
    return out,{'pair_count':len(out),'profile_consistent_pairs':sum(r['behaviour_profile_consistent'] for r in out),
                'matching_seed_set_pairs':sum(r['seed_sets_match'] for r in out),
                'note':'Event timestamps used for start spread. Clock synchronization and cross-session similarity remain unverified.'}
