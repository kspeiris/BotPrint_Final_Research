"""Human measurement eligibility, independent of session completeness."""
import math
from collections import Counter
from datetime import datetime, timezone

MEASURES = {
    'Speed': ('mousemove','historical unit unverified'), 'ClickIntervalMs': ('click','ms'),
    'ScrollSpeed': ('scroll','historical unit unverified'), 'ScrollDelta': ('scroll','recorded delta unit unverified'),
    'InterKeyIntervalMs': ('keypress','ms'), 'IdleMs': ('idle','ms'),
}

def numeric(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None

def timestamp(value):
    try:
        v=numeric(value)
        if v is not None:
            if not (1e9 <= abs(v) < 1e10 or 1e12 <= abs(v) < 1e13):return None
            result=datetime.fromtimestamp(v / (1000 if abs(v)>=1e12 else 1),timezone.utc)
        else:result=datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return result if 2000 <= result.year <= 2100 else None
    except (ValueError,OverflowError,TypeError):return None

def observations(rows, field):
    event,_=MEASURES[field]; out=[]
    for r in rows:
        if r.get('EventType','').lower()!=event:continue
        v=numeric(r.get(field))
        if v is None:continue
        if field!='ScrollDelta' and v<0:continue
        if v==0 and field in ('Speed','ClickIntervalMs','InterKeyIntervalMs'):continue
        out.append(v)
    return out

def diagnostics(rows):
    types=Counter(r.get('EventType','').lower() for r in rows)
    reasons=[]
    if not rows[0].get('SessionId'):reasons.append('missing_session_id')
    if {r.get('UserType','').lower() for r in rows}!={'human'}:reasons.append('label_conflict')
    invalid=sum(timestamp(r.get('Timestamp')) is None for r in rows)
    if invalid:reasons.append('invalid_timestamp')
    if types['session_start']!=1 or types['session_end']!=1:reasons.append('incomplete_boundaries')
    schema='V1' if rows[0].get('SourceWorksheet')=='Events' else 'V2'
    if schema=='V2' and not any('submit' in t for t in types):reasons.append('missing_submission')
    counts={field:len(observations(rows,field)) for field in MEASURES}
    recoverable=any(n>=2 for n in counts.values())
    critical={'missing_session_id','label_conflict','invalid_timestamp'}
    structural='unreliable' if critical.intersection(reasons) else ('incomplete' if reasons else 'complete')
    tier='C' if structural=='unreliable' or not recoverable else ('A' if structural=='complete' else 'B')
    return {'SessionId':rows[0].get('SessionId',''),'SourceWorksheet':rows[0].get('SourceWorksheet',''),
            'SchemaVersion':schema,'record_count':len(rows),'label_consistent':'label_conflict' not in reasons,
            'start_events':types['session_start'],'end_events':types['session_end'],
            'invalid_timestamps':invalid,'event_counts':dict(types),'valid_measurements':counts,
            'structural_quality':structural,'quality_tier':tier,'reasons':reasons,
            'feature_eligible':recoverable and structural!='unreliable'}

def feature_eligibility(d):
    return [{'SessionId':d['SessionId'],'SourceWorksheet':d['SourceWorksheet'],'feature':field,
             'valid_observations':n,'eligible':n>=2 and d['structural_quality']!='unreliable',
             'reason':'' if n>=2 and d['structural_quality']!='unreliable' else ('unreliable_session' if d['structural_quality']=='unreliable' else 'fewer_than_two_observations')}
            for field,n in d['valid_measurements'].items()]
