"""Read-only tracker formula and collection-clock audit."""
import csv
import hashlib
import json
import math
import statistics
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path
from .config import ROOT, PROCESSED, RAW, REPORTS
from .recovery import timestamp, numeric

TRACKER=ROOT/'BotPrint-Selenium'
ARCHIVE=RAW/'BotPrint-Final-Bot-Data.zip'

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def audit_measurements(rows):
    sessions=defaultdict(list)
    for r in rows:sessions[(r.get('SourceWorksheet','V4'),r.get('SessionId',''))].append(r)
    result={}
    for (schema,_),events in sessions.items():
        schema=schema or 'V4'
        for typ,field in (('mousemove','Speed'),('scroll','ScrollSpeed')):
            samples=sorted((r for r in events if r.get('EventType')==typ and timestamp(r.get('Timestamp'))),key=lambda r:timestamp(r['Timestamp']))
            item=result.setdefault(schema+':'+field,{'tested':0,'matches_1e-6':0,'matches_1e-3':0,'invalid_dt':0,'errors':[]})
            for prev,cur in zip(samples,samples[1:]):
                dt=round((timestamp(cur['Timestamp'])-timestamp(prev['Timestamp'])).total_seconds()*1000)
                if dt<=0:item['invalid_dt']+=1;continue
                observed=numeric(cur.get(field))
                if typ=='mousemove':
                    dx=numeric(cur.get('Dx') or cur.get('DX'));dy=numeric(cur.get('Dy') or cur.get('DY'))
                    if dx is None or dy is None:continue
                    expected=math.hypot(dx,dy)/dt
                else:
                    delta=numeric(cur.get('ScrollDelta'))
                    if delta is None:continue
                    expected=abs(delta)/dt
                if observed is None:continue
                error=abs(observed-expected);item['tested']+=1;item['errors'].append(error)
                item['matches_1e-6']+=error<1e-6;item['matches_1e-3']+=error<1e-3
    for item in result.values():
        errors=item.pop('errors');item['median_absolute_error']=statistics.median(errors) if errors else None
        item['exact_match_rate']=item['matches_1e-6']/item['tested'] if item['tested'] else None
    return result

def run():
    current=(TRACKER/'src/services/tracker.js').read_text()
    historical=subprocess.check_output(['git','-C',str(TRACKER),'show','f2aadcd:src/services/tracker.js'],text=True)
    assertions={
        'v1_mouse_px_per_ms':'Math.sqrt(dx*dx + dy*dy) / dt' in historical,
        'v2_mouse_px_per_ms':'Math.hypot(dx,dy)/dt' in current,
        'v1_scroll_px_per_ms':'Math.abs(delta)/dt' in historical,
        'v2_scroll_px_per_ms':'Math.abs(delta)/dt' in current,
        'v1_acceleration_change_per_ms':'(speed - lastSpeed) / dt' in historical,
        'v2_acceleration_is_speed_over_dt':'acceleration:speed/dt' in current,
        'v1_unix_millisecond_timestamp':'timestamp: now' in historical,
        'v2_iso_timestamp':'new Date(now).toISOString()' in current,
    }
    if not all(assertions.values()):raise ValueError('Tracker source assertions changed: '+str(assertions))
    bot=read(PROCESSED/'final_bot_dataset.csv');human=read(PROCESSED/'human_dataset.csv')
    measurement={'source_checkout':str(TRACKER),'v1_commit':'f2aadcd',
                 'v1_tracker_sha256':hashlib.sha256(historical.encode()).hexdigest(),
                 'v2_tracker_sha256':hashlib.sha256(current.encode()).hexdigest(),
                 'source_assertions':assertions,'raw_formula_audit':audit_measurements(bot+human),
                 'unit_conversion':'recorded px/ms × 1000 = px/s',
                 'acceleration_policy':'exclude stored V2 acceleration; V1 and V2 definitions differ',
                 'caveats':['Checkout history is not deployment proof','Formula mismatches require session-level investigation before all speed rows are treated as verified']}
    REPORTS.mkdir(parents=True,exist_ok=True)
    (REPORTS/'measurement_verification.json').write_text(json.dumps(measurement,indent=2)+'\n')
    by=defaultdict(list)
    for r in bot:by[r['SessionId']].append(r)
    per_run=defaultdict(lambda:{'session_reports':0,'with_checkpoints':0,'checkpoint_in_event_window_30s':0,'missing_or_invalid_event_time':0,'monotonic_sequence_timestamps':0,'nearest_checkpoint_gaps_ms':[]})
    with zipfile.ZipFile(ARCHIVE) as z:
        names=set(z.namelist())
        for sid,events in by.items():
            run=events[0].get('RunId','');entry=per_run[run]
            path=f'botprint_runs/{run}/{sid}.json'
            if path not in names:continue
            report=json.loads(z.read(path));entry['session_reports']+=1
            checks=[numeric(x) for values in report.get('checkpoints_ms',{}).values() for x in values]
            checks=[x for x in checks if x is not None]
            if not checks:continue
            entry['with_checkpoints']+=1
            times=[timestamp(r.get('Timestamp')) for r in events]
            if not times or any(t is None for t in times):entry['missing_or_invalid_event_time']+=1;continue
            lo=min(t.timestamp()*1000 for t in times);hi=max(t.timestamp()*1000 for t in times)
            if all(lo-30000<=c<=hi+30000 for c in checks):entry['checkpoint_in_event_window_30s']+=1
            ordered=sorted(events,key=lambda r:numeric(r.get('EventSequenceNumber')) or 0)
            ordered_times=[timestamp(r.get('Timestamp')).timestamp()*1000 for r in ordered]
            if all(a<=b for a,b in zip(ordered_times,ordered_times[1:])):entry['monotonic_sequence_timestamps']+=1
            event_ms=[t.timestamp()*1000 for t in times]
            entry['nearest_checkpoint_gaps_ms'].extend(min(abs(c-e) for e in event_ms) for c in checks)
    for item in per_run.values():
        gaps=item.pop('nearest_checkpoint_gaps_ms')
        item['median_nearest_checkpoint_gap_ms']=statistics.median(gaps) if gaps else None
        item['max_nearest_checkpoint_gap_ms']=max(gaps) if gaps else None
    clock={'per_run':dict(per_run),'timestamp_source':'browser interaction event Timestamp; collector checkpoints use host Unix milliseconds',
           'absolute_synchronization_enabled':False,
           'reason':'Shared local-host collector supports a clock hypothesis, but per-run browser/host offset and discontinuity checks are not yet sufficient for validated absolute synchronization'}
    (REPORTS/'clock_verification.json').write_text(json.dumps(clock,indent=2)+'\n')
    return {'source_assertions':assertions,'raw_formula_audit':measurement['raw_formula_audit'],'clock':clock}

if __name__=='__main__':print(json.dumps(run(),indent=2))
