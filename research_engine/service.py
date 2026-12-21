"""Local inference service with durable SQLite state and trusted-model loading."""
import hashlib,json,math,sqlite3,threading,time
from pathlib import Path
from .config import ROOT
from .fingerprinting import FEATURES,fingerprint
from .inference_v2_2 import infer_batch
MAX_EVENTS=2000
EVENT_TYPES={'click','keydown','keyup','keypress','scroll','mousemove','focus','blur','session_start','session_end','navigation','visibility'}
class ResearchService:
 def __init__(self,model_path=None,db_path=None):
  self.model_path=Path(model_path or ROOT/'models/research_v2_2/session_primary_with_evidence.joblib'); self.metadata_path=self.model_path.parent/'model_metadata.json'; self.db_path=Path(db_path or ROOT/'models/research_service.sqlite'); self.lock=threading.RLock(); self.sessions={}; self.last_detections={}; self._load(); self._schema(); self._recover()
 def _load(self):
  import joblib
  if not self.model_path.is_file() or not self.metadata_path.is_file(): raise FileNotFoundError('model or trusted metadata missing')
  meta=json.loads(self.metadata_path.read_text()); digest=hashlib.sha256(self.model_path.read_bytes()).hexdigest()
  if digest!=meta.get('sha256'): raise ValueError('model checksum mismatch')
  if meta.get('version')!='v2.2-internal' or meta.get('feature_order')!=list(FEATURES): raise ValueError('trusted model metadata mismatch')
  self.model=joblib.load(self.model_path)
  if self.model.get('version')!=meta['version'] or self.model.get('feature_order')!=list(FEATURES): raise ValueError('model feature contract mismatch')
 def _db(self):
  db=sqlite3.connect(self.db_path); db.execute('PRAGMA foreign_keys=ON'); return db
 def _schema(self):
  db=self._db(); db.executescript('CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY,session_id TEXT NOT NULL,payload TEXT NOT NULL,received_at REAL NOT NULL); CREATE TABLE IF NOT EXISTS detections(session_id TEXT PRIMARY KEY,fingerprint TEXT NOT NULL,result TEXT NOT NULL,model_version TEXT NOT NULL,processed_at REAL NOT NULL,latency_ms REAL NOT NULL);'); db.commit(); db.close()
 def _recover(self):
  db=self._db()
  for sid,payload in db.execute('SELECT session_id,payload FROM events ORDER BY rowid'): self.sessions.setdefault(sid,[]).append(json.loads(payload))
  for sid,result in db.execute('SELECT session_id,result FROM detections'): self.last_detections[sid]=json.loads(result)
  db.close()
 def health(self): return {'status':'ok','model_available':self.model is not None,'model_version':self.model.get('version')}
 def model_info(self): return {'version':self.model.get('version'),'architecture':self.model.get('primary_architecture'),'feature_order':self.model.get('feature_order'),'units':self.model.get('units'),'artifact':str(self.model_path),'checksum_verified':True}
 def _validate(self,events):
  if not isinstance(events,list) or not events or len(events)>MAX_EVENTS: raise ValueError('events must be a nonempty array within request limit')
  seen={}; valid=[]
  for e in events:
   if not isinstance(e,dict): raise ValueError('each event must be an object')
   sid=str(e.get('SessionId') or e.get('SessionID') or e.get('sessionId') or ''); eid=str(e.get('EventId') or e.get('EventID') or e.get('eventId') or ''); typ=str(e.get('EventType') or e.get('eventType') or '').lower(); ts=e.get('Timestamp',e.get('timestamp'))
   encoded=json.dumps(e,allow_nan=False)
   if not sid or not eid or not typ or len(sid)>256 or len(eid)>256 or typ not in EVENT_TYPES or (eid in seen and seen[eid] != (sid,encoded)): raise ValueError('invalid event identifiers, type, or conflicting duplicate EventID')
   if ts is None: raise ValueError('timestamp required')
   try: numeric_ts=float(ts)
   except (TypeError,ValueError):
    from datetime import datetime
    try: numeric_ts=datetime.fromisoformat(str(ts).replace('Z','+00:00')).timestamp()*1000
    except ValueError: raise ValueError('valid numeric or ISO timestamp required')
   if not math.isfinite(numeric_ts): raise ValueError('valid timestamp required')
   seen[eid]=(sid,encoded); valid.append((eid,sid,e))
  return valid
 def ingest(self,events,timings=None):
  """Ingest events; optional timings is populated with aggregate milliseconds."""
  validation_started=time.perf_counter()
  rows=self._validate(events)
  if timings is not None: timings['validation_ms']=(time.perf_counter()-validation_started)*1000
  acknowledged=[]
  sqlite_started=time.perf_counter()
  with self.lock:
   db=self._db(); changed=[]
   try:
    for eid,sid,e in rows:
     encoded=json.dumps(e,allow_nan=False); old=db.execute('SELECT session_id,payload FROM events WHERE event_id=?',(eid,)).fetchone()
     if old and (old[0]!=sid or old[1]!=encoded): raise ValueError('conflicting duplicate EventID')
     if not old: db.execute('INSERT INTO events VALUES (?,?,?,?)',(eid,sid,encoded,time.time())); changed.append((sid,e))
     acknowledged.append(eid)
    db.commit()
   except Exception: db.rollback(); db.close(); raise
   db.close()
   for sid,e in changed: self.sessions.setdefault(sid,[]).append(e); self.last_detections.pop(sid,None)
   if changed:
    db=self._db(); db.executemany('DELETE FROM detections WHERE session_id=?',[(sid,) for sid,_ in changed]); db.commit(); db.close()
   if timings is not None: timings['sqlite_ingest_ms']=(time.perf_counter()-sqlite_started)*1000
   # A delivered end marker completes the SDK session. Classify completed
   # sessions after their events are persisted, including retries after a
   # previous detection failure and late events on an already ended session.
   completed=[sid for sid in dict.fromkeys(sid for _,sid,_ in rows)
              if sid not in self.last_detections and any(
               str(e.get('EventType','')).lower()=='session_end'
               for e in self.sessions.get(sid,[]))]
   if completed: self._detect_batch_locked(completed)
  return {'accepted':len(changed),'duplicates':len(rows)-len(changed),'acknowledged':acknowledged}
 def detect_batch(self,session_ids,timings=None):
  with self.lock: return self._detect_batch_locked(session_ids,timings)
 def _detect_batch_locked(self,session_ids,timings=None):
  ids=list(dict.fromkeys(str(x) for x in session_ids)); started=time.perf_counter(); records=[]; results={}
  fingerprints={}
  for sid in ids:
   events=self.sessions.get(sid,[]); fp=fingerprint(events) if events else {}
   fingerprints[sid]=fp
   if not events or any(fp.get(k) is None for k in FEATURES): results[sid]={'SessionId':sid,'outcome':'Inconclusive','reason':'insufficient valid interval observations'}
   else: records.append((sid,fp))
  if timings is not None:
   timings['fingerprint_extraction_ms']=(time.perf_counter()-started)*1000
   timings['rf_primary_ms']=0.0
   timings['coordination_evidence_ms']=0.0
  if records: results.update({r['SessionId']:r for r in infer_batch([{'SessionId':s,**f} for s,f in records],self.model,timings=timings)})
  now=time.time(); latency=(time.perf_counter()-started)*1000; db=self._db()
  persistence_started=time.perf_counter()
  for sid in ids:
   result=results[sid]; self.last_detections[sid]=result; db.execute('INSERT OR REPLACE INTO detections VALUES (?,?,?,?,?,?)',(sid,json.dumps(fingerprints[sid]),json.dumps(result),self.model['version'],now,latency))
  db.commit(); db.close()
  if timings is not None:timings['detection_persistence_ms']=(time.perf_counter()-persistence_started)*1000
  return [results[s] for s in ids]
 def detect(self,session_id,timings=None): return self.detect_batch([session_id],timings=timings)[0]
 def _stored_detection(self,sid):
  db=self._db()
  row=db.execute('SELECT fingerprint,processed_at,latency_ms FROM detections WHERE session_id=?',(sid,)).fetchone()
  db.close()
  return {'fingerprint':json.loads(row[0]),'processed_at':row[1],'latency_ms':row[2]} if row else {'fingerprint':None,'processed_at':None,'latency_ms':None}
 def session_detail(self,sid):
  with self.lock:
   events=self.sessions.get(sid,[])
   if not events: raise KeyError('session not found')
   types={t:sum(str(e.get('EventType','')).lower()==t for e in events) for t in ('mousemove','click','keypress','scroll','navigation')}
   return {'SessionId':sid,'events':len(events),'detection':self.last_detections.get(sid),'telemetry_counts':types,**self._stored_detection(sid)}
 def coordination_candidates(self): return [r for r in self.last_detections.values() if r.get('candidate_group_id') or (r.get('coordination_evidence_score') or 0)>0]
 def sessions_summary(self):
  with self.lock: return [{'SessionId':s,'events':len(e),'detection':self.last_detections.get(s),**self._stored_detection(s)} for s,e in self.sessions.items()]
 def statistics(self):
  vals=list(self.last_detections.values()); groups={r.get('candidate_group_id') for r in vals if r.get('candidate_group_id')}; return {'sessions':len(self.sessions),'events':sum(map(len,self.sessions.values())),'detections':len(vals),'awaiting_detection':len(self.sessions)-len(vals),'outcomes':{k:sum(r.get('outcome')==k for r in vals) for k in ('Human','Individual Bot','Coordinated Bot','Inconclusive')},'coordination_candidates':len(self.coordination_candidates()),'candidate_groups':len(groups)}
