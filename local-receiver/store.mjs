export const SCHEMA='botprint.events.v1';
const id=/^[A-Za-z0-9_-]{1,64}$/;
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const base=['EventID','SessionID','SiteID','CollectorVersion','SchemaVersion','EventSequence','EventType','Timestamp','ElapsedMs','IdleMs','Page'];
const extra={session_start:[],mousemove:['X','Y','DX','DY','Speed','Acceleration'],click:['X','Y','ClickIntervalMs','ClickCount'],scroll:['ScrollDelta','ScrollSpeed','ScrollCount'],keypress:['KeyCategory','InterKeyIntervalMs','TypingCount'],navigation:['PreviousPage','NavigationCount'],visibility:['Visibility'],session_end:['SessionDurationMs','TotalMouseSamples','TotalClicks','TotalScrolls','TotalTypingEvents','TotalNavigations','DroppedEvents']};
const count=new Set(['EventSequence','ClickCount','ScrollCount','TypingCount','NavigationCount','TotalMouseSamples','TotalClicks','TotalScrolls','TotalTypingEvents','TotalNavigations','DroppedEvents']);
const signed=new Set(['X','Y','DX','DY','Acceleration','ScrollDelta']);
const fail=(msg,code=400)=>{throw Object.assign(new Error(msg),{status:code});};
function validate(e){
 if(!e||typeof e!=='object'||Array.isArray(e)||!Object.hasOwn(extra,e.EventType))fail('Invalid event type');
 const fields=[...base,...extra[e.EventType]];
 if(Object.keys(e).length!==fields.length||fields.some(k=>!Object.hasOwn(e,k)))fail('Unexpected or missing fields');
 if(!uuid.test(e.EventID)||!uuid.test(e.SessionID)||typeof e.EventID!=='string'||typeof e.SessionID!=='string'||typeof e.SiteID!=='string'||!id.test(e.SiteID)||typeof e.Page!=='string'||!id.test(e.Page)||e.SchemaVersion!==SCHEMA||e.CollectorVersion!=='0.1.0')fail('Invalid identifiers or schema');
 if(typeof e.Timestamp!=='string'||!/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/.test(e.Timestamp)||!Number.isFinite(Date.parse(e.Timestamp)))fail('Invalid timestamp');
 for(const k of ['ElapsedMs','IdleMs','EventSequence',...extra[e.EventType]]){
  const v=e[k]; if(k==='KeyCategory'){if(!['correction','printable','special'].includes(v))fail('Invalid key category');continue;}
  if(k==='Visibility'){if(!['hidden','visible'].includes(v))fail('Invalid visibility');continue;}
  if(k==='PreviousPage'){if(typeof v!=='string'||!id.test(v)||v===e.Page)fail('Invalid previous screen');continue;}
  if(['ClickIntervalMs','InterKeyIntervalMs'].includes(k)&&v===null)continue;
  if(typeof v!=='number'||!Number.isFinite(v)||Math.abs(v)>1e12||(!signed.has(k)&&v<0)||(count.has(k)&&!Number.isSafeInteger(v)))fail('Invalid numeric field: '+k);
 }
 if(e.EventSequence<1)fail('Invalid sequence');
 return Object.fromEntries(fields.map(k=>[k,e[k]]));
}
export function createStore({maxEvents=50000}={}){
 const events=new Map(), sessions=new Map();
 function ingest(body){
  if(!body||body.schema!==SCHEMA||Object.keys(body).length!==2||!Array.isArray(body.events)||!body.events.length||body.events.length>100)fail('Invalid batch');
  const staged=new Map(), updates=new Map(), received=new Date().toISOString();
  for(const raw of body.events){
   const e=validate(raw), canonical=JSON.stringify(e), old=events.get(e.EventID)||staged.get(e.EventID);
   if(old){if(old.canonical!==canonical)fail('Event ID conflict',409);continue;}
   const s=updates.get(e.SessionID)||sessions.get(e.SessionID);
   if(!s){if(e.EventSequence!==1||e.EventType!=='session_start')fail('Session must start at sequence 1',409);}
   else if(s.ended||e.EventSequence!==s.last+1||e.EventType==='session_start'||e.SiteID!==s.site||e.ElapsedMs<s.elapsed)fail('Invalid session sequence or lifecycle',409);
   // A dropped navigation event can make the next reported page differ: preserve evidence instead of inventing events.
   updates.set(e.SessionID,{sessionId:e.SessionID,site:e.SiteID,last:e.EventSequence,elapsed:e.ElapsedMs,page:e.Page,ended:e.EventType==='session_end',lastReceived:received,firstReceived:s?.firstReceived||received});
   staged.set(e.EventID,{canonical,event:{...e,ServerReceivedAt:received}});
  }
  if(events.size+staged.size>maxEvents)fail('Local demo capacity reached; export and restart',507);
  for(const [k,v] of staged)events.set(k,v);for(const [k,v] of updates)sessions.set(k,v);
  return {acknowledged:body.events.map(e=>e.EventID),accepted:staged.size,duplicates:body.events.length-staged.size};
 }
 function summary(){const byType={};for(const {event:e} of events.values())byType[e.EventType]=(byType[e.EventType]||0)+1;const now=Date.now();const list=[...sessions.values()].map(s=>({...s,status:s.ended?'Completed':now-Date.parse(s.lastReceived)>60000?'Incomplete / inactive':'Observing'}));return {mode:'ACTUAL_LOCAL_TELEMETRY',schema:SCHEMA,events:events.size,sessions:sessions.size,completed:list.filter(s=>s.ended).length,byType,recent:list.sort((a,b)=>b.lastReceived.localeCompare(a.lastReceived)).slice(0,10),capacity:maxEvents,updatedAt:new Date().toISOString()};}
 return {ingest,summary,exportEvents:()=>[...events.values()].map(v=>v.event)};
}
