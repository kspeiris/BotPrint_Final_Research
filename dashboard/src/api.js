export const POLL_MS = 5000;
export async function getJSON(path, timeout=4500) {
  if (!/^\/(api|research-reports)\/[\w./-]+$/.test(path) || path.includes('..')) throw Error('Invalid local path');
  const abort=new AbortController(),timer=setTimeout(()=>abort.abort(),timeout);
  try {const response=await fetch(path,{cache:'no-store',credentials:'omit',signal:abort.signal});if(!response.ok)throw Error(`${path}: HTTP ${response.status}`);return await response.json();}
  catch(error){if(error.name==='AbortError')throw Error(`${path}: timeout`);throw error;}
  finally{clearTimeout(timer);}
}
export async function snapshot(){
  const health=await getJSON('/api/health');
  if(health.status!=='ok'||!health.model_available)throw Error('Model unavailable');
  const [model,sessions,statistics,candidates,research]=await Promise.all(['/api/model/info','/api/sessions','/api/statistics','/api/coordination/candidates','/api/research/coordination'].map(path=>getJSON(path)));
  if(!Array.isArray(sessions.sessions)||!Array.isArray(candidates.candidates))throw Error('Unexpected backend response');
  if(research.mode!=='LOCAL_RESEARCH_DEMONSTRATION'||research.production_enabled!==false)throw Error('Research mode is not explicitly enabled');
  return {health,model,sessions:sessions.sessions,statistics,candidates:candidates.candidates,research};
}
export const detail=(id,research=false)=>getJSON(`${research?'/api/research/sessions/':'/api/sessions/'}${encodeURIComponent(id)}`);
export const report=name=>getJSON(`/research-reports/${name}`);
