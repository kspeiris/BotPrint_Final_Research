import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
const cwd=fileURLToPath(new URL('./',import.meta.url));
const python=process.env.BOTPRINT_PYTHON||fileURLToPath(new URL('./.venv/bin/python',import.meta.url));
const services=[
  {name:'backend',url:'http://127.0.0.1:8010/api/health',cmd:python,args:['-m','research_engine.server','--port','8010','--research-demo'],healthy:async r=>{const health=await r.json();return health.model_available===true&&health.research_demo_enabled===true;}},
  {name:'dashboard',url:'http://127.0.0.1:5173/',cmd:process.execPath,args:['dashboard/server.mjs']},
  {name:'demo',url:'http://127.0.0.1:5174/',cmd:process.execPath,args:['local-receiver/server.mjs']}
];
const children=[];
async function probe(service){
  try {const r=await fetch(service.url,{signal:AbortSignal.timeout(1200)});return r.ok&&(!service.healthy||await service.healthy(r));}
  catch{return false;}
}
async function wait(service){for(let i=0;i<50;i++){if(await probe(service))return;await new Promise(r=>setTimeout(r,200));}throw Error(`${service.name} did not become ready at ${service.url}`);}
function stop(){for(const child of children)child.kill('SIGTERM');}
process.on('SIGINT',stop);process.on('SIGTERM',stop);
try{
  if(!existsSync(python))throw Error(`Python environment missing: ${python}`);
  for(const service of services){
    if(await probe(service)){console.log(`Reusing healthy ${service.name}: ${service.url}`);continue;}
    const child=spawn(service.cmd,service.args,{cwd,stdio:'inherit'});children.push(child);
    await wait(service);console.log(`Ready ${service.name}: ${service.url}`);
  }
  if(children.length)await new Promise(resolve=>{for(const child of children)child.on('exit',resolve);});
}catch(error){console.error(error.message);process.exitCode=1;}
finally{stop();}
