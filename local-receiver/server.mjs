import http from 'node:http';
import {readFile} from 'node:fs/promises';
import {createStore} from './store.mjs';
const root=new URL('../',import.meta.url);
const port=Number(process.env.RECEIVER_PORT||8000), demoPort=Number(process.env.DEMO_PORT||5174);
const allowed=new Set([`http://localhost:${demoPort}`,`http://127.0.0.1:${demoPort}`,...(process.env.BOTPRINT_EXTRA_ORIGINS||'').split(',').map(s=>s.trim()).filter(s=>/^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(s))]);
const dashboardOrigins=new Set(['http://localhost:5173','http://127.0.0.1:5173',...(process.env.BOTPRINT_DASHBOARD_ORIGINS||'').split(',').map(s=>s.trim()).filter(s=>/^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(s))]);
const store=createStore();
function headers(res){res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Referrer-Policy','no-referrer');}
function json(res,status,body){res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(body));}
async function readBody(req){let size=0;const chunks=[];for await(const chunk of req){size+=chunk.length;if(size>65536)throw Object.assign(new Error('Batch too large'),{status:413});chunks.push(chunk);}try{return JSON.parse(Buffer.concat(chunks).toString('utf8'));}catch{throw Object.assign(new Error('Invalid JSON'),{status:400});}}
const receiver=http.createServer(async(req,res)=>{
 headers(res); const origin=req.headers.origin, pathname=new URL(req.url,'http://localhost').pathname;
 try{
  if(!['localhost:'+port,'127.0.0.1:'+port].includes(req.headers.host))return json(res,403,{error:'Local host required'});
  const write=pathname==='/api/v1/events', permitted=write?allowed:dashboardOrigins;
  if(origin&&permitted.has(origin)){res.setHeader('Access-Control-Allow-Origin',origin);res.setHeader('Vary','Origin');}
  if(req.method==='OPTIONS'){if(!origin||!permitted.has(origin))return json(res,403,{error:'Origin not allowed'});res.writeHead(204,{'Access-Control-Allow-Methods':write?'POST, OPTIONS':'GET, OPTIONS','Access-Control-Allow-Headers':'Content-Type','Access-Control-Max-Age':'600'});return res.end();}
  if(pathname==='/sdk/botprint.js'&&req.method==='GET'){res.writeHead(200,{'Content-Type':'text/javascript; charset=utf-8'});return res.end(await readFile(new URL('sdk/dist/botprint.js',root)));}
  if(write&&req.method==='POST'){
   if(!origin||!allowed.has(origin))return json(res,403,{error:'Collector origin not allowed'});
   if(!/^application\/json(?:;|$)/i.test(req.headers['content-type']||''))return json(res,415,{error:'JSON required'});
   return json(res,200,store.ingest(await readBody(req)));
  }
  if(req.method==='GET'&&['/api/v1/telemetry','/api/v1/export','/health'].includes(pathname)){
   if(origin&&!dashboardOrigins.has(origin))return json(res,403,{error:'Origin not allowed'});
   if(pathname==='/health')return json(res,200,{status:'ok',mode:'local-sdk-receiver'});
   if(pathname==='/api/v1/export'){res.setHeader('Content-Disposition','attachment; filename="botprint-local-telemetry.json"');return json(res,200,{mode:'ACTUAL_LOCAL_TELEMETRY',events:store.exportEvents()});}
   return json(res,200,store.summary());
  }
  json(res,404,{error:'Not found'});
 }catch(err){if(!res.headersSent)json(res,err.status||500,{error:err.status?err.message:'Receiver error'});else res.end();}
});
const demo=http.createServer(async(req,res)=>{headers(res);const name=new URL(req.url,'http://localhost').pathname;const files={'/':['index.html','text/html'],'/demo.js':['demo.js','text/javascript'],'/style.css':['style.css','text/css']};if(req.method!=='GET'||!files[name]){res.writeHead(404);return res.end('Not found');}try{let data=await readFile(new URL('demo-website/'+files[name][0],root),'utf8');if(name==='/')data=data.replaceAll('__RECEIVER_PORT__',String(port));res.writeHead(200,{'Content-Type':files[name][1]+'; charset=utf-8'});res.end(data);}catch{res.writeHead(500);res.end('Demo file unavailable');}});
receiver.listen(port,'127.0.0.1',()=>console.log(`SDK / receiver: http://localhost:${port} (memory only)`));
demo.listen(demoPort,'127.0.0.1',()=>console.log(`Consent-first demo: http://localhost:${demoPort}`));
