import http from 'node:http';
import {readFile, stat} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const base=path.dirname(fileURLToPath(import.meta.url));
const root=process.argv.includes('--dist')?path.join(base,'dist'):base;
const port=Number(process.env.PORT||5173);
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.svg':'image/svg+xml','.json':'application/json'};
const reports=new Map([
 ['dataset','datasets/reports/data_quality_report.json'],
 ['architecture','datasets/reports/final_model_selection_v2_2.json'],
 ['evaluation','datasets/reports/hybrid_evaluation_v2_2.json'],
 ['leave-batch','datasets/reports/leave_batch_out_evaluation_v2_2_corrected.json'],
 ['performance','benchmarks/refined/benchmark.json'],
 ['final_model_selection_v2_2.json','datasets/reports/final_model_selection_v2_2.json'],
 ['leave_batch_out_evaluation_v2_2_corrected.json','datasets/reports/leave_batch_out_evaluation_v2_2_corrected.json'],
 ['performance_evaluation_v2_2.json','benchmarks/refined/benchmark.json'],
 ['data_quality_report.json','datasets/reports/data_quality_report.json'],
 ['final-evaluation.json','validation/final_independent_01/final_evaluation.json'],
 ['final-performance.json','validation/final_independent_01/performance.json'],
 ['final-confusion-matrices.json','validation/final_independent_01/confusion_matrices.json'],
 ['final-indexed-comparison.json','validation/final_independent_01/indexed_vs_exhaustive.json'],
 ['final-ml-contribution.json','validation/final_independent_01/ml_contribution_final.json'],
 ['final-workload.json','validation/final_independent_01/workload_specification.json'],
 ['final-collection.json','validation/final_independent_01/collection_summary.json'],
 ['final-environment.json','validation/final_independent_01/environment.json'],
 ['final-failure-analysis.json','validation/final_independent_01/failure_analysis.json'],
 ['phase5-final-results.json','experiments/feature_expansion/phase_5/reports/dashboard_phase4c_results.json'],
 ['phase5-final-performance.json','experiments/feature_expansion/phase_5/reports/dashboard_phase4c_performance.json'],
 ['dataset-quality.json','datasets/reports/data_quality_report.json'],
 ['human-analysis.json','datasets/reports/human_analysis_report.json'],
 ['human-ml-evaluation.json','datasets/reports/human_bot_ml_evaluation.json'],
 ['v1-sessions.json','validation/v1/reports/sessions.json'],
 ['v1-manifest.json','validation/v1/manifest.json'],
 ['v3-fresh-evaluation.json','validation/v3_fresh/reports/fresh_evaluation.json'],
 ['v3-fresh-scalability.json','validation/v3_fresh/reports/scalability.json'],
 ['v3-fresh-manifest.json','validation/v3_fresh/manifest.json'],
 ['hybrid-comparison.json','validation/hybrid_dev/hybrid_comparison.json'],
 ['hybrid-refinement.json','validation/hybrid_refinement/graph_policy_refinement.json'],
 ['hybrid-ablation.json','validation/hybrid_refinement/ml_contribution_ablation.json'],
 ['hybrid-performance.json','validation/hybrid_refinement/refinement_performance.json'],
 ['refined-performance.json','benchmarks/refined/benchmark.json'],
 ['historical-model-selection.json','datasets/reports/final_model_selection_v2_2.json'],
 ['final-candidate-freeze.json','validation/hybrid_refinement/candidate_freeze.json']
]);
const apiPaths=new Set(['/api/health','/api/model/info','/api/sessions','/api/statistics','/api/coordination/candidates','/api/research/coordination']);
http.createServer(async(req,res)=>{
 try {
  const pathname=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
  if(req.method==='GET'&&(apiPaths.has(pathname)||/^\/api\/(?:sessions|research\/sessions)\/[A-Za-z0-9_-]+$/.test(pathname))){
   const upstream=await fetch('http://127.0.0.1:8010'+pathname,{signal:AbortSignal.timeout(5000)});
   res.writeHead(upstream.status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});
   return res.end(await upstream.text());
  }
  if(pathname.startsWith('/research-reports/')&&req.method==='GET'){
   const key=pathname.slice('/research-reports/'.length),rel=reports.get(key);
   if(!rel){res.writeHead(404);return res.end('Not found');}
   const file=path.resolve(base,'..',rel);
   res.writeHead(200,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});
   return res.end(await readFile(file));
  }
  const rel=pathname==='/'?'index.html':pathname.slice(1);
  if(!/^(index\.html|favicon\.svg|src\/[\w./-]+)$/.test(rel)) {res.writeHead(404);return res.end('Not found');}
  const file=path.resolve(root,rel); if(!file.startsWith(root+path.sep)||!(await stat(file)).isFile()) throw Error('not found');
  res.writeHead(200,{'Content-Type':types[path.extname(file)]||'application/octet-stream','Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer'});res.end(await readFile(file));
 }catch{res.writeHead(404);res.end('Not found');}
}).listen(port,'127.0.0.1',()=>console.log(`BotPrint Dashboard: http://localhost:${port} (local demo only)`));
