import {test, mock} from 'node:test';
import {strict as assert} from 'node:assert';
import {getJSON,snapshot} from '../src/api.js';

test('live snapshot uses backend summaries without fixture fallback', async () => {
  const paths=[];
  mock.method(globalThis,'fetch',async path=>{
    paths.push(path);
    const values={
      '/api/health':{status:'ok',model_available:true},
      '/api/model/info':{version:'v2.2-internal'},
      '/api/sessions':{sessions:[]},
      '/api/statistics':{sessions:0,events:0,detections:0,outcomes:{}},
      '/api/coordination/candidates':{candidates:[]},
      '/api/research/coordination':{mode:'LOCAL_RESEARCH_DEMONSTRATION',production_enabled:false,sessions:[],groups:[]}
    };
    return {ok:true,json:async()=>values[path]};
  });
  try {const result=await snapshot();assert.deepEqual(result.sessions,[]);assert.equal(result.statistics.events,0);assert.equal(result.research.mode,'LOCAL_RESEARCH_DEMONSTRATION');assert.equal(paths.length,6);}
  finally {mock.restoreAll();}
});

test('disconnected backend rejects instead of returning demo data', async () => {
  mock.method(globalThis,'fetch',async()=>{throw Error('offline');});
  try {await assert.rejects(snapshot(),/offline/);}
  finally {mock.restoreAll();}
});

test('report path validation rejects traversal', async () => {
  await assert.rejects(getJSON('/research-reports/../secret.json'),/Invalid local path/);
});
