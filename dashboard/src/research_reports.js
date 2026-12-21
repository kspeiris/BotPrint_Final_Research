const get=(value,path,fallback=null)=>path.split('.').reduce((current,key)=>current==null?undefined:current[key],value)??fallback;
const finite=value=>typeof value==='number'&&Number.isFinite(value)?value:null;
export const median=values=>{const sorted=values.filter(finite).sort((a,b)=>a-b);return sorted.length?sorted[Math.floor(sorted.length/2)]:null;};
export const rate=value=>finite(value)==null?null:value;

export function finalMetrics(evaluation, contribution, workload={}) {
  const complete=get(evaluation,'architectures.statistical_temporal.exhaustive.graph_policies.complete_link.session_membership');
  const connected=get(evaluation,'architectures.statistical_temporal.exhaustive.graph_policies.connected.session_membership');
  const direct=get(evaluation,'architectures.statistical_temporal.exhaustive.direct_pair');
  const ml=get(evaluation,'ml_baseline.session_binary_coordinated_vs_not');
  return {
    sessions:get(evaluation,'sessions',get(workload,'assigned_sessions',null)),
    events:get(evaluation,'events',null),
    independent:get(workload,'independent_sessions',null),
    coordinated:get(workload,'coordinated_sessions',null),
    groups:Object.values(get(workload,'coordinated_group_sizes',{})).reduce((sum,value)=>sum+Number(value||0),0)||null,
    ml, direct, connected, complete,
    hard:get(contribution,'architectures.hard_hybrid.indexed_session'),
    soft:get(contribution,'architectures.soft_hybrid.indexed_session'),
    humanGeneralization:get(evaluation,'ml_baseline.human_generalization','Unavailable')
  };
}

export function performanceSummary(performance,indexedComparison) {
  const rows=performance?.rows||[];
  const by=variant=>rows.filter(row=>row.variant===variant);
  const exhaustive=by('exhaustive'), indexed=by('indexed');
  const exhaustiveMs=median(exhaustive.map(row=>row.total_pipeline_ms));
  const indexedMs=median(indexed.map(row=>row.total_pipeline_ms));
  const exhaustivePairs=get(indexedComparison,'statistical_temporal.exhaustive_direct_pair.support',exhaustive[0]?.exhaustive_pairs??null);
  const indexedPairs=median(indexed.map(row=>row.candidate_pairs));
  return {
    exhaustiveMs,indexedMs,speedup:exhaustiveMs&&indexedMs?exhaustiveMs/indexedMs:null,
    exhaustivePairs,indexedPairs,
    pairReduction:exhaustivePairs&&indexedPairs?1-indexedPairs/exhaustivePairs:null,
    exhaustiveMemory:median(exhaustive.map(row=>row.peak_traced_memory_bytes))==null?null:median(exhaustive.map(row=>row.peak_traced_memory_bytes))/1048576,
    indexedMemory:median(indexed.map(row=>row.peak_traced_memory_bytes))==null?null:median(indexed.map(row=>row.peak_traced_memory_bytes))/1048576,
    candidateRecall:get(indexedComparison,'statistical_temporal.candidate_recall_against_final_truth',null),
    scoreDifference:get(indexedComparison,'statistical_temporal.candidate_score_difference_max',null),
    mlInferenceMs:get(performance,'ml_session_inference_total_ms',null)
  };
}

export function datasetSummary(reports,liveStatistics) {
  const quality=reports.quality||{};
  return [
    {id:'human',name:'Historical human observations',sessions:quality.human_quality_tiers?Object.values(quality.human_quality_tiers).reduce((a,b)=>a+Number(b||0),0):null,eligible:quality.feature_eligible_human_sessions??null,purpose:'Human behavioural analysis',source:'datasets/reports/data_quality_report.json'},
    {id:'training',name:'Controlled training bot dataset',sessions:quality.accepted_sessions??null,eligible:quality.accepted_sessions??null,purpose:'Model development',source:'datasets/reports/data_quality_report.json'},
    {id:'v1',name:'V1 validation workload',sessions:reports.v1?.all?.total?.n??null,eligible:reports.v1?.eligible?.total?.n??null,purpose:'Experimental development',source:'validation/v1/reports/sessions.json'},
    {id:'v3',name:'V3 Fresh workload',sessions:reports.v3?.data?.sessions??null,eligible:reports.v3?.data?.finished??null,purpose:'Experimental development',source:'validation/v3_fresh/reports/fresh_evaluation.json'},
    {id:'final',name:'Final independent workload',sessions:reports.final?.sessions??null,eligible:reports.final?.collection?.sessions_with_events??null,purpose:'Final controlled evaluation',source:'validation/final_independent_01/final_evaluation.json'},
    {id:'live',name:'Live local observations',sessions:liveStatistics?.sessions??null,eligible:liveStatistics?.detections??null,purpose:'Local research demonstration',source:'/api/statistics'}
  ];
}

export function matrixRows(confusion,key) {
  const matrix=confusion?.session_level?.[key]||[];
  return matrix.flatMap((row,index)=>row.map((value,column)=>({actual:index===0?'Individual Bot':'Coordinated Bot',prediction:column===0?'Not candidate':'Candidate',value}))).filter(row=>row.value!=null);
}
