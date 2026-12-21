"""Shared V2.2 evidence-fusion decision policy for evaluation and inference."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from .v21 import candidate_pair_data, mutual_groups

TARGETS=('Human','Individual Bot','Coordinated Bot')

def decide(rows,stage1_human,session_probs,scaler,pair_model,policy='conservative',human_threshold=.8,pair_threshold=.7,k=2,weight=.5):
    """Decide from observable features/scores only; rows may carry no labels."""
    if len(rows)!=len(stage1_human) or len(rows)!=len(session_probs):raise ValueError('Score count mismatch')
    candidates=[i for i,p in enumerate(stage1_human) if p<=1-human_threshold]
    selected,pairs,features=candidate_pair_data([rows[i] for i in candidates],scaler)
    scores=pair_model.predict_proba(features)[:,list(pair_model.classes_).index(1)] if pairs else np.asarray([])
    groups,edges=mutual_groups(selected,pairs,scores,pair_threshold,k=k)
    membership={candidates[j] for group in groups for j in group}
    group_ids={candidates[j]:'candidate-'+str(g) for g,group in enumerate(groups) for j in group}
    neighbours=defaultdict(list)
    for (a,b),score in zip(pairs,scores):
        neighbours[candidates[a]].append(float(score));neighbours[candidates[b]].append(float(score))
    result=[]
    for i,row in enumerate(rows):
        h=float(stage1_human[i]);individual=float(session_probs[i][0]);coordinated=float(session_probs[i][1]);pool=neighbours.get(i,[])
        max_pair=max(pool) if pool else None
        mean_pair=sum(pool)/len(pool) if pool else None
        if h>=human_threshold:out='Human'
        elif h>1-human_threshold:out='Inconclusive'
        elif policy=='original':
            out='Coordinated Bot' if i in membership else 'Individual Bot' if individual>=.8 and pool else 'Inconclusive'
        elif policy=='confirm':
            out='Coordinated Bot' if coordinated>=.5 and i in membership else 'Individual Bot' if individual>=.7 and pool else 'Inconclusive'
        elif policy=='hybrid':
            evidence=max_pair if max_pair is not None else 0
            fused=(1-weight)*coordinated+weight*evidence
            out='Coordinated Bot' if i in membership and coordinated>=.35 and fused>=.65 else 'Individual Bot' if individual>=.65 and pool and fused<.5 else 'Inconclusive'
        elif policy=='conservative':
            out='Coordinated Bot' if i in membership and coordinated>=.75 and max_pair is not None and max_pair>=pair_threshold else 'Individual Bot' if individual>=.75 and pool and (max_pair or 0)<pair_threshold else 'Inconclusive'
        else:raise ValueError('Unknown policy')
        result.append({'outcome':out,'human_score':h,'individual_score':individual,'coordinated_score':coordinated,
                       'max_pair_score':max_pair,'mean_pair_score':mean_pair,'qualifying_neighbours':sum(s>=pair_threshold for s in pool),
                       'candidate_group_member':i in membership,'candidate_group_id':group_ids.get(i),'evidence_available':bool(pool)})
    return result,{'candidate_sessions':len(candidates),'all_candidate_pairs':len(pairs),'qualifying_mutual_edges':len(edges),
                   'candidate_group_sizes':[len(g) for g in groups]}
