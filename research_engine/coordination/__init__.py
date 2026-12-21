"""Label-independent similarity and graph candidate detection."""
import math
from difflib import SequenceMatcher
from research_engine.fingerprinting import CATEGORIES

def numeric_similarity(a,b,fields,method='euclidean'):
    shared=[(a[k],b[k]) for k in fields if a.get(k) is not None and b.get(k) is not None]
    if not shared:return None
    if method=='euclidean':return 1/(1+math.sqrt(sum((x-y)**2 for x,y in shared)/len(shared)))
    if method=='cosine':
        xx=sum(x*x for x,_ in shared);yy=sum(y*y for _,y in shared)
        if xx==0 or yy==0:return None
        return sum(x*y for x,y in shared)/math.sqrt(xx*yy)
    raise ValueError('Unknown similarity method')

def sequence_similarity(a,b):
    return SequenceMatcher(None,a,b,autojunk=False).ratio() if a and b else None

def timing_similarity(a,b):
    if len(a)<2 or len(b)<2:return None
    da=[x-a[0] for x in a];db=[x-b[0] for x in b]
    scale=max(da[-1],db[-1])
    if scale<=0:return None
    n=min(len(da),len(db))
    return max(0.0,1-sum(abs(da[round(i*(len(da)-1)/(n-1))]-db[round(i*(len(db)-1)/(n-1))]) for i in range(n))/(n*scale))

def category_similarity(a,b):
    return {name:numeric_similarity(a,b,fields) for name,fields in CATEGORIES.items()}

def pair_evidence(a,b,seq_a=(),seq_b=(),time_a=(),time_b=()):
    from research_engine.fingerprinting import FEATURES
    parts={'behaviour':numeric_similarity(a,b,FEATURES),'sequence':sequence_similarity(seq_a,seq_b),'relative_timing':timing_similarity(time_a,time_b)}
    parts.update({'category_'+k:v for k,v in category_similarity(a,b).items()})
    available=[parts[k] for k in ('behaviour','sequence','relative_timing') if parts[k] is not None]
    parts['score']=sum(available)/len(available) if available else None
    return parts

def candidate_components(ids,edges,threshold):
    parent={i:i for i in ids}
    def root(x):
        while parent[x]!=x:x=parent[x]
        return x
    for a,b,score in edges:
        if score is None or score<threshold:continue
        x,y=root(a),root(b)
        if x!=y:parent[y]=x
    groups={}
    for i in ids:groups.setdefault(root(i),[]).append(i)
    return [sorted(g) for g in groups.values() if len(g)>1]
