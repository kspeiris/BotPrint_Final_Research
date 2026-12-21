import csv,json,sqlite3,sys,itertools
from collections import Counter
from pathlib import Path
import numpy as np
from research_engine.v21 import sessions
from research_engine.fingerprinting import FEATURES,fingerprint
from research_engine.recovery import timestamp,observations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path('validation')/sys.argv[1]
out=base/'reports'
out.mkdir(exist_ok=True)
def read(name):return json.loads((base/name).read_text())
def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def table(name,rows):
    with (base/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
rows=read('manifest.json')
pred={x['SessionId']:x for x in read('predictions.json')}
db=sqlite3.connect(f'file:{base}/events.sqlite?mode=ro',uri=True)
I,C='Individual Bot','Coordinated Bot'
labels=[I,C,'Human','Inconclusive','Missing']
assert len(rows)==120 and len(set(r['sid'] for r in rows if r['sid']))==sum(bool(r['sid']) for r in rows)
assert not {str(r['seed']) for r in rows}&{r['seed'] for r in csv.DictReader(open('datasets/processed/session_metadata.csv'))}
features=[]
for r in rows:
    sid=r['sid']
    es=[json.loads(x[0]) for x in db.execute('select payload from events where session_id=? order by rowid',(sid,))]
    types=[e['EventType'] for e in es]
    rec=r.get('receipt',{})
    times=[timestamp(e['Timestamp']) for e in es]
    r['clicks']=[t.timestamp()*1000 for t,k in zip(times,types) if k=='click' and t]
    fp=fingerprint(es)
    checks=dict(delivery=rec.get('status')=='ended' and rec['delivered']==len(es) and not rec['queued'] and not rec['dropped'],
        lifecycle=types[:1]==['session_start'] and types[-1:]==['session_end'] and types.count('session_start')==types.count('session_end')==1,
        sequence=[e['EventSequence'] for e in es]==list(range(1,len(es)+1)),
        tasks=types.count('click')==5 and types.count('keypress')==7,
        clock=bool(times) and all(times) and times==sorted(times) and all(abs((t-times[0]).total_seconds()*1000-e['ElapsedMs'])<10 for e,t in zip(es,times)),
        intervals=all(fp.values()))
    p=pred.get(sid,{})
    r.update(y=p.get('outcome','Missing'),g=p.get('candidate_group_id'),x=list(fp.values()),issues=[k for k,v in checks.items() if not v])
    features.append(dict(sid=sid,events=len(es),**fp,click_n=len(observations(es,'ClickIntervalMs')),key_n=len(observations(es,'InterKeyIntervalMs')),issues=','.join(r['issues']),truth=r['truth'],prediction=r['y'],pair=r['pair'],seed=r['seed']))
table('features.csv',features)
def subset(rs,k,v):return [r for r in rs if r[k]==v]
sync=[]
for group in sorted(set(r['group'] for r in rows)):
    rs=subset(rows,'group',group)
    spans=[]
    for j in range(5):
        if any(min(len(r['clicks']),len(r['checkpoints']))<=j for r in rs):continue
        cp=[r['checkpoints'][j] for r in rs]
        last=max(c['arrive'] for c in cp)
        clicks=[r['clicks'][j] for r in rs]
        spans.append(dict(spread_ms=max(clicks)-min(clicks),after_arrivals=min(c['release'] for c in cp)>=last and min(clicks)>=last-1))
    verified=len(spans)==5 and all(s['after_arrivals'] and s['spread_ms']<=100 for s in spans)
    sync.append(dict(group=group,barrier=rs[0]['sync'],checkpoints=spans,verified=verified))
    if rs[0]['sync'] and not verified:
        for r in rs:r['issues'].append('synchronization')
write('sync.json',sync)
def div(a,b):return a/b if b else None
def scores(tp,actual,positive):
    return dict(tp=tp,actual=actual,predicted=positive,precision=div(tp,positive),recall=div(tp,actual),f1=div(2*tp,actual+positive) or 0)
def metrics(rs):
    n=len(rs)
    cm=[[sum(r['truth']==a and r['y']==b for r in rs) for b in labels] for a in labels[:2]]
    by={a:scores(cm[i][i],sum(cm[i]),sum(row[i] for row in cm)) for i,a in enumerate(labels[:2])}
    return dict(n=n,matrix=cm,classes=by,accuracy=div(cm[0][0]+cm[1][1],n),macro_f1=sum(x['f1'] for x in by.values())/2 if n else None,
        fpr=div(cm[0][1],sum(cm[0])),fnr=div(sum(cm[1])-cm[1][1],sum(cm[1])),
        abstention=div(sum(row[3] for row in cm),n),coverage=div(sum(sum(row[:3]) for row in cm),n))
eligible=[r for r in rows if not r['issues']]
report={}
for name,rs in [('all',rows),('eligible',eligible),('non_abstaining',[r for r in rows if r['y'] in labels[:3]])]:
    report[name]=dict(total=metrics(rs))
    for k in ['profile','pair']:
        report[name][k]={v:metrics(subset(rs,k,v)) for v in sorted(set(r[k] for r in rows))}
write('sessions.json',report)
write('exclusions.json',[dict(group=r['group'],issues=r['issues'],status=r['status']) for r in rows if r['issues']])
def relationships(rs):
    tp=actual=positive=0
    errors=Counter()
    for a,b in itertools.combinations(rs,2):
        true=a['sync'] and a['group']==b['group']
        link=a['g'] is not None and a['g']==b['g']
        actual+=true
        positive+=link
        tp+=link and true
        if link and not true:errors[['independent','mixed','unrelated'][a['sync']+b['sync']]]+=1
    return dict(**scores(tp,actual,positive),pairs=len(rs)*(len(rs)-1)//2,**{k:errors[k] for k in ('independent','mixed','unrelated')})
links=relationships(rows)
write('pairs.json',links)
groups=[]
for g in sorted(set(r['g'] for r in rows if r['g'])):
    members=subset(rows,'g',g)
    counts=Counter(r['pair'] for r in members if r['sync'])
    groups.append(dict(id=g,size=len(members),counts=counts,purity=max([1,*counts.values()])/len(members),merged=len(counts)>1))
best=[max([0,*[g['counts'][i] for g in groups]]) for i in range(12)]
write('groups.json',dict(candidates=groups,best_overlap=best,completeness=np.mean(best)/5,missed=sum(b<2 for b in best),merged=sum(g['merged'] for g in groups)))
sensitivity=[]
for i in range(12):
    rs=[r for r in rows if r['pair']!=i]
    sensitivity.append(dict(removed=i,session=metrics(rs),links=relationships(rs)))
write('leave_one_pair_out.json',sensitivity)
train=[x['x'] for x in sessions() if x['label']=='Bot']
def summary(x):return np.percentile(x,[25,50,75],axis=0).tolist() if len(x) else None
valid=[r for r in rows if all(r['x'])]
shift={'training_bots':summary(train),'features':FEATURES}
for k in [I,C,'Fast','Random','Mimic']:
    shift[k]=summary([r['x'] for r in valid if k in (r['truth'],r['profile'])])
for k in ['FP','FN']:
    shift[k]=summary([r['x'] for r in valid if (r['truth']==C)!=(r['y']==C) and (r['y']==C)==(k=='FP')])
for name,match in [('independent',lambda a,b:not a['sync'] and not b['sync']),('matched',lambda a,b:a['seed']==b['seed']),('coordinated',lambda a,b:a['sync'] and a['group']==b['group'])]:
    shift[name+'_distance']=summary([np.linalg.norm(np.log(a['x'])-np.log(b['x'])) for a,b in itertools.combinations(valid,2) if match(a,b)])
write('shift.json',shift)
m=report['all']['total']
fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
for ax,(title,data) in zip(axes.flat,[('All',m),*report['all']['profile'].items()]):
    ax.imshow(data['matrix'],cmap='Blues',aspect='auto',vmin=0)
    ax.set(xticks=range(5),xticklabels=['Individual','Coordinated','Human','Abstain','Missing'],yticks=[0,1],yticklabels=['Individual','Coordinated'],title=title,xlabel='Prediction',ylabel='Assigned')
    for (i,j),n in np.ndenumerate(data['matrix']):ax.text(j,i,str(n),ha='center',color='white' if n>np.max(data['matrix'])/2 else 'black')
fig.savefig(out/'confusion.png',dpi=180)
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
spreads=[[v['spread_ms'] for s in sync if s['barrier']==b for v in s['checkpoints']] for b in [0,1]]
ax.boxplot(spreads,tick_labels=['Independent','Barrier'])
ax.set(ylabel='Within-group click spread (ms)',title='Observed synchronization across five checkpoints per group')
fig.savefig(out/'timing.png',dpi=180)
print(m,links,len(eligible),best, np.median(spreads,axis=1),shift)
purity=np.mean([g['purity'] for g in groups]) if groups else None
ranges=[s['links']['f1'] for s in sensitivity]
(out/'VALIDATION_SUMMARY.md').write_text(f"""# BotPrint V2.2 controlled browser validation

{len(rows)} assigned sessions, {len(eligible)} eligible. See exclusions.json for failed checks.
The frozen model SHA-256 was {read('environment.json')['sha256']}.
The primary classifier achieved {m['accuracy']:.1%} accuracy and {m['macro_f1']:.3f} macro F1.
Coordinated FPR was {m['fpr']:.1%}, FNR {m['fnr']:.1%}, coverage {m['coverage']:.1%}.
sessions.json gives separate all, eligible and non-abstaining results by profile and matched block.
Matrix rows are Individual and Coordinated. Columns are Individual, Coordinated, Human, Inconclusive and Missing.
Undefined precision is null. Macro F1 averages the two assigned classes with zero for unsupported F1.

![Session predictions](confusion.png)

## Candidate evidence

A link means two sessions share a nonempty candidate group in one global UUID-sorted inference batch.
This measures group co-membership including transitive links. Each independent bot is its own truth cluster.
Of {links['pairs']} unordered pairs, {links['tp']} of {links['predicted']} predicted links matched {links['actual']} true links.
Precision was {links['precision']}, recall {links['recall']}, F1 {links['f1']:.3f}.
False links included {links['independent']} independent pairs, {links['mixed']} mixed pairs and {links['unrelated']} across coordinated groups.
Mean largest truth fraction per candidate was {purity}. Mean best recovered fraction per true group was {np.mean(best)/5:.1%}.
{sum(b<2 for b in best)} true groups had no recovered pair. {sum(b==5 for b in best)} had all five together, possibly with outsiders.
{sum(g['merged'] for g in groups)} candidates merged multiple coordinated groups.

Removing one whole matched block and its incident links at a time gave F1 from {min(ranges):.3f} to {max(ranges):.3f}.
This sensitivity range holds predictions fixed. Twelve dependent blocks and a shared candidate graph limit uncertainty estimates.
No independent-pair confidence interval is implied.

![Click timing](timing.png)

Median checkpoint spread was {np.median(spreads[0])} ms independent and {np.median(spreads[1])} ms synchronized.
See sync.json for all five checkpoints per group and shift.json for quartiles.
This controlled experiment supports no estimate of real-world accuracy or performance on humans.
Reserve fresh untouched test data if these observations inform development.
""")
