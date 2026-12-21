"""Local benchmark runner. Starts only missing services and stops only its children."""
import argparse, csv, json, os, pathlib, platform, socket, sqlite3, statistics, subprocess, sys, tempfile, time, urllib.error, urllib.request, uuid
from sdk.tests.multi_session_integration import run as multi_run, api
from sdk.tests.browser_performance import run as browser_run, summary
from research_engine.service import ResearchService

ROOT=pathlib.Path(__file__).resolve().parents[1]
BACKEND=os.getenv('BOTPRINT_BACKEND','http://127.0.0.1:8010')
DEMO=os.getenv('BOTPRINT_DEMO','http://localhost:5174')
def get(url):
    try:
        with urllib.request.urlopen(url,timeout=2) as r:return r.status,r.read()
    except Exception:return None,None
def free(port):
    with socket.socket() as s:return s.connect_ex(('127.0.0.1',port))!=0
def wait(url,seconds=30):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        status,_=get(url)
        if status==200:return
        time.sleep(.2)
    raise RuntimeError('readiness failed: '+url)
def timed(path,payload,repeats=5):
    vals=[]
    for _ in range(repeats):
        t=time.perf_counter();api(path,payload);vals.append((time.perf_counter()-t)*1000)
    return summary(vals)
def stage_timings(db_path, session_ids, repeats=30):
    """Measure internal stages on observed browser events in a separate test database."""
    source=sqlite3.connect(db_path)
    example=source.execute('SELECT payload FROM events WHERE session_id=? ORDER BY rowid',(session_ids[0],)).fetchall()
    source.close()
    if not example: return {'unavailable':'browser event payloads unavailable in runner database'}
    samples={k:[] for k in ('validation_ms','sqlite_ingest_ms','fingerprint_extraction_ms','rf_primary_ms','coordination_evidence_ms','detection_persistence_ms')}
    with tempfile.TemporaryDirectory(prefix='botprint-benchmark-') as tmp:
        service=ResearchService(db_path=pathlib.Path(tmp)/'stage.sqlite')
        for _ in range(repeats):
            sid=str(uuid.uuid4()); rows=[]
            for item in example:
                event=json.loads(item[0]); event['SessionID']=sid; event.pop('SessionId',None)
                event['EventID']=str(uuid.uuid4()); event.pop('EventId',None); rows.append(event)
            ingest={}; service.ingest(rows,timings=ingest)
            detect={}; service.detect_batch([sid],timings=detect)
            for key in samples: samples[key].append((ingest|detect)[key])
    return {key:summary(vals) for key,vals in samples.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT/'benchmarks/local'));p.add_argument('--counts',default='5,10,20');p.add_argument('--reuse-only',action='store_true');p.add_argument('--single-only',action='store_true');args=p.parse_args()
    out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True);children=[]
    try:
        if get(BACKEND+'/api/health')[0]!=200:
            if args.reuse_only or not free(8010):raise RuntimeError('8010 occupied by unhealthy service; inspect it without terminating unrelated process')
            children.append(subprocess.Popen([sys.executable,'-m','research_engine.server','--port','8010','--db',str(out/'benchmark.sqlite')],cwd=ROOT,stdout=(out/'backend.log').open('w'),stderr=subprocess.STDOUT))
        wait(BACKEND+'/api/health')
        if get(DEMO)[0]!=200:
            if args.reuse_only or not free(5174) or not free(8000):raise RuntimeError('demo/receiver unavailable or port occupied; inspect without terminating unrelated process')
            children.append(subprocess.Popen(['node','local-receiver/server.mjs'],cwd=ROOT,stdout=(out/'demo.log').open('w'),stderr=subprocess.STDOUT))
        wait(DEMO)
        if args.single_only:
            import runpy
            runpy.run_path(str(ROOT/'sdk/tests/browser_integration.py'),run_name='__main__')
            return
        multi=multi_run(tuple(int(x) for x in args.counts.split(',')))
        perf=browser_run()
        ids=[r['session_id'] for run in multi['runs'] for r in run['sessions']]
        latency={'batch_detection_ms':timed('/api/detect/batch',{'session_ids':ids[-5:]},repeats=30)}
        stages=stage_timings(out/'benchmark.sqlite',ids,repeats=30) if (out/'benchmark.sqlite').exists() else {'unavailable':'runner did not own backend database'}
        report={'environment':{'machine':platform.machine(),'platform':platform.platform(),'python':platform.python_version(),'backend':BACKEND,'demo':DEMO,'workload':'fictional clicks and approved typing; browser contexts isolated','repeats':30},'multi_session':multi,'browser_performance':perf,'latency':latency,'backend_stages':stages,'limitations':['classification outcomes are model outputs, not ground truth','HTTP timing and local stage timings are separate measurements']}
        (out/'benchmark.json').write_text(json.dumps(report,indent=2))
        with (out/'sessions.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['workload','count','session_id','mode','events','delivered','dropped','eligible','outcome']);w.writeheader()
            for run in multi['runs']:
                for row in run['sessions']:w.writerow({k:(run[k] if k in ('count','workload') else row['batch_detection']['outcome'] if k=='outcome' else row.get(k)) for k in w.fieldnames})
        try:
            import matplotlib;matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots()
            for workload in ('sequential','concurrent'):
                rows=[r for r in multi['runs'] if r['workload']==workload]
                ax.plot([r['count'] for r in rows],[r['batch_ms'] for r in rows],marker='o',label=workload)
            ax.set(xlabel='Browser sessions',ylabel='Batch API latency (ms)',title='Measured local batch latency');ax.legend();fig.savefig(out/'batch_latency.png');plt.close(fig)
        except ImportError:pass
        print(json.dumps({'report':str(out/'benchmark.json'),'session_csv':str(out/'sessions.csv'),'runs':[(r['count'],r['eligible'],r['batch_ms']) for r in multi['runs']]},indent=2))
    finally:
        for child in children:child.terminate()
        for child in children:
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait()
if __name__=='__main__':main()
