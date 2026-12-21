import tempfile
import unittest
import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from pathlib import Path
from research_engine.service import ResearchService
from research_engine.server import make_handler

class ServiceTests(unittest.TestCase):
    def test_health_route_ignores_tracking_query(self):
        svc=ResearchService(db_path=Path(tempfile.mkdtemp())/'health.sqlite')
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(svc))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/api/health?utm_source=chatgpt.com',timeout=5) as response:
                self.assertEqual(response.status,200)
                self.assertTrue(json.load(response)['model_available'])
        finally:server.shutdown();server.server_close();thread.join()
    def test_optional_stage_timings_and_response_contract(self):
        svc=ResearchService(db_path=Path(tempfile.mkdtemp())/'timed.sqlite')
        events=[{'EventID':f'e{i}','SessionID':'timed-s1','EventType':kind,
                 'Timestamp':1000+i*100,field:value}
                for i,(kind,field,value) in enumerate((
                    ('click','ClickIntervalMs',100),('click','ClickIntervalMs',120),
                    ('keypress','InterKeyIntervalMs',90),('keypress','InterKeyIntervalMs',110)))]
        ingest_timings={}
        receipt=svc.ingest(events,timings=ingest_timings)
        self.assertEqual(receipt['accepted'],4)
        self.assertEqual(set(ingest_timings),{'validation_ms','sqlite_ingest_ms'})
        detect_timings={}
        result=svc.detect_batch(['timed-s1'],timings=detect_timings)
        self.assertEqual(result[0]['SessionId'],'timed-s1')
        self.assertNotIn('timings',result[0])
        self.assertEqual(set(detect_timings),{'fingerprint_extraction_ms','rf_primary_ms',
                         'coordination_evidence_ms','detection_persistence_ms'})
        for value in (*ingest_timings.values(),*detect_timings.values()):
            self.assertIsInstance(value,float)
            self.assertGreaterEqual(value,0)
        self.assertEqual(svc.session_detail('timed-s1')['events'],4)

    def test_unknown_session_http_404(self):
        svc=ResearchService(db_path=Path(tempfile.mkdtemp())/'unknown.sqlite')
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(svc))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with self.assertRaises(HTTPError) as error:
                urlopen(f'http://127.0.0.1:{server.server_port}/api/sessions/missing',timeout=5)
            self.assertEqual(error.exception.code,404)
        finally:server.shutdown();server.server_close();thread.join()
    def test_missing_model_fails_at_startup(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                ResearchService(Path(d)/'missing.joblib',Path(d)/'x.sqlite')
    def test_duplicate_events_are_idempotent(self):
        svc=ResearchService(db_path=Path(tempfile.mkdtemp())/'x.sqlite')
        event={'EventId':'e1','SessionId':'s1','EventType':'click','Timestamp':1000,'ClickIntervalMs':'100'}
        self.assertEqual(svc.ingest([event,dict(event)]),{'accepted':1,'duplicates':1,'acknowledged':['e1','e1']})
    def test_completed_sdk_session_is_classified_and_persisted(self):
        path=Path(tempfile.mkdtemp())/'completed.sqlite'
        svc=ResearchService(db_path=path)
        kinds=[('session_start',{}),('click',{'ClickIntervalMs':100}),
               ('click',{'ClickIntervalMs':120}),('keypress',{'InterKeyIntervalMs':90}),
               ('keypress',{'InterKeyIntervalMs':110})]
        events=[{'EventID':f'complete-{i}','SessionID':'complete-s1',
                 'EventType':kind,'Timestamp':1000+i*100,**fields}
                for i,(kind,fields) in enumerate(kinds)]
        svc.ingest(events)
        self.assertIsNone(svc.session_detail('complete-s1')['detection'])
        end={'EventID':'complete-end','SessionID':'complete-s1',
             'EventType':'session_end','Timestamp':1600}
        svc.ingest([end])
        detail=svc.session_detail('complete-s1')
        self.assertIn(detail['detection']['outcome'],
                      {'Human','Individual Bot','Coordinated Bot','Inconclusive'})
        self.assertIsNotNone(detail['fingerprint']['ClickIntervalMs_mean'])
        self.assertIsNotNone(detail['latency_ms'])
        self.assertEqual(svc.ingest([end])['duplicates'],1)
        self.assertEqual(ResearchService(db_path=path).session_detail('complete-s1')['detection'],
                         detail['detection'])
    def test_http_events_accepts_array(self):
        svc=ResearchService(db_path=Path(tempfile.mkdtemp())/'array.sqlite')
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(svc))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            event={'EventID':'array-e1','SessionID':'array-s1','EventType':'click','Timestamp':1000}
            request=Request(f'http://127.0.0.1:{server.server_port}/api/events',data=json.dumps([event]).encode(),headers={'Content-Type':'application/json'})
            with urlopen(request,timeout=5) as response: result=json.load(response)
            self.assertEqual(result['accepted'],1)
        finally:server.shutdown();server.server_close();thread.join()
