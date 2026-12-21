"""Loopback-only HTTP adapter for the local research service."""
import argparse,json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from .config import ROOT
from .research_demo import ResearchCoordinationDemo
from .service import ResearchService

def make_handler(service, research=None):
    allowed_origins={'http://localhost:5173','http://127.0.0.1:5173','http://localhost:5174','http://127.0.0.1:5174'}
    class Handler(BaseHTTPRequestHandler):
        def _json(self,status,payload):
            data=json.dumps(payload).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Vary','Origin')
            if self.headers.get('Origin') in allowed_origins:self.send_header('Access-Control-Allow-Origin',self.headers['Origin'])
            self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_OPTIONS(self):
            origin=self.headers.get('Origin')
            if origin not in allowed_origins:return self._json(403,{'error':'origin not allowed'})
            self.send_response(204);self.send_header('Access-Control-Allow-Origin',origin);self.send_header('Vary','Origin');self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS');self.send_header('Access-Control-Allow-Headers','Content-Type');self.end_headers()
        def do_GET(self):
            try:
                path=urlsplit(self.path).path
                if path=='/sdk/botprint.js':
                    data=(ROOT/'sdk'/'dist'/'botprint.js').read_bytes();self.send_response(200);self.send_header('Content-Type','application/javascript; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();return self.wfile.write(data)
                if path=='/api/health':
                    health=service.health();health['research_demo_enabled']=bool(research and research.enabled);return self._json(200,health)
                if path=='/api/model/info':return self._json(200,service.model_info())
                if path=='/api/research/coordination':
                    if research is None or not research.enabled:return self._json(403,{'error':'research demonstration mode is disabled'})
                    return self._json(200,research.snapshot())
                if path.startswith('/api/research/sessions/'):
                    if research is None or not research.enabled:return self._json(403,{'error':'research demonstration mode is disabled'})
                    sid=path.split('/api/research/sessions/',1)[1]
                    try:return self._json(200,research.session_detail(sid))
                    except KeyError:return self._json(404,{'error':'session not found'})
                if path=='/api/sessions':return self._json(200,{'sessions':service.sessions_summary()})
                if path.startswith('/api/sessions/'):
                    sid=path.split('/api/sessions/',1)[1]
                    if sid not in service.sessions:return self._json(404,{'error':'session not found'})
                    return self._json(200,service.session_detail(sid))
                if path=='/api/coordination/candidates':return self._json(200,{'candidates':service.coordination_candidates()})
                if path=='/api/statistics':return self._json(200,service.statistics())
                return self._json(404,{'error':'not found'})
            except Exception as e:return self._json(500,{'error':str(e)})
        def do_POST(self):
            try:
                path=urlsplit(self.path).path
                n=int(self.headers.get('Content-Length','0'))
                if n>2_000_000: return self._json(413,{'error':'request too large'})
                body=json.loads(self.rfile.read(n))
                if path=='/api/events':
                    events=body if isinstance(body,list) else body.get('events',[]) if isinstance(body,dict) else []
                    return self._json(200,service.ingest(events))
                if path=='/api/detect/session':return self._json(200,service.detect(str(body.get('SessionId',''))))
                if path=='/api/detect/batch':return self._json(200,{'results':service.detect_batch([str(x) for x in body.get('session_ids',[])])})
                return self._json(404,{'error':'not found'})
            except (ValueError,KeyError,json.JSONDecodeError) as e:return self._json(400,{'error':str(e)})
            except Exception as e:return self._json(500,{'error':str(e)})
        def log_message(self,*args):pass
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8010);p.add_argument('--db');p.add_argument('--research-demo',action='store_true',help='enable the explicitly local, production-disabled statistical research mode');a=p.parse_args();svc=ResearchService(db_path=a.db);research=ResearchCoordinationDemo(svc,enabled=a.research_demo);ThreadingHTTPServer(('127.0.0.1',a.port),make_handler(svc,research)).serve_forever()
