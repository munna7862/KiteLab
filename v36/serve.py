"""Local workbench. Only explicitly allowed assets are served, never arbitrary files."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading, webbrowser, sys
from evaluate import int8_model, pack
from train import *
from model import generate,prompt
from urllib.parse import urlsplit

lock=threading.Lock()
stop=threading.Event()
status={'state':'idle'}

def paths(preset):
    return ROOT/f'practice-{preset}.pt',ROOT/f'resume-practice-{preset}.pt'

def worker(preset,steps,resume,text):
    def update(i,n,loss,history):
        status.update(step=i,steps=n,loss=loss,history=history.copy())
    try:
        state=train(preset,steps,resume,text,'practice',update,stop)
        with lock:status['state']=state
    except Exception as exc:
        with lock:status.update(state='error',message=str(exc))

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def start_response(self,content_type,code=200):
        self.send_response(code)
        self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
    def send_json(self,obj,code=200):
        self.start_response('application/json',code)
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        if self.headers.get('Host')!=self.server.address:return self.send_error(403)
        file=urlsplit(self.path).path.lstrip('/') or 'index.html'
        if file=='status':
            with lock:self.send_json(dict(status,available={p:[x.exists() for x in paths(p)] for p in PRESETS}))
            return
        if file not in ('index.html','lab.js','checkpoints.js','results.js','inference.js','style.css'):
            return self.send_error(404)
        self.start_response({'.js':'text/javascript','.css':'text/css','.html':'text/html'}[Path(file).suffix]+'; charset=utf-8')
        self.wfile.write((ROOT/file).read_bytes())

    def do_POST(self):
        if (self.headers.get('Origin')!='http://'+self.server.address or
            self.headers.get('Host')!=self.server.address or self.headers.get('X-KiteLab')!='1'):
            return self.send_error(403)
        size=int(self.headers.get('Content-Length',0))
        if size>1500000:return self.send_error(413)
        try:
            d=json.loads(self.rfile.read(size))
            preset=d['preset']
            if preset not in PRESETS:raise ValueError('Unknown preset')
            if self.path=='/pause':
                stop.set();return self.send_json({'ok':True})
            if self.path=='/train':
                steps=int(d['steps'])
                if not 1<=steps<=5000:raise ValueError('Choose 1 to 5000 updates.')
                with lock:
                    if status['state']=='training':raise ValueError('Already training')
                    status.clear()
                    status.update(state='training',step=0,steps=steps,preset=preset)
                    stop.clear()
                    threading.Thread(target=worker,args=(preset,steps,d['resume'],d['text']),daemon=True).start()
                return self.send_json({'ok':True})
            if self.path not in ('/generate','/practice'):return self.send_error(404)
            file=paths(preset)[0] if d.get('practice') or self.path=='/practice' else ROOT/f'model-{preset}.pt'
            net,tok,state=load(file)
            if self.path=='/practice':
                info={k:v for k,v in state.items() if k!='weights'}
                return self.send_json(dict(weights=pack(net),info=info))
            if d.get('quant'):net=int8_model(net)
            ids=prompt(tok,d['text'],state['chat'],d.get('history',[]),d.get('system',''))
            params=dict(temp=float(d['temp']),limit=min(200,int(d['limit'])),seed=int(d['seed']),
                        cached=d['cached'],top_k=int(d['k']),top_p=float(d['p']))
            self.start_response('application/x-ndjson')
            for token,text in generate(net,tok,ids,**params):
                self.wfile.write((json.dumps([token,text])+'\n').encode())
                self.wfile.flush()
        except (ConnectionResetError,BrokenPipeError):pass
        except Exception as exc:self.send_json({'error':str(exc)},400)

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.address='127.0.0.1:'+str(server.server_port)
    url='http://'+server.address+'/'
    print('KiteLab',VERSION,url,'  Press Ctrl+C to stop.',flush=True)
    if '--no-browser' not in sys.argv:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:stop.set()
    finally:server.server_close()

