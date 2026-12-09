"""Optional local REST adapter. Existing project has no active FastAPI service."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from .store import SemanticStore
from .service import SemanticSearchService


def create_server(db, encoder, client, audit_root, host='127.0.0.1', port=8765):
    allowed={'query','scene_id','retrieval_mode','reranking_mode','evidence_mode','top_k','model_id','aggregation','show_clip_scores','include_images','enabled_sources','group_appearance','geometry_evidence','image_representation','object_images'}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data):
            body=json.dumps(data,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path!='/health':self.reply(404,{'error':'Not found'});return
            self.reply(200,{'status':'ready','clip_model_id':encoder.model_id if encoder else None,'gemma_configured':client is not None})
        def do_POST(self):
            if self.path!='/search':self.reply(404,{'error':'Not found'});return
            store=None
            try:
                size=int(self.headers.get('Content-Length','0'))
                if size<1 or size>65536:raise ValueError('Request body must be 1..65536 bytes')
                data=json.loads(self.rfile.read(size))
                if not isinstance(data,dict) or not set(data)<=allowed:raise ValueError('Unknown search arguments')
                # Each request owns its SQLite connection. The shared encoder locks its tokenizer.
                store=SemanticStore(db)
                result=SemanticSearchService(store,encoder,client,audit_root).search_semantic_objects(**data)
                self.reply(200,result)
            except (ValueError,TypeError,KeyError) as error:self.reply(400,{'error':str(error)})
            except Exception as error:self.reply(500,{'error':str(error)})
            finally:
                if store:store.close()
    return ThreadingHTTPServer((host,port),Handler)


def serve(db, encoder, client, audit_root, host='127.0.0.1', port=8765):
    server=create_server(db,encoder,client,audit_root,host,port)
    print(f'Semantic retrieval API: http://{host}:{server.server_port}/search',flush=True)
    try:server.serve_forever()
    finally:server.server_close()
