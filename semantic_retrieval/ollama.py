"""Audited bounded Ollama transport using the project's existing API conventions.

Reuses existing alpha compositing. Identity-specific request_identity cannot be
used here because it hardcodes the identity output schema and prompt validation.
"""
import base64
import json
from pathlib import Path
import time
import urllib.request
import urllib.error
import sys
import hashlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/python'))


def unique_json_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON object key in model response: '+key)
        result[key]=value
    return result


class OllamaJSONClient:
    def __init__(self, config, attempts=2, timeout=None, transport=None):
        self.config=dict(config)
        if not self.config.get('base_url') or not self.config.get('model'):
            raise ValueError('Existing model base_url and model configuration required')
        if attempts not in {1,2,3}:
            raise ValueError('Use one to three bounded attempts')
        self.attempts=attempts
        self.timeout=timeout or config.get('timeout_seconds',180)
        self.transport=transport or urllib.request.urlopen
        self.model_version=None

    def resolve_version(self):
        if self.model_version is not None:return self.model_version
        try:
            request=urllib.request.Request(self.config['base_url'].rstrip('/')+'/api/tags')
            with self.transport(request,timeout=min(self.timeout,20)) as response:data=json.loads(response.read().decode())
            row=next((m for m in data.get('models',[]) if m.get('name')==self.config['model']),None)
            self.model_version={'name':self.config['model'],'digest':row.get('digest') if row else None,'details':row.get('details') if row else None}
        except Exception as error:
            self.model_version={'name':self.config['model'],'digest':None,'version_lookup_error':str(error)}
        return self.model_version

    def request(self, system, user, schema, images, audit_folder, validator, max_reply=None):
        audit_folder=Path(audit_folder);audit_folder.mkdir(parents=True,exist_ok=True)
        explicit_reply_cap=max_reply is not None or 'reranking_max_reply_tokens' in self.config
        context=int(self.config.get('context_length',4096))
        requested_reply=int(max_reply or self.config.get('reranking_max_reply_tokens',700))
        # Scale the default comparative reply allowance with candidate count.
        # Explicit user caps still win. The existing context remains unchanged.
        if max_reply is None and 'reranking_max_reply_tokens' not in self.config:
            try:
                protocol=json.loads(user)
                if protocol.get('reply_protocol') in {'concise-ranking-v2','candidate-map-ranking-v3','candidate-map-reasons-v4','candidate-map-decision-reasons-v5'}:
                    requested_reply=max(requested_reply,200+140*len(protocol.get('candidates',[])))
            except (ValueError,TypeError,AttributeError):
                pass
        max_reply=requested_reply
        if context<512 or max_reply<1:
            raise ValueError('Invalid context/reply configuration')
        message={'role':'user','content':user}
        if images:
            from image_inputs import opaque_rgb
            from PIL import Image
            from io import BytesIO
            encoded=[]
            for descriptor in images:
                path=descriptor['path'] if isinstance(descriptor,dict) else descriptor
                content=Path(path).read_bytes()
                if isinstance(descriptor,dict) and hashlib.sha256(content).hexdigest()!=descriptor['sha256']:
                    raise ValueError('Appearance image changed after indexing')
                with Image.open(BytesIO(content)) as image:
                    # Strip filenames/EXIF/text chunks. Cap image resolution consistently.
                    image=opaque_rgb(image);image.thumbnail((512,512));buffer=BytesIO();image.save(buffer,format='PNG')
                encoded.append(base64.b64encode(buffer.getvalue()).decode('ascii'))
            message['images']=encoded
        input_estimate=(len(system.encode())+len(user.encode())+1)//2+len(images)*512+256
        # Bound only the output allowance. Candidate/evidence input is never pruned.
        max_reply=min(requested_reply,context-input_estimate)
        estimated=input_estimate+max_reply
        payload={'model':self.config['model'],'messages':[{'role':'system','content':system},message],
            'format':schema,'stream':False,'keep_alive':'30m',
            'options':{'num_ctx':context,'num_predict':max_reply,'temperature':0,'seed':0}}
        (audit_folder/'request.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
        if max_reply<128:
            raise ValueError(f'Context budget exceeded (input estimate {input_estimate}, context {context}, minimum 128 reply tokens). No candidates/evidence were truncated. Reduce explicit top_k or evidence/image configuration.')
        version=self.resolve_version()
        errors=[]
        for attempt in range(1,self.attempts+1):
            # Save the exact payload separately if a retry changes its allowance.
            (audit_folder/f'attempt-{attempt}-request.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
            audit={'attempt':attempt,'estimated_tokens':estimated,'requested_reply_limit':requested_reply,'effective_reply_limit':max_reply,'timeout_seconds':self.timeout,'max_attempts':self.attempts}
            started=time.perf_counter()
            try:
                request=urllib.request.Request(self.config['base_url'].rstrip('/')+'/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                with self.transport(request,timeout=self.timeout) as response:
                    body=response.read().decode('utf-8')
                audit['raw_http_body']=body
                raw=json.loads(body);audit['raw_response']=raw
                if raw.get('model') and raw['model']!=self.config['model']:
                    raise ValueError('Server returned a different model. No fallback permitted.')
                if not raw.get('done') or raw.get('done_reason')=='length':
                    raise ValueError('Incomplete/truncated model response')
                prompt_tokens=raw.get('prompt_eval_count');reply_tokens=raw.get('eval_count')
                if prompt_tokens is not None and reply_tokens is not None and prompt_tokens+reply_tokens>context:
                    raise ValueError('Reported token counts exceed configured context. Complete input retention is unverified.')
                answer=validator(json.loads(raw.get('message',{}).get('content',''),object_pairs_hook=unique_json_object))
                audit['valid']=True
                return answer,{'attempts':attempt,'latency_seconds':time.perf_counter()-started,'prompt_tokens':prompt_tokens,
                    'reply_tokens':reply_tokens,'returned_model':raw.get('model'),'configured_model':self.config['model'],
                    'base_url':self.config['base_url'],'errors_before_success':errors,
                    'model_version':version,
                    'context_window':context,'input_retention':'token totals checked when supplied; server internal truncation cannot be independently proved'}
            except Exception as error:
                audit['error']=str(error);errors.append(str(error))
                if attempt==self.attempts:
                    raise RuntimeError('Ollama reranking failed: '+' | '.join(errors)) from error
                if 'Incomplete/truncated model response' in str(error):
                    ceiling=context-input_estimate
                    if explicit_reply_cap:
                        ceiling=min(ceiling,requested_reply)
                    grown=min(ceiling,max(max_reply+256,max_reply*2))
                    if grown<=max_reply:
                        raise RuntimeError('Ollama reply was truncated and no reply budget remains. Reduce candidate groups.') from error
                    max_reply=grown
                    payload['options']['num_predict']=max_reply
                    estimated=input_estimate+max_reply
            finally:
                audit['elapsed_seconds']=time.perf_counter()-started
                (audit_folder/f'attempt-{attempt}.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
            time.sleep(min(attempt,2))
