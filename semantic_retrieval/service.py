"""Reusable API preserving the original CLIP ranking and explicit abstention."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid
from .retrieval import retrieve_objects
from .evidence import build_evidence,MODE_NAMES
from .rerank import rerank,SYSTEM_PROMPT,SCHEMA,REPLY_PROTOCOL


class SemanticSearchService:
    def __init__(self, store, encoder=None, client=None, audit_root='experiments/semantic-retrieval'):
        self.store=store;self.encoder=encoder;self.client=client;self.audit_root=Path(audit_root)

    def search_semantic_objects(self, query, scene_id=None, retrieval_mode='clip', reranking_mode='gemma',
                                evidence_mode='D', top_k=None, model_id=None, aggregation='mean_similarity',
                                show_clip_scores=True, include_images=False, enabled_sources=None, group_appearance=False,geometry_evidence='detailed',image_representation='individual',object_images='none'):
        if not isinstance(query,str) or not query.strip():raise ValueError('A nonempty query is required')
        if scene_id is not None and not isinstance(scene_id,str):raise ValueError('scene_id must be a string or null')
        if not isinstance(show_clip_scores,bool) or not isinstance(include_images,bool):raise ValueError('Evidence switches must be JSON booleans')
        if not isinstance(group_appearance,bool):raise ValueError('group_appearance must be a JSON boolean')
        if geometry_evidence not in {'basic','detailed','all'}:raise ValueError('Unknown geometry evidence profile')
        if image_representation not in {'individual','combined_5view'}:raise ValueError('Unknown image representation')
        if object_images not in {'none','combined_5view'}:raise ValueError('Unknown object image source')
        if retrieval_mode not in {'clip','metadata_only'} or reranking_mode not in {'gemma','none'}:
            raise ValueError('Unknown retrieval/reranking mode')
        mode=MODE_NAMES.get(evidence_mode,evidence_mode)
        if mode not in {'A','B','C','D','E'}:raise ValueError('Unknown evidence mode')
        if retrieval_mode=='metadata_only' and mode=='A':raise ValueError('Metadata-only requires metadata evidence')
        if retrieval_mode=='metadata_only' and top_k is not None:raise ValueError('Metadata-only uses all objects. top_k must be null.')
        started=time.perf_counter()
        folder=self.audit_root/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
        resolved_model=model_id or (self.encoder.model_id if self.encoder else None)
        if retrieval_mode=='clip' and self.encoder is not None:
            self.store.register_model(self.encoder.model_id,self.encoder.dimension,self.encoder.specification)
        config={'query':query,'scene_id':scene_id,'retrieval_mode':retrieval_mode,'reranking_mode':reranking_mode,'evidence_mode':mode,
            'top_k':top_k,'model_id':resolved_model,'aggregation':aggregation,'show_clip_scores':show_clip_scores,'include_images':include_images,'enabled_sources':enabled_sources}
        config['group_appearance']=group_appearance
        config['geometry_evidence']=geometry_evidence
        config.update(image_representation=image_representation,object_images=object_images)
        config['reply_protocol']=REPLY_PROTOCOL
        config['reranking_implementation_sha256']=hashlib.sha256((Path(__file__).parent/'rerank.py').read_bytes()).hexdigest()
        config.update(system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
            response_schema_sha256=hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest())
        fingerprint=self.store.fingerprint(resolved_model if retrieval_mode=='clip' else None,scene_id)
        config['dataset_fingerprint']=fingerprint
        (folder/'run-config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        if retrieval_mode=='clip':
            if self.encoder is None:raise ValueError('CLIP encoder is required')
            initial=retrieve_objects(self.store,self.encoder,query,scene_id,None if group_appearance else top_k,resolved_model,aggregation,image_representation)
        else:
            initial=[]
        candidates=initial if retrieval_mode=='clip' else [{'scene_id':o['scene_id'],'object_id':o['object_id']} for o in self.store.objects(scene_id)]
        grouping=None
        if group_appearance:
            if retrieval_mode!='clip':raise ValueError('Appearance grouping currently requires CLIP retrieval')
            from .grouping import collapse_candidates
            original_clip_results=initial
            candidates,grouping=collapse_candidates(store=self.store,candidates=candidates,mode=mode,enabled_sources=enabled_sources,geometry_evidence=geometry_evidence)
            if top_k is not None:
                if not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<1:raise ValueError('top_k must be positive or null')
                grouping['groups']=grouping['groups'][:top_k]
                candidates=candidates[:top_k]
            selected={(m['scene_id'],m['object_id']) for g in grouping['groups'] for m in g['members']}
            initial=[r for r in original_clip_results if (r['scene_id'],r['object_id']) in selected]
            grouping.update(full_ranked_objects=len(original_clip_results),all_comparison_groups=grouping['comparison_candidates'],
                input_candidates=len(initial),comparison_candidates=len(candidates),saved_candidate_repetitions=len(initial)-len(candidates),top_k_unit='groups')
        result={'query':query,'retrieval_model':resolved_model if retrieval_mode=='clip' else None,'initial_results':initial,
            'candidate_pool':[{'scene_id':c['scene_id'],'object_id':c['object_id']} for c in candidates],
            'reranked_results':[],'best_match':{'object_id':None,'status':'uncertain'},'uncertainties':[],
            'reranking_stage':'not_requested','dataset_fingerprint':fingerprint,'audit_folder':str(folder.resolve()),
            'config':config,'retrieval_latency_seconds':time.perf_counter()-started}
        if grouping:
            result['appearance_grouping']=grouping
            result['original_clip_results']=original_clip_results
            # Candidate recall remains measured on the original instance pool.
            result['candidate_pool']=[{'scene_id':c['scene_id'],'object_id':c['object_id']} for c in initial]
        # A CLIP-only baseline is an ordered retrieval, not an accepted identity.
        if not candidates:
            result.update(reranking_stage='no_candidates',uncertainties=['No compatible stored candidate embeddings/objects.'])
        elif reranking_mode=='none' or mode=='A':
            result['uncertainties']=['CLIP similarity ranks visual agreement, not verified identity.']
        elif self.client is None:
            result.update(reranking_stage='unavailable',uncertainties=['Gemma connection not configured. CLIP baseline retained unchanged.'])
        else:
            rerank_start=time.perf_counter()
            try:
                public,private=build_evidence(self.store,candidates,mode,show_clip_scores and retrieval_mode=='clip',include_images,enabled_sources,geometry_evidence,object_images)
                if grouping:
                    byid={(g['representative']['scene_id'],g['representative']['object_id']):g for g in grouping['groups']}
                    for alias,original in private['identity_map'].items():
                        group=byid[(original['scene_id'],original['object_id'])]
                        package=next(c for c in public['candidates'] if c['object_id']==alias)
                        package['matching_instance_count']=len(group['members'])
                        if len(group['members'])>1:
                            # A representative position is not a shared group position.
                            position=package['evidence'].get('geometry',{}).pop('center_m',None)
                            if position:
                                for ref in position.get('evidence_refs',[]):
                                    private['evidence_references'].pop(ref,None)
                    public['limits'].append('Each candidate is a representative of matching exported appearance and equal active evidence. A group can have multiple instances. Selecting it does not establish a unique instance.')
                result.update(rerank(query,public,private,self.client,folder/'gemma'))
                if grouping:
                    from .grouping import expand_group_ranking
                    expand_group_ranking(result,grouping)
                result['reranking_stage']='complete'
            except Exception as error:
                result.update(reranking_stage='unavailable',reranking_error=str(error),uncertainties=['Gemma reranking unavailable or invalid. Original CLIP baseline retained. No replacement ranking fabricated.'])
            result['reranking_latency_seconds']=time.perf_counter()-rerank_start
        if self.store.fingerprint(resolved_model if retrieval_mode=='clip' else None,scene_id)!=fingerprint:
            raise RuntimeError('Dataset changed during query. Result is not a controlled comparison.')
        result['end_to_end_latency_seconds']=time.perf_counter()-started
        (folder/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        return result
