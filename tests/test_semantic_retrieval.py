"""Retrieval mechanics and mocked reranking. Fixtures do not measure real Gemma accuracy."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import threading
import urllib.request
import urllib.error
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from semantic_retrieval.store import SemanticStore,encode_vector,decode_vector
from semantic_retrieval.retrieval import rank_vectors,retrieve_objects
from semantic_retrieval.features import feature,geometry_from_mesh,uv_appearance,spatial_from_bounds
from semantic_retrieval.evidence import build_evidence,opaque_id
from semantic_retrieval.rerank import validate_ranking
from semantic_retrieval.ollama import OllamaJSONClient
from semantic_retrieval.service import SemanticSearchService
from semantic_retrieval.indexing import index_manifest,validate_manifest,import_unity_bundle,crop_exported_uv
from semantic_retrieval.evaluation import metrics_for_ranking,aggregate,evaluate


class Encoder:
    model_id='fixture-model';dimension=2;specification={'checkpoint':'fixture-v1'}
    def __init__(self):self.image_calls=0
    def encode_text(self,text):return np.array([1.,0.])
    def encode_images(self,paths):self.image_calls+=len(paths);return np.tile([1.,0.],(len(paths),1))


class MockGemma:
    """Explicit simulation: choose tallest candidate. Not actual LLM reasoning."""
    def __init__(self,status='possible_match',fail=False):self.status=status;self.fail=fail;self.inputs=[]
    def request(self,system,user,schema,images,audit_folder,validator):
        if self.fail:raise TimeoutError('simulated unavailable')
        data=json.loads(user);self.inputs.append(data)
        candidates=sorted(data['candidates'],key=lambda c:-c['evidence'].get('geometry',{}).get('bounds_m',{}).get('value',[0,0,0])[1])
        rows=[]
        for c in candidates:
            refs=c['evidence'].get('geometry',{}).get('bounds_m',{}).get('evidence_refs',c.get('clip',{}).get('evidence_refs',[]))
            rows.append({'object_id':c['object_id'],'supporting_evidence':['Supplied dimensions'] if refs else [],'contradicting_or_missing_evidence':[],'evidence_refs':refs})
        answer={'ranked_candidates':rows,'best_match_object_id':rows[0]['object_id'] if self.status=='possible_match' else None,'status':self.status,'uncertainties':['Mocked response, not real-model accuracy']}
        if 'candidate_assessments' in schema['properties']:
            answer.pop('ranked_candidates')
            answer['candidate_assessments']={row['object_id']:{'rank':i,'ranking_reason':'Mock reason, not real-model accuracy',**{k:v for k,v in row.items() if k not in {'object_id','supporting_evidence'}}} for i,row in enumerate(rows,1)}
            answer['decision']='possible_match:'+answer.pop('best_match_object_id') if self.status=='possible_match' else self.status
            answer.pop('best_match_object_id',None);answer.pop('status')
        return validator(answer),{'latency_seconds':0.001,'returned_model':'mock'}


def raw_response(value):
    return io.BytesIO(json.dumps(value).encode())


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.store=SemanticStore(':memory:');self.encoder=Encoder()
        self.store.register_model(self.encoder.model_id,2,self.encoder.specification)
        for oid,height,vector in [('pot',.15,[1,.05]),('bin',.65,[.8,.4])]:
            self.store.put_object('scene',oid,'explicit_stable_id')
            geometry={'bounds_m':feature([.3,height,.3],'mesh_geometry','fixture dimensions','measured',['raw-mesh-'+oid]),
                'center_m':feature([0,height/2,0],'mesh_geometry','fixture center','measured',['raw-mesh-'+oid]),
                'coordinate_space':feature('world','mesh_geometry','fixture frame','measured',['raw-mesh-'+oid])}
            self.store.put_evidence('scene',oid,{'geometry':geometry},{'name':'SECRET_'+oid,'ground_truth':'NEVER_SEND'})
            self.store.put_embedding('scene',oid,self.encoder.model_id,'v0','sha-'+oid,'private/'+oid+'.png',vector)

    def tearDown(self):self.store.close();self.temp.cleanup()
    def service(self,client=None):return SemanticSearchService(self.store,self.encoder,client,self.folder/'runs')
    def candidates(self):return retrieve_objects(self.store,self.encoder,'trash bin','scene')
    def public(self):return build_evidence(self.store,self.candidates(),'B')

    def test_float32_roundtrip(self):
        blob=encode_vector([3,4]);self.assertEqual(len(blob),8)
        np.testing.assert_allclose(decode_vector(blob,2),[.6,.8])
    def test_zero_embedding_rejected(self):
        with self.assertRaises(ValueError):encode_vector([0,0])
    def test_nan_embedding_rejected(self):
        with self.assertRaises(ValueError):encode_vector([1,float('nan')])
    def test_corrupt_blob_rejected(self):
        with self.assertRaises(ValueError):decode_vector(b'123',2)
    def test_dtype_rejected(self):
        with self.assertRaises(ValueError):decode_vector(b'0'*8,2,'float64')
    def test_dimension_rejected(self):
        with self.assertRaises(ValueError):self.store.put_embedding('scene','pot',self.encoder.model_id,'bad','x','x',[1,0,0])
    def test_model_collision_rejected(self):
        with self.assertRaises(ValueError):self.store.register_model(self.encoder.model_id,3,{'checkpoint':'other'})
    def test_unknown_identity_can_be_stored(self):
        self.assertIsNone(self.store.objects('scene')[0]['accepted_category'])
        self.assertEqual(self.store.objects('scene')[0]['identity_status'],'unknown')
    def test_embeddings_immutable(self):
        with self.assertRaises(ValueError):self.store.put_embedding('scene','pot',self.encoder.model_id,'v0','changed','x',[1,0])
    def test_evidence_versions_retained(self):
        self.store.put_evidence('scene','pot',{}, {'new':True})
        count=self.store.connection.execute('SELECT count(*) FROM sr_evidence WHERE object_id=?',('pot',)).fetchone()[0]
        self.assertEqual(count,2)
    def test_additive_migration_preserves_existing_tables(self):
        path=self.folder/'existing.sqlite';db=sqlite3.connect(path);db.execute('CREATE TABLE legacy_objects(id TEXT)');db.execute('INSERT INTO legacy_objects VALUES (?)',('keep',));db.commit();db.close()
        store=SemanticStore(path);store.migrate()
        self.assertEqual(store.connection.execute('SELECT * FROM legacy_objects').fetchone()[0],'keep');store.close()
    def test_exact_cosine_ranking(self):
        results=self.candidates();self.assertEqual([r['object_id'] for r in results],['pot','bin'])
        self.assertAlmostEqual(results[0]['clip_similarity'],1/np.sqrt(1+.05**2),places=6)
    def test_multiple_views(self):
        self.store.put_embedding('scene','pot',self.encoder.model_id,'v1','b','b',[0,1])
        self.assertEqual(next(r for r in self.candidates() if r['object_id']=='pot')['view_count'],2)
    def test_both_aggregation_formulas(self):
        rows=[{'scene_id':'s','object_id':'o','view_id':'a','vector':[1,0]}, {'scene_id':'s','object_id':'o','view_id':'b','vector':[0,1]}]
        self.assertAlmostEqual(rank_vectors([1,0],rows,'mean_similarity')[0]['clip_similarity'],.5)
        self.assertAlmostEqual(rank_vectors([1,0],rows,'mean_embedding')[0]['clip_similarity'],1/np.sqrt(2),places=6)
    def test_scene_filter(self):
        self.store.put_object('other','pot','explicit_stable_id');self.store.put_embedding('other','pot',self.encoder.model_id,'v0','c','c',[1,0])
        self.assertEqual(len(retrieve_objects(self.store,self.encoder,'bin','scene')),2)
        self.assertEqual(len(retrieve_objects(self.store,self.encoder,'bin')),3)
    def test_topk_and_all(self):
        self.assertEqual(len(retrieve_objects(self.store,self.encoder,'bin','scene',1)),1)
        self.assertEqual(len(retrieve_objects(self.store,self.encoder,'bin','scene',None)),2)
    def test_checkpoint_mismatch(self):
        with self.assertRaises(ValueError):retrieve_objects(self.store,self.encoder,'bin',model_id='other')
    def test_invalid_topk(self):
        with self.assertRaises(ValueError):retrieve_objects(self.store,self.encoder,'bin',top_k=0)
    def test_empty_query(self):
        with self.assertRaises(ValueError):self.service().search_semantic_objects(' ')
    def test_anonymization_and_allowlist(self):
        evidence=self.store.evidence('scene','pot')['features']
        evidence['geometry']['shape']=feature('SECRET_CATEGORY','mesh_geometry','source','measured',['SECRET_PATH'])
        evidence['interactions']={'supported_interactions':[{
            'method':'Brew_SECRET','controller':'SECRET_CLASS','interaction_id':'secret',
            'execution_paths':[{'preconditions':['SECRET_ready == true'],
                'immediate_effects':[{'field':'SECRET_state','operation':'=','expression':'2'}]}]
        }],'possible_interactions':[]}
        evidence['context']={'neighbours':feature([{'object_id':'bin','identity':'SECRET_NEIGHBOUR','aabb_gap_m':.1}],'scene_bounds','x','derived',['SECRET_REF'])}
        self.store.put_evidence('scene','pot',evidence,{'name':'SECRET_NAME','tag':'SECRET_TAG'})
        public,private=build_evidence(self.store,self.candidates(),'E')
        self.assertNotIn('SECRET',json.dumps(public));self.assertNotIn('Brew',json.dumps(public))
        self.assertIn('SECRET',json.dumps(private))
    def test_ablations(self):
        for mode,allowed in [('A',set()),('B',{'geometry'}),('C',{'geometry','appearance'}),('D',{'geometry','appearance','context'}),('E',{'geometry','appearance','context','interactions'})]:
            public,_=build_evidence(self.store,self.candidates(),mode)
            self.assertTrue(all(set(c['evidence'])<=allowed for c in public['candidates']))
    def test_independent_source_toggle(self):
        public,_=build_evidence(self.store,self.candidates(),'E',enabled_sources=['context'])
        self.assertTrue(all('geometry' not in c['evidence'] for c in public['candidates']))
    def test_hide_scores_and_rank_order(self):
        candidates=self.candidates()
        a,_=build_evidence(self.store,candidates,'B',False);b,_=build_evidence(self.store,list(reversed(candidates)),'B',False)
        self.assertEqual(a,b);self.assertTrue(all('clip' not in c for c in a['candidates']))
    def test_missing_appearance_partial_metadata(self):
        public,_=build_evidence(self.store,self.candidates(),'C')
        self.assertTrue(all('appearance' not in c['evidence'] for c in public['candidates']))
    def test_hidden_rgb_not_sampled(self):
        path=self.folder/'mask.png';image=Image.new('RGBA',(10,10),(0,255,0,0));image.putpixel((0,0),(255,0,0,255));image.save(path)
        appearance,_=uv_appearance([{'path':path}],'uv')
        np.testing.assert_allclose(appearance['dominant_colors']['value'][0]['rgb_0_1'],[1,0,0])
    def test_material_tint_applied_to_texture_sample(self):
        path=self.folder/'tint.png';Image.new('RGBA',(2,2),(255,255,255,255)).save(path)
        appearance,_=uv_appearance([{'path':path,'tint':[.5,.25,0,1]}],'uv')
        np.testing.assert_allclose(appearance['dominant_colors']['value'][0]['rgb_0_1'],[.5,.25,0])
    def test_hollow_not_inferred_from_box(self):
        geometry=geometry_from_mesh({'vertices':[[0,0,0],[1,1,1],[0,1,0]]},'mesh')
        self.assertEqual(geometry['hollow_interior']['status'],'unavailable')
        self.assertEqual(spatial_from_bounds({'a':geometry}),{})
    def test_mock_bin_pot_reordering(self):
        result=self.service(MockGemma()).search_semantic_objects('trash bin','scene',evidence_mode='B')
        self.assertEqual(result['initial_results'][0]['object_id'],'pot')
        self.assertEqual(result['reranked_results'][0]['object_id'],'bin')
        self.assertEqual(result['best_match']['status'],'possible_match')
    def test_uncertain_abstains(self):
        result=self.service(MockGemma('uncertain')).search_semantic_objects('bin','scene',evidence_mode='B')
        self.assertIsNone(result['best_match']['object_id']);self.assertEqual(result['reranking_stage'],'complete')
    def test_no_match_abstains(self):
        result=self.service(MockGemma('no_match')).search_semantic_objects('bin','scene',evidence_mode='B')
        self.assertIsNone(result['best_match']['object_id'])
    def test_unavailable_preserves_baseline(self):
        result=self.service(MockGemma(fail=True)).search_semantic_objects('bin','scene',evidence_mode='B')
        self.assertEqual(result['reranking_stage'],'unavailable');self.assertEqual(result['reranked_results'],[])
        self.assertEqual(result['initial_results'][0]['object_id'],'pot')
    def test_baseline_never_calls_gemma(self):
        result=self.service(MockGemma(fail=True)).search_semantic_objects('bin','scene',evidence_mode='A')
        self.assertEqual(result['reranking_stage'],'not_requested')
    def valid_answer(self):
        public,private=self.public();rows=[]
        for c in public['candidates']:
            ref=c['evidence']['geometry']['bounds_m']['evidence_refs']
            rows.append({'object_id':c['object_id'],'supporting_evidence':['Measured bounds'],'contradicting_or_missing_evidence':[],'evidence_refs':ref})
        return {'ranked_candidates':rows,'best_match_object_id':rows[0]['object_id'],'status':'possible_match','uncertainties':[]},public,private
    def test_valid_gemma_schema(self):
        a,p,m=self.valid_answer();self.assertEqual(validate_ranking(a,p['candidates'],m['evidence_references']),a)
    def test_fabricated_object_id(self):
        a,p,m=self.valid_answer();a['ranked_candidates'][0]['object_id']='invented'
        with self.assertRaises(ValueError):validate_ranking(a,p['candidates'],m['evidence_references'])
    def test_invented_evidence_reference(self):
        a,p,m=self.valid_answer();a['ranked_candidates'][0]['evidence_refs']=['fake']
        with self.assertRaises(ValueError):validate_ranking(a,p['candidates'],m['evidence_references'])
    def test_other_object_evidence_reference(self):
        a,p,m=self.valid_answer();a['ranked_candidates'][0]['evidence_refs']=a['ranked_candidates'][1]['evidence_refs']
        with self.assertRaises(ValueError):validate_ranking(a,p['candidates'],m['evidence_references'])
    def test_duplicate_missing_rank_ids(self):
        a,p,m=self.valid_answer();a['ranked_candidates']=a['ranked_candidates'][:1]
        with self.assertRaises(ValueError):validate_ranking(a,p['candidates'],m['evidence_references'])
    def test_uncertain_cannot_select(self):
        a,p,m=self.valid_answer();a['status']='uncertain'
        with self.assertRaises(ValueError):validate_ranking(a,p['candidates'],m['evidence_references'])
    def test_bounded_timeout(self):
        calls=[]
        def transport(request,**kw):
            if request.get_method()=='GET':return raw_response({'models':[]})
            calls.append(1);raise TimeoutError('timeout')
        client=OllamaJSONClient({'model':'fixture','base_url':'http://example.invalid','context_length':4096},attempts=1,transport=transport)
        with self.assertRaises(RuntimeError):client.request('system','data',{},[],self.folder/'timeout',lambda a:a)
        self.assertEqual(len(calls),1)
    def test_malformed_json_retries_are_audited(self):
        calls=[]
        def transport(request,**kw):
            if request.get_method()=='GET':return raw_response({'models':[{'name':'fixture','digest':'digest-v1'}]})
            calls.append(1)
            return raw_response({'model':'fixture','done':True,'message':{'content':'not json' if len(calls)==1 else '{"ok":true}'}})
        client=OllamaJSONClient({'model':'fixture','base_url':'http://example.invalid','context_length':4096},attempts=2,transport=transport)
        answer,meta=client.request('system','data',{},[],self.folder/'retry',lambda a:a)
        self.assertTrue(answer['ok']);self.assertEqual(meta['attempts'],2);self.assertEqual(meta['model_version']['digest'],'digest-v1')
        self.assertTrue((self.folder/'retry/attempt-1.json').exists())
    def test_context_limit_stops_without_request(self):
        calls=[]
        client=OllamaJSONClient({'model':'fixture','base_url':'http://example.invalid','context_length':512},transport=lambda *a,**k:calls.append(1))
        with self.assertRaises(ValueError):client.request('x'*2000,'data',{},[],self.folder/'budget',lambda a:a)
        self.assertEqual(calls,[]);self.assertTrue((self.folder/'budget/request.json').exists())
    def test_multirelevant_metrics(self):
        m=metrics_for_ranking(['a','c','b'],{'a','b'},['a','c','b'])
        self.assertEqual(m['recall_at_1'],.5);self.assertEqual(m['recall_at_5'],1);self.assertEqual(m['mrr'],1)
        self.assertEqual(metrics_for_ranking(['x','a'],{'a'})['mrr'],.5)
    def test_candidate_recall_separate(self):
        self.assertEqual(metrics_for_ranking(['pot'],{'bin'},['pot'])['candidate_recall_before_reranking'],0)
    def test_ground_truth_never_sent_to_inference(self):
        client=MockGemma();service=self.service(client)
        dataset={'queries':[{'query_id':'q','scene_id':'scene','query':'bin','relevant_object_ids':['bin'],'split':'test','visually_ambiguous':True,'ground_truth_label':'SECRET_GT'}]}
        summary=evaluate(service,dataset,[{'name':'B','evidence_mode':'B'}],self.folder/'eval')
        self.assertNotIn('SECRET_GT',json.dumps(client.inputs));self.assertNotIn('relevant_object_ids',json.dumps(client.inputs))
        self.assertEqual(summary['B']['hit_at_1'],1)
    def manifest(self):
        Image.new('RGB',(16,16),'red').save(self.folder/'view.png')
        value={'scene_id':'new-scene','id_scope':'explicit_stable_id','objects':[{'object_id':'obj-new','images':[{'view_id':'v0','path':'view.png'}],'features':{},'ground_truth':'SECRET_GT'}]}
        path=self.folder/'manifest.json';path.write_text(json.dumps(value));return path,value
    def test_index_id_association_and_no_regeneration(self):
        path,_=self.manifest();a=index_manifest(self.store,path,self.encoder,True);b=index_manifest(self.store,path,self.encoder,True)
        self.assertEqual(a['new_embeddings'],1);self.assertEqual(b['new_embeddings'],0);self.assertEqual(self.encoder.image_calls,1)
    def test_runtime_numeric_ids_rejected(self):
        _,value=self.manifest();value['objects'][0]['object_id']='1234'
        with self.assertRaises(ValueError):validate_manifest(value,self.folder)
    def test_export_path_escape_rejected(self):
        _,value=self.manifest();value['objects'][0]['images'][0]['path']='../outside.png'
        with self.assertRaises(ValueError):validate_manifest(value,self.folder)
    def test_appearance_image_tampering_rejected(self):
        path,value=self.manifest();value['objects'][0]['uv_texture_crops']=[{'path':'view.png'}];path.write_text(json.dumps(value))
        index_manifest(self.store,path)
        Image.new('RGB',(16,16),'blue').save(self.folder/'view.png')
        with self.assertRaises(ValueError):build_evidence(self.store,[{'scene_id':'new-scene','object_id':'obj-new'}],'C',False,True)
    def test_metadata_only_uses_all_objects_without_clip(self):
        result=SemanticSearchService(self.store,None,MockGemma(),self.folder/'metadata').search_semantic_objects('bin','scene',retrieval_mode='metadata_only',evidence_mode='B')
        self.assertEqual(result['initial_results'],[]);self.assertEqual(len(result['candidate_pool']),2)
    def test_api_flags_require_booleans(self):
        with self.assertRaises(ValueError):self.service().search_semantic_objects('bin',include_images='false')
    def test_empty_registry_returns_no_candidates(self):
        store=SemanticStore(':memory:')
        result=SemanticSearchService(store,Encoder(),audit_root=self.folder/'empty').search_semantic_objects('bin',evidence_mode='A')
        self.assertEqual(result['initial_results'],[]);self.assertEqual(result['reranking_stage'],'no_candidates');store.close()
    def test_future_database_version_rejected_before_altering_schema(self):
        path=self.folder/'future.sqlite';db=sqlite3.connect(path);db.execute('CREATE TABLE sr_migrations(version INTEGER)');db.execute('INSERT INTO sr_migrations VALUES (99)');db.commit();db.close()
        with self.assertRaises(ValueError):SemanticStore(path)
        db=sqlite3.connect(path);self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='sr_objects'").fetchone());db.close()
    def test_no_relevant_objects_metrics_are_undefined_not_success(self):
        self.assertIsNone(metrics_for_ranking(['a'],[])['recall_at_1'])
    def test_held_out_scene_overlap_rejected(self):
        dataset={'queries':[{'query_id':'a','scene_id':'scene','query':'bin','relevant_object_ids':['bin'],'split':'train'}, {'query_id':'b','scene_id':'scene','query':'bin','relevant_object_ids':['bin'],'split':'test'}]}
        with self.assertRaises(ValueError):evaluate(self.service(MockGemma()),dataset,[{'name':'A','evidence_mode':'A'}],self.folder/'overlap')
    def test_reply_allowance_is_bounded_without_pruning_evidence(self):
        payloads=[]
        def transport(request,**kw):
            if request.get_method()=='GET':return raw_response({'models':[]})
            payloads.append(json.loads(request.data));return raw_response({'done':True,'message':{'content':'{}'}})
        client=OllamaJSONClient({'model':'fixture','base_url':'http://example.invalid','context_length':1500},attempts=1,transport=transport)
        user='x'*1200;client.request('system',user,{},[],self.folder/'reply-limit',lambda a:a)
        self.assertEqual(payloads[0]['messages'][1]['content'],user);self.assertLessEqual(payloads[0]['options']['num_predict'],700)
    def test_image_api_sends_pixels_not_windows_paths(self):
        path=self.folder/'SECRET_FILENAME.png';Image.new('RGBA',(8,8),(255,0,0,100)).save(path)
        payloads=[]
        def transport(request,**kw):
            if request.get_method()=='GET':return raw_response({'models':[]})
            payloads.append(json.loads(request.data));return raw_response({'done':True,'message':{'content':'{}'}})
        client=OllamaJSONClient({'model':'fixture','base_url':'http://example.invalid','context_length':4096},attempts=1,transport=transport)
        client.request('system','data',{},[{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}],self.folder/'images',lambda a:a)
        self.assertNotIn('SECRET_FILENAME',json.dumps(payloads));self.assertTrue(payloads[0]['messages'][1]['images'])
    def test_optional_local_http_search_api(self):
        from semantic_retrieval.http_api import create_server
        path=self.folder/'http.sqlite';store=SemanticStore(path);store.put_object('scene','obj','explicit_stable_id');store.close()
        server=create_server(path,Encoder(),None,self.folder/'http-audit',port=0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            request=urllib.request.Request('http://127.0.0.1:'+str(server.server_port)+'/search',data=json.dumps({'query':'bin','evidence_mode':'A'}).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request,timeout=10) as response:data=json.load(response)
            self.assertEqual(data['initial_results'],[]);self.assertEqual(data['reranking_stage'],'no_candidates')
        finally:server.shutdown();server.server_close();thread.join(timeout=3)
    def unity_bundle(self):
        root=self.folder/'bundle';(root/'uv').mkdir(parents=True);(root/'textures').mkdir()
        Image.new('RGBA',(16,16),(40,90,120,255)).save(root/'textures/decoded.png')
        Image.new('RGB',(16,16),'gray').save(root/'view.png')
        oid='GlobalObjectId_V1-2-fixture-123-0'
        mesh={'name':'SECRET_MESH','globalObjectID':oid,'vertices':[[0,0,0],[1,1,1],[0,1,0]],'uv':[{'x':0,'y':0},{'x':1,'y':0},{'x':0,'y':1}],
            'submeshes':[{'materialIndex':0,'topology':'Triangles','material':'SECRET_MAT','triangles':[0,1,2],
                'textureProperty':'_MainTex','texturePath':'Assets/SECRET_ATLAS.png','textureScale':{'x':1,'y':1},'textureOffset':{'x':0,'y':0},
                'baseTextureSelection':'Known shader convention, assumes UV0.',
                'textures':[{'property':'_MainTex','wrapU':'Repeat','wrapV':'Repeat'}]}]}
        (root/'uv/mesh.json').write_text(json.dumps(mesh));(root/'uv/manifest.json').write_text(json.dumps({'objects':[{'globalObjectID':oid,'file':'mesh.json'}]}))
        bundle={'scene':'Assets/SECRET_SCENE.unity','objects':[{'objectID':oid,'name':'SECRET_OBJECT','size':[1,1,1],'center':[0,.5,0],'meshIDs':[oid],'views':[{'file':'view.png'}]}],
            'textures':[{'assetPath':'Assets/SECRET_ATLAS.png','file':'textures/decoded.png'}]}
        (root/'bundle.json').write_text(json.dumps(bundle));return root,bundle,mesh,oid
    def test_existing_unity_bundle_and_uv_crop_adapter(self):
        root,_,_,oid=self.unity_bundle()
        path=import_unity_bundle(root/'bundle.json',root/'retrieval-manifest.json')
        summary=index_manifest(self.store,path)
        self.assertEqual(summary['objects'],1)
        stored=self.store.evidence(summary['scene_id'],oid)
        self.assertTrue(stored['features']['appearance']['dominant_colors'])
        public,_=build_evidence(self.store,[{'scene_id':summary['scene_id'],'object_id':oid}],'D',False)
        self.assertNotIn('SECRET',json.dumps(public))
    def test_missing_exported_texture_remains_partial(self):
        root,bundle,_,oid=self.unity_bundle();bundle['textures']=[];(root/'bundle.json').write_text(json.dumps(bundle))
        path=import_unity_bundle(root/'bundle.json',root/'retrieval-manifest.json')
        manifest=json.loads(path.read_text());self.assertEqual(manifest['objects'][0]['uv_texture_crops'],[])
        self.assertTrue(manifest['objects'][0]['limitations'])
    def test_mixed_uv_wrap_not_guessed(self):
        root,_,mesh,_=self.unity_bundle();mesh['submeshes'][0]['textures'][0]['wrapV']='Clamp';(root/'uv/mesh.json').write_text(json.dumps(mesh))
        crops,limits=crop_exported_uv(root/'uv/mesh.json',root,root/'out',{'Assets/SECRET_ATLAS.png':'textures/decoded.png'})
        self.assertEqual(crops,[]);self.assertTrue(limits)


@unittest.skipUnless(importlib.util.find_spec('onnxruntime') and (ROOT/'model/vision_model_quantized.onnx').exists(),'Local ONNX environment/model required')
class RealClipTests(unittest.TestCase):
    def test_new_embeddings_match_existing_classification(self):
        from semantic_retrieval.clip_adapter import ExistingClipEncoder
        from clip_onnx import ClipONNX
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'view.png';Image.new('RGB',(80,60),'green').save(path)
            encoder=ExistingClipEncoder(ROOT/'model');images=encoder.encode_images([path]);text=encoder.encode_text('a potted plant')
            runtime=ClipONNX(ROOT/'model',{'categories':['plant'],'prompts_by_category':{'plant':['a potted plant']}})
            scores,_=runtime.predict_views([path])
            self.assertEqual(images.shape,(1,512));self.assertAlmostEqual(float(np.linalg.norm(images[0])),1,places=5)
            self.assertAlmostEqual(float(images[0]@text),scores[0]['plant'],places=6)
            with self.assertRaises(ValueError):encoder.encode_text('word '*100)


if __name__=='__main__':unittest.main()
