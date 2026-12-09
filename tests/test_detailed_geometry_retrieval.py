"""Detailed analysis is measured/heuristic evidence, never a category label."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from semantic_retrieval.evidence import analysis_value,build_evidence
from semantic_retrieval.features import feature
from semantic_retrieval.geometry_enrichment import enrich_geometry
from semantic_retrieval.store import SemanticStore


COMPACT={'object_id':'private object name','measured':{'dimensions_cm':[10,11,10],
    'triangles':12,'volume_valid':False,'volume_cm3':None,'watertight':False,
    'sections':{'y':{'closed':13,'slices':13,'hole_slices':8,'outer_circularity':.9,'rectangularity':.7,'taper':.1}},
    'object_name':'cup'},'heuristics':{'profiles':{'x':'unknown','y':'approximately_circular'},
    'protrusion_count':0,'protrusions':[], 'void_probe_interpretations':{'open_top_void_candidate':2},
    'identity':'cup'},'limits':['heuristic']}


class DetailedGeometryTests(unittest.TestCase):
    def test_numeric_measurements_survive_and_semantic_fields_do_not(self):
        value=analysis_value('analysis_measured',COMPACT['measured'])
        self.assertEqual(value['sections']['y']['hole_slices'],8)
        self.assertIsNone(value['volume_cm3'])
        self.assertNotIn('object_name',value)
        with self.assertRaises(ValueError):
            analysis_value('analysis_measured',{'dimensions_cm':{'secret_name':3}})

    def test_heuristic_profiles_survive_without_identity_claim(self):
        value=analysis_value('analysis_heuristics',COMPACT['heuristics'])
        self.assertEqual(value['profiles']['y'],'approximately_circular')
        self.assertEqual(value['protrusion_count'],0)
        self.assertNotIn('identity',value)
        bad=analysis_value('analysis_heuristics',{'profiles':{'y':'coffee machine'},'void_probe_interpretations':{'cup':1}})
        self.assertEqual(bad['profiles'],{})
        self.assertEqual(bad['void_probe_interpretations'],{})

    def test_features_are_actually_sent_as_anonymous_cited_evidence(self):
        store=SemanticStore(':memory:');self.addCleanup(store.close)
        store.put_object('scene','private-id','explicit_stable_id')
        store.put_evidence('scene','private-id',{'geometry':{
            'analysis_measured':feature(COMPACT['measured'],'geometry_analysis','existing module','derived',['private-path']),
            'analysis_heuristics':feature(COMPACT['heuristics'],'geometry_analysis','existing module','heuristic',['private-path'])}}, {})
        public,private=build_evidence(store,[{'scene_id':'scene','object_id':'private-id'}],'B')
        geometry=public['candidates'][0]['evidence']['geometry']
        self.assertEqual(geometry['analysis_measured']['value']['triangles'],12)
        self.assertEqual(geometry['analysis_heuristics']['status'],'heuristic')
        self.assertTrue(geometry['analysis_measured']['evidence_refs'])
        self.assertNotIn('private-path',json.dumps(public))
        self.assertNotIn('private-id',json.dumps(public))
        self.assertEqual(private['images'],[])

    def test_enrichment_uses_existing_analyze_and_reuses_identical_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);store=SemanticStore(':memory:');self.addCleanup(store.close)
            for oid in ['1','2']:
                path=root/(oid+'.json')
                path.write_text(json.dumps({'runtime_object_id':oid,'object_name':'private name',
                    'vertices':[[0,0,0],[1,0,0],[0,1,0]],'submeshes':[{'topology':'Triangles','indices':[0,1,2]}]}))
                store.put_object('scene',oid,'explicit_stable_id')
                store.put_evidence('scene',oid,{'geometry':{'coordinate_space':{'value':'local'}}},
                    {'object':{'source_metadata':str(path),'original_runtime_id':oid}})
            full={'analysis_warnings':['Open mesh'], 'runtime_ms':1}
            with patch('geometry_analysis.analysis.analyze',return_value=(full,copy.deepcopy(COMPACT),{})) as analyze:
                result=enrich_geometry(store,'scene',root/'out')
                self.assertEqual(analyze.call_count,1)
                payload,config=analyze.call_args.args
                self.assertEqual(payload['runtime_object_id'],'Object_001')
                self.assertNotIn('object_name',payload)
                self.assertEqual(config.space,'local')
            self.assertEqual(result['complete'],2)
            evidence=store.evidence('scene','2')
            self.assertEqual(evidence['features']['geometry']['analysis_heuristics']['status'],'heuristic')
            self.assertTrue(evidence['raw']['detailed_geometry_analysis']['reused_analysis'])

    def test_missing_source_stays_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            store=SemanticStore(':memory:');self.addCleanup(store.close)
            store.put_object('scene','x','explicit_stable_id');store.put_evidence('scene','x',{}, {})
            result=enrich_geometry(store,'scene',Path(temp))
            self.assertEqual(result['unavailable'],1)
            self.assertEqual(store.evidence('scene','x')['features']['geometry']['analysis_measured']['status'],'unavailable')

    def test_detailed_only_excludes_basic_values_and_their_citations(self):
        store=SemanticStore(':memory:');self.addCleanup(store.close)
        store.put_object('scene','object','explicit_stable_id')
        basic={k:feature([1,2,3],'mesh_geometry','basic','derived',[]) for k in ['bounds_m','aspect_ratios','center_m','vertex_count','volume_m3','hollow_interior']}
        basic['analysis_measured']=feature(COMPACT['measured'],'geometry_analysis','existing module','derived',[])
        store.put_evidence('scene','object',{'geometry':basic},{'detailed_geometry_analysis':{'status':'complete','analysis_space':'local'}})
        public,private=build_evidence(store,[{'scene_id':'scene','object_id':'object'}],'B',geometry_evidence='detailed')
        geometry=public['candidates'][0]['evidence']['geometry']
        self.assertIn('analysis_measured',geometry)
        self.assertEqual(geometry['analysis_frame']['value'],'local')
        self.assertFalse(set(basic)-{'analysis_measured'} & set(geometry))
        self.assertTrue(all(v['original_evidence'].get('field','').startswith(('analysis_','detailed_')) for v in private['evidence_references'].values()))
        self.assertIn('bounds_m',store.evidence('scene','object')['features']['geometry'])

    def test_missing_detailed_analysis_never_falls_back_to_basic(self):
        store=SemanticStore(':memory:');self.addCleanup(store.close)
        store.put_object('scene','object','explicit_stable_id')
        store.put_evidence('scene','object',{'geometry':{'bounds_m':feature([1,2,3],'mesh_geometry','basic','derived',[])}},{})
        public,_=build_evidence(store,[{'scene_id':'scene','object_id':'object'}],'B',geometry_evidence='detailed')
        geometry=public['candidates'][0]['evidence']['geometry']
        self.assertNotIn('bounds_m',geometry)
        self.assertIn('_unavailable',geometry)


if __name__=='__main__':unittest.main()
