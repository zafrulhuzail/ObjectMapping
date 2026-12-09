"""Grouping mechanics, not real-model recognition accuracy."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from semantic_retrieval.store import SemanticStore
from semantic_retrieval.features import feature
from semantic_retrieval.grouping import ALGORITHM, collapse_candidates
from semantic_retrieval.service import SemanticSearchService


class Encoder:
    model_id='test';dimension=2;specification={'test':True}
    def encode_text(self, text):
        return np.array([1.,0.])


class Client:
    def request(self, system, user, schema, images, folder, validator):
        self.public=json.loads(user)
        candidates=sorted(self.public['candidates'],key=lambda c:-c['matching_instance_count'])
        rows=[{'object_id':c['object_id'],'supporting_evidence':['Dimensions supplied'],
               'contradicting_or_missing_evidence':[],
               'evidence_refs':c['evidence']['geometry']['analysis_measured']['evidence_refs']} for c in candidates]
        return validator({'candidate_assessments':{row['object_id']:{'rank':i,'ranking_reason':'Mock comparative reason',**{k:v for k,v in row.items() if k not in {'object_id','supporting_evidence'}}} for i,row in enumerate(rows,1)},
            'decision':'possible_match:'+rows[0]['object_id'],'uncertainties':[]}),{}


class GroupingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=SemanticStore(':memory:');self.addCleanup(self.store.close)
        self.encoder=Encoder();self.store.register_model('test',2,self.encoder.specification)
        self.features={'geometry':{'bounds_m':feature([1,2,1],'mesh_geometry','test','derived',[]),
                       'analysis_measured':feature({'dimensions_cm':[100,200,100]},'geometry_analysis','existing module','derived',[]),
                       'center_m':feature([1,1,1],'mesh_geometry','test','derived',[])}}
        self.candidates=[]
        for i,oid in enumerate(['one','two','three']):
            self.store.put_object('scene',oid,'explicit_stable_id')
            self.store.put_evidence('scene',oid,self.features,{'retrieval_grouping':{
                'algorithm':ALGORITHM,'signature':'same' if oid!='three' else 'other'}})
            self.store.put_embedding('scene',oid,'test','view','hash','image',[1,i*.1])
            self.candidates.append({'scene_id':'scene','object_id':oid,'clip_rank':i+1,'clip_similarity':1-i*.1})

    def change(self, oid, features=None, raw=None):
        old=self.store.evidence('scene',oid)
        self.store.put_evidence('scene',oid,features if features is not None else old['features'],raw if raw is not None else old['raw'])

    def test_exact_duplicates_collapsed_and_original_scores_retained(self):
        original=copy.deepcopy(self.candidates)
        rows,summary=collapse_candidates(self.store,self.candidates,'B')
        self.assertEqual(len(rows),2);self.assertEqual(summary['saved_candidate_repetitions'],1)
        self.assertEqual(summary['groups'][0]['representative']['object_id'],'one')
        self.assertEqual(summary['groups'][0]['members'][1]['object_id'],'two')
        self.assertEqual(original,self.candidates)

    def test_missing_group_evidence_is_singleton(self):
        self.change('two',raw={})
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'B')[0]),3)

    def test_different_dimensions_do_not_share_geometry_evidence(self):
        features=copy.deepcopy(self.features);features['geometry']['bounds_m']['value']=[2,4,2]
        self.change('two',features=features)
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'B')[0]),3)

    def test_distinct_positions_do_not_block_type_group_but_are_not_shared(self):
        features=copy.deepcopy(self.features);features['geometry']['center_m']['value']=[100,10,20]
        self.change('two',features=features)
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'B')[0]),2)

    def test_context_differences_remain_separate(self):
        features=copy.deepcopy(self.features);features['context']={'neighbours':{'value':[{'object_id':'other'}]}}
        self.change('two',features=features)
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'B')[0]),2)
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'D')[0]),3)

    def test_interaction_differences_remain_separate(self):
        features=copy.deepcopy(self.features);features['interactions']={'supported_interactions':[{'id':'different'}]}
        self.change('two',features=features)
        self.assertEqual(len(collapse_candidates(self.store,self.candidates,'E')[0]),3)

    def test_same_signature_in_different_scenes_is_separate(self):
        self.store.put_object('other','four','explicit_stable_id')
        self.store.put_evidence('other','four',self.features,{'retrieval_grouping':{'algorithm':ALGORITHM,'signature':'same'}})
        candidates=[self.candidates[0],{'scene_id':'other','object_id':'four'}]
        self.assertEqual(len(collapse_candidates(self.store,candidates,'B')[0]),2)

    def test_group_answer_preserves_all_ids_but_does_not_select_unique_instance(self):
        client=Client()
        service=SemanticSearchService(self.store,self.encoder,client,Path(self.temp.name))
        result=service.search_semantic_objects('object',scene_id='scene',top_k=3,evidence_mode='B',group_appearance=True)
        self.assertEqual(result['reranking_stage'],'complete')
        self.assertEqual(len(result['initial_results']),3)
        self.assertEqual(len(result['candidate_pool']),3)
        self.assertEqual(len(result['reranked_groups']),2)
        self.assertEqual(len(result['reranked_results']),3)
        self.assertEqual(result['best_match']['status'],'uncertain')
        self.assertIsNone(result['best_match']['object_id'])
        self.assertEqual(set(result['best_group_match']['member_object_ids']),{'one','two'})
        self.assertEqual(result['selection_reason'],'Mock comparative reason')
        self.assertTrue(all(r['ranking_reason']=='Mock comparative reason' for r in result['reranked_results']))
        public=client.public
        self.assertEqual(len(public['candidates']),2)
        group=next(c for c in public['candidates'] if c['matching_instance_count']==2)
        self.assertNotIn('center_m',group['evidence']['geometry'])
        self.assertTrue(all(c['object_id'].startswith('C') for c in public['candidates']))

    def test_grouped_clip_baseline_keeps_original_ranking(self):
        result=SemanticSearchService(self.store,self.encoder,audit_root=Path(self.temp.name)).search_semantic_objects(
            'object',scene_id='scene',top_k=3,evidence_mode='A',group_appearance=True)
        self.assertEqual([r['object_id'] for r in result['initial_results']],['one','two','three'])
        self.assertEqual(result['reranked_results'],[])

    def test_top_k_groups_include_candidates_beyond_duplicate_first_slots(self):
        result=SemanticSearchService(self.store,self.encoder,audit_root=Path(self.temp.name)).search_semantic_objects(
            'object',scene_id='scene',top_k=2,evidence_mode='A',group_appearance=True)
        self.assertEqual(len(result['original_clip_results']),3)
        self.assertEqual([r['object_id'] for r in result['initial_results']],['one','two','three'])
        self.assertEqual(result['appearance_grouping']['comparison_candidates'],2)
        self.assertEqual(result['appearance_grouping']['top_k_unit'],'groups')


if __name__=='__main__':unittest.main()
