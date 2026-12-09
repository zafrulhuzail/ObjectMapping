"""Fixed slots prevent omitted candidates without inventing their rankings."""
import copy
import json
import unittest
from semantic_retrieval.rerank import ranking_schema,validate_candidate_map
from semantic_retrieval.ollama import unique_json_object


class RankSlotTests(unittest.TestCase):
    def setUp(self):
        self.candidates=[{'object_id':'C001'},{'object_id':'C002'}]
        self.refs={'E001':{'object_id':'C001'},'E002':{'object_id':'C002'}}
        self.answer={'candidate_assessments':{
            'C001':{'rank':2,'ranking_reason':'Less supporting evidence for the requested object.','contradicting_or_missing_evidence':[],'evidence_refs':['E001']},
            'C002':{'rank':1,'ranking_reason':'More supporting evidence than the alternative.','contradicting_or_missing_evidence':[],'evidence_refs':['E002']}},
            'decision':'possible_match:C002','uncertainties':[]}

    def validate(self, value):
        return validate_candidate_map(value,self.candidates,self.refs)

    def test_schema_requires_every_known_slot_and_only_owned_citations(self):
        schema=ranking_schema(self.candidates,self.refs)
        slots=schema['properties']['candidate_assessments']
        self.assertEqual(slots['required'],['C001','C002'])
        self.assertFalse(slots['additionalProperties'])
        self.assertEqual(slots['properties']['C002']['properties']['evidence_refs']['items']['enum'],['E002'])
        self.assertEqual(schema['properties']['decision']['enum'],['uncertain','no_match','possible_match:C001','possible_match:C002'])
        self.assertIn('ranking_reason',slots['properties']['C001']['required'])

    def test_valid_answer_is_ordered_only_by_model_ranks(self):
        before=copy.deepcopy(self.answer);result=self.validate(self.answer)
        self.assertEqual([r['object_id'] for r in result['ranked_candidates']],['C002','C001'])
        self.assertEqual(self.answer,before)
        self.assertEqual(result['ranked_candidates'][0]['ranking_reason'],self.answer['candidate_assessments']['C002']['ranking_reason'])

    def test_empty_and_overlong_reasons_are_rejected(self):
        for reason in ['', '   ', 'x'*501, None]:
            bad=copy.deepcopy(self.answer);bad['candidate_assessments']['C001']['ranking_reason']=reason
            with self.assertRaises(ValueError):self.validate(bad)

    def test_omitted_slot_is_rejected_not_filled(self):
        del self.answer['candidate_assessments']['C002']
        with self.assertRaisesRegex(ValueError,'slot'):self.validate(self.answer)

    def test_extra_candidate_rejected(self):
        self.answer['candidate_assessments']['C003']=self.answer['candidate_assessments']['C001']
        with self.assertRaises(ValueError):self.validate(self.answer)

    def test_repeated_ranks_rejected(self):
        self.answer['candidate_assessments']['C001']['rank']=1
        with self.assertRaisesRegex(ValueError,'exactly once'):self.validate(self.answer)

    def test_boolean_and_out_of_range_ranks_rejected(self):
        for value in [True,0,3,1.5]:
            bad=copy.deepcopy(self.answer);bad['candidate_assessments']['C001']['rank']=value
            with self.assertRaises(ValueError):self.validate(bad)

    def test_wrong_object_citation_still_rejected(self):
        self.answer['candidate_assessments']['C002']['evidence_refs']=['E001']
        with self.assertRaisesRegex(ValueError,'wrong-object'):self.validate(self.answer)

    def test_uncertainty_still_requires_all_slots_but_no_selected_object(self):
        self.answer.update(decision='uncertain')
        self.assertEqual(self.validate(self.answer)['status'],'uncertain')
        self.assertIsNone(self.validate(self.answer)['best_match_object_id'])

    def test_duplicate_json_keys_are_rejected_before_dictionary_conversion(self):
        with self.assertRaisesRegex(ValueError,'Duplicate JSON'):
            json.loads('{"candidate_assessments":{"C001":{},"C001":{}}}',object_pairs_hook=unique_json_object)


if __name__=='__main__':unittest.main()
