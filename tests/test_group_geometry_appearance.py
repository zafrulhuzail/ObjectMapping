import copy
import json
from pathlib import Path
import tempfile
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "python"))
import unittest
from group_geometry_appearance import group_objects

class GroupTests(unittest.TestCase):
    def run_group(self, change=None, categories=None):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'a.png').write_bytes(b'texture A')
            (folder/'b.png').write_bytes(b'texture A')
            first = {'object_name':'A','runtime_object_id':'1','vertices':[{'x':0,'y':0,'z':0}],
                     'uv0':[{'x':0,'y':0}], 'submeshes':[{'material_index':0,'indices':[0,0,0]}],
                     'materials':[{'name':'one','shader':'Standard','properties':[{'name':'_MainTex','texture_file':'a.png','scale':{'x':1,'y':1}}]}]}
            second=copy.deepcopy(first);second.update(object_name='B',runtime_object_id='2',position={'x':99})
            second['materials'][0]['name']='renamed';second['materials'][0]['properties'][0]['texture_file']='b.png'
            if change: change(second,folder)
            for i,data in enumerate([first,second]):(folder/f'{i}.json').write_text(json.dumps(data))
            (folder/'manifest.json').write_text(json.dumps({'objects':[{'file':f'{i}.json'} for i in range(2)]}))
            return group_objects(folder,categories)
    def test_same_appearance_different_names_positions_paths(self):
        r=self.run_group();self.assertEqual(r['summary']['matching_groups'],1);self.assertEqual(set(r['object_to_group']),{'1','2'})
    def test_uv_atlas_difference_not_merged(self):
        r=self.run_group(lambda d,p:d['uv0'][0].update(x=.5));self.assertEqual(r['summary']['matching_groups'],0)
    def test_texture_content_difference_not_merged(self):
        r=self.run_group(lambda d,p:(p/'b.png').write_bytes(b'other'));self.assertEqual(r['summary']['matching_groups'],0)
    def test_geometry_difference_not_merged(self):
        r=self.run_group(lambda d,p:d['vertices'][0].update(x=1));self.assertEqual(r['summary']['matching_groups'],0)
    def test_missing_texture_is_not_grouped(self):
        r=self.run_group(lambda d,p:(p/'b.png').unlink());self.assertEqual(r['summary']['uncomparable_objects'],1)
    def test_category_propagates_by_group(self):
        r=self.run_group(categories={'1':'chair'});self.assertEqual(r['groups'][0]['shared_candidate_category'],'chair')
    def test_conflicting_categories_remain_unresolved(self):
        r=self.run_group(categories={'1':'chair','2':'table'});self.assertEqual(r['groups'][0]['category_status'],'conflict');self.assertIsNone(r['groups'][0]['shared_candidate_category'])

if __name__=='__main__':unittest.main()
