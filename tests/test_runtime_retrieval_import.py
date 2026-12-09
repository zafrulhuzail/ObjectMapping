"""Archived runtime IDs must never be treated as cross-session Unity IDs."""
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from tools.prepare_runtime_retrieval import prepare


class RuntimeImportTests(unittest.TestCase):
    def fixture(self, root, capture_name='Object'):
        metadata, captures = root/'metadata', root/'captures'
        metadata.mkdir(); (captures/'object-00000').mkdir(parents=True)
        def save(path, value):
            path.write_text(json.dumps(value), encoding='utf-8')
        save(metadata/'manifest.json', {'objects':[{'runtime_object_id':'123', 'object_name':'Object', 'file':'mesh.json'}]})
        save(metadata/'mesh.json', {'runtime_object_id':'123', 'object_name':'Object',
            'vertices':[[0,0,0],[1,1,1]], 'submeshes':[], 'materials':[],
            'position':{'x':10,'y':0,'z':0},
            'local_to_world':{f'e{i}{j}':int(i==j) for i in range(4) for j in range(4)}})
        save(captures/'batch-report.json', {'objects':[{'object_id':'123','object_name':capture_name,
             'folder':'object-00000','success':True}]})
        save(captures/'object-00000/isolated-metadata.json', {'object_id':'123','object_name':capture_name,
             'isolated_views':[{'file':'view.png'}]})
        Image.new('RGB',(16,16),'gray').save(captures/'object-00000/view.png')
        return metadata,captures

    def test_scoped_ids_and_unreliable_world_transform(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);metadata,captures=self.fixture(root)
            result=prepare(metadata,captures,root/'output')
            self.assertEqual(result['id_scope'],'explicit_stable_id')
            row=result['objects'][0]
            self.assertEqual(row['object_id'],result['scene_id']+':runtime:123')
            self.assertEqual(row['features']['geometry']['coordinate_space']['value'],'local')
            self.assertFalse(row['features']['context'])
            self.assertEqual(len(row['images']),1)

    def test_reused_id_name_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);metadata,captures=self.fixture(root,'Other object')
            with self.assertRaisesRegex(ValueError,'different name'):
                prepare(metadata,captures,root/'output')


if __name__=='__main__':
    unittest.main()
