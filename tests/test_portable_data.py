"""Local data can move without depending on the original project's file paths."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from semantic_retrieval.store import SemanticStore
from tools.prepare_local_data import prepare_data


class PortableDataTests(unittest.TestCase):
    def fixture(self,root,image='@DATA@/view.png'):
        root.mkdir()
        (root/'view.png').write_bytes(b'image fixture')
        (root/'metadata.json').write_text('{}')
        store=SemanticStore(root/'portable.sqlite3')
        store.put_object('scene','object','explicit_stable_id')
        store.register_model('fixture',2,{})
        store.put_evidence('scene','object',{'number':7},{'source_metadata':'@DATA@/metadata.json'})
        store.put_embedding('scene','object','fixture','view','hash',image,[1,0])
        store.close()
        (root/'portable-manifest.json').write_text(json.dumps({'portable_database_sha256':hashlib.sha256((root/'portable.sqlite3').read_bytes()).hexdigest()}))

    def test_move_rebuilds_paths_and_preserves_vector_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp).resolve()/'first',Path(temp).resolve()/'second';self.fixture(a)
            first=prepare_data(a);store=SemanticStore(first)
            before=store.vectors('fixture')[0]['vector'].tobytes()
            self.assertEqual(store.vectors('fixture')[0]['image_path'],str(a/'view.png'))
            store.close()
            shutil.copytree(a,b)
            second=prepare_data(b);store=SemanticStore(second)
            self.assertEqual(store.vectors('fixture')[0]['image_path'],str(b/'view.png'))
            self.assertEqual(store.evidence('scene','object')['raw']['source_metadata'],str(b/'metadata.json'))
            self.assertEqual(before,store.vectors('fixture')[0]['vector'].tobytes())
            self.assertEqual(store.evidence('scene','object')['features']['number'],7)
            store.close()
            self.assertEqual(prepare_data(b),second)

    def test_unsafe_asset_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'data';self.fixture(root,'@DATA@/../secret.png')
            with self.assertRaisesRegex(ValueError,'unsafe'):prepare_data(root)

    def test_corrupted_transfer_database_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'data';self.fixture(root)
            with (root/'portable.sqlite3').open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'hash'):prepare_data(root)


if __name__=='__main__':unittest.main()
