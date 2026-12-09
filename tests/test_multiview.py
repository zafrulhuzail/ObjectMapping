"""Combined-image indexing must not contaminate the original five-view baseline."""
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from semantic_retrieval.store import SemanticStore
from semantic_retrieval.multiview import build_combined_views, make_sheet
from semantic_retrieval.retrieval import retrieve_objects
from semantic_retrieval.evidence import build_evidence


class Encoder:
    model_id='test'; dimension=2; specification={'fixture':True}
    def __init__(self): self.calls=0
    def encode_images(self, paths):
        self.calls+=len(paths)
        return np.tile([0.,1.],(len(paths),1))
    def encode_text(self, text): return [1.,0.]


def test_combined_index_reuse_filter_and_anonymous_image_evidence():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        store=SemanticStore(root/'objects.sqlite3')
        encoder=Encoder()
        store.register_model(encoder.model_id,2,encoder.specification)
        store.put_object('scene','SECRET_NAME')
        for i in range(5):
            path=root/f'{i}.png'
            Image.new('RGB',(50,50),(i*40,0,0)).save(path)
            store.put_embedding('scene','SECRET_NAME','test',str(i),hashlib.sha256(path.read_bytes()).hexdigest(),path,[1.,0.])
        result=build_combined_views(store,encoder)
        assert result['created']==1
        assert build_combined_views(store,encoder)['reused']==1
        assert encoder.calls==1
        original=retrieve_objects(store,encoder,'query','scene')
        combined=retrieve_objects(store,encoder,'query','scene',image_representation='combined_5view')
        assert original[0]['view_count']==5 and original[0]['clip_similarity']==1
        assert combined[0]['view_count']==1 and combined[0]['clip_similarity']==0
        public,private=build_evidence(store,combined,'B',enabled_sources=[],object_images='combined_5view')
        assert public['enabled_sources']==[]
        assert len(private['images'])==1
        assert 'SECRET_NAME' not in str(public)
        assert str(root) not in str(public)
        assert 'ONE object' in public['object_view_images'][0]['role']
        sheet=Image.open(private['images'][0]['path'])
        assert sheet.size==(768,768)
        assert sheet.getpixel((128,256))==(0,0,0)
        assert sheet.getpixel((384,256))==(40,0,0)
        assert sheet.getpixel((640,512))==(45,48,54)
        store.close()


def test_missing_views_not_silently_substituted():
    with tempfile.TemporaryDirectory() as temp:
        store=SemanticStore(Path(temp)/'db.sqlite3')
        store.put_object('scene','object')
        result=build_combined_views(store,Encoder())
        assert len(result['unavailable'])==1 and result['created']==0
        assert retrieve_objects(store,Encoder(),'query',image_representation='combined_5view')==[]
        store.close()
