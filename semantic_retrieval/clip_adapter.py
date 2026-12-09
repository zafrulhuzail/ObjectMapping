"""Reuse the verified ONNX runtime, tokenizer, alpha handling and preprocessing."""
from pathlib import Path
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/python'))


class ExistingClipEncoder:
    def __init__(self, model_folder):
        from clip_onnx import ClipONNX
        self.runtime=ClipONNX(model_folder,{'categories':[],'templates':[],'descriptions':{}})
        self.lock=threading.RLock()
        self.model_id=self.runtime.model_id
        self.dimension=self.runtime.embedding_dimension
        self.specification={'checkpoint':self.runtime.manifest,'preprocessing':'existing ClipONNX RGB/resize-shortest224/bicubic/center224/mean-std',
            'image_normalization':'L2','text_normalization':'L2','dtype':'float32','image_role':'specified per view in original evidence'}

    def encode_images(self, paths):
        with self.lock:
            return self.runtime.encode_images(paths)

    def encode_text(self, text):
        with self.lock:
            return self.runtime.encode_texts([text])[0]
