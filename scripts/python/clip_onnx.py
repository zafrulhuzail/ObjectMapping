from image_inputs import opaque_rgb
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer


def normalize(array):
    lengths = np.linalg.norm(array, axis=-1, keepdims=True)
    safe_lengths = np.maximum(lengths, 1e-12)
    return array / safe_lengths


class ClipONNX:
    """CPU int8 ONNX conversion of OpenAI CLIP ViT-B/32; cosine, not probability."""
    def __init__(self, folder, config, trace=False):
        self.trace = trace
        start = time.perf_counter()
        folder = Path(folder)
        manifest_path = folder / 'model-manifest.json'
        self.manifest = json.loads(manifest_path.read_text())
        for name, detail in self.manifest['files'].items():
            file_contents = (folder / name).read_bytes()
            actual_hash = hashlib.sha256(file_contents).hexdigest()
            expected_hash = detail['sha256']
            if actual_hash != expected_hash:
                raise ValueError('model hash mismatch: ' + name)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        vision_path = folder / 'vision_model_quantized.onnx'
        text_path = folder / 'text_model_quantized.onnx'
        providers = ['CPUExecutionProvider']
        self.vision = ort.InferenceSession(str(vision_path), options, providers=providers)
        self.text = ort.InferenceSession(str(text_path), options, providers=providers)
        tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        tokenizer.enable_truncation(max_length=77)
        padding_token = '<|endoftext|>'
        padding_id = tokenizer.token_to_id(padding_token)
        tokenizer.enable_padding(length=77, pad_id=padding_id, pad_token=padding_token)
        self.tokenizer = tokenizer

        self.categories = config['categories']
        self.prompts = []
        prompts_per_category = []
        for category in self.categories:
            if 'prompts_by_category' in config:
                category_prompts = config['prompts_by_category'][category]
            else:
                description = config['descriptions'][category]
                category_prompts = []
                for template in config['templates']:
                    category_prompts.append(template.format(description))

            if not category_prompts:
                raise ValueError('Each category requires at least one prompt')
            self.prompts.extend(category_prompts)
            prompts_per_category.append(len(category_prompts))

        # Convert the sentences into token IDs for the text model.
        token_rows = []
        for encoded_prompt in tokenizer.encode_batch(self.prompts):
            token_rows.append(encoded_prompt.ids)
        token_ids = np.array(token_rows, dtype=np.int64)

        # Process the prompts in batches to limit memory use.
        batch_size = int(config.get('text_batch_size', 64))
        if batch_size < 1:
            raise ValueError('text_batch_size must be positive')

        text_batches = []
        for batch_start in range(0, len(token_ids), batch_size):
            batch_end = batch_start + batch_size
            batch_ids = token_ids[batch_start:batch_end]
            model_outputs = self.text.run(['text_embeds'], {'input_ids': batch_ids})
            text_batches.append(model_outputs[0])
        dimension = int(json.loads((folder / 'config.json').read_text())['projection_dim'])
        prompt_vectors = normalize(np.concatenate(text_batches, axis=0)) if text_batches else np.empty((0, dimension), dtype=np.float32)

        # Average the prompts for each label into a single text vector.
        category_vectors = []
        first_prompt = 0
        for prompt_count in prompts_per_category:
            next_prompt = first_prompt + prompt_count
            vectors = prompt_vectors[first_prompt:next_prompt]
            category_vectors.append(vectors.mean(axis=0))
            first_prompt = next_prompt
        self.text_features = normalize(np.stack(category_vectors)) if category_vectors else np.empty((0, dimension), dtype=np.float32)
        self.embedding_dimension = dimension
        self.model_id = 'clip-onnx:' + hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        if self.trace:
            print("1. CLIP turns these prompts into text vectors")
            for prompt in self.prompts:
                print("   " + prompt)
            print(f"   Text vectors: {self.text_features.shape}")

        self.preprocess_config = json.loads((folder / 'preprocessor_config.json').read_text())
        self.mean = np.array(self.preprocess_config['image_mean'], dtype=np.float32)
        self.std = np.array(self.preprocess_config['image_std'], dtype=np.float32)
        self.load_ms = (time.perf_counter() - start) * 1000
        # Warmup is measured separately and excluded from steady inference timings.
        warm = time.perf_counter()
        blank_image = np.zeros((1, 3, 224, 224), dtype=np.float32)
        self.vision.run(['image_embeds'], {'pixel_values': blank_image})
        self.warmup_ms = (time.perf_counter() - warm) * 1000

    def encode_texts(self, texts):
        """Use the same tokenizer/checkpoint for retrieval, without a category list.

        Reject overlength queries instead of silently truncating retrieval text.
        Existing classification prompt truncation remains unchanged.
        """
        if not texts:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Text queries must be nonempty strings')
        self.tokenizer.no_truncation()
        try:
            encoded = self.tokenizer.encode_batch(texts)
            if any(len(row.ids) > 77 for row in encoded):
                raise ValueError('CLIP retrieval query exceeds 77 tokens')
        finally:
            self.tokenizer.enable_truncation(max_length=77)
        ids = np.array([row.ids for row in encoded], dtype=np.int64)
        return normalize(self.text.run(['text_embeds'], {'input_ids': ids})[0]).astype(np.float32)

    def encode_images(self, paths):
        """Return normalized per-view embeddings using existing preprocessing."""
        if not paths:
            raise ValueError('At least one image is required')
        return self._image_vectors(paths)[0]

    def _image_vectors(self, paths):
        start = time.perf_counter()
        if self.trace:
            print("2. CLIP prepares the screenshots and turns them into image vectors")
        prepared_images = []
        for path in paths:
            with Image.open(path) as source:
                image = opaque_rgb(source)
                width, height = image.size
                scale = 224 / min(width, height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)

                # Take a 224 x 224 square from the center of the image.
                left = (image.width - 224) // 2
                top = (image.height - 224) // 2
                image = image.crop((left, top, left + 224, top + 224))
                if self.trace:
                    print(f"   {path}: {width} x {height} -> 224 x 224")
                pixels = np.asarray(image, dtype=np.float32) / 255
                pixels = (pixels - self.mean) / self.std
                # The image model expects the color channels first.
                prepared_images.append(pixels.transpose(2, 0, 1))

        prepared_ms = (time.perf_counter() - start) * 1000
        inference_start = time.perf_counter()
        image_batch = np.stack(prepared_images).astype(np.float32)
        model_outputs = self.vision.run(['image_embeds'], {'pixel_values': image_batch})
        image_vectors = normalize(model_outputs[0])
        timing = {
            'preprocess_ms': prepared_ms,
            'inference_ms': (time.perf_counter() - inference_start) * 1000,
            'total_ms': (time.perf_counter() - start) * 1000,
            'views': len(paths),
        }
        return image_vectors, timing

    def predict_views(self, paths):
        image_vectors, timing = self._image_vectors(paths)
        if not self.categories:
            raise ValueError('Classification requires categories. Use encode_images for retrieval.')
        if self.trace:
            print(f"   Image vectors: {image_vectors.shape}")
            print("3. Compare each image vector with each label vector")

        # Compare every image vector with every label vector.
        similarities = image_vectors @ self.text_features.T
        scores_by_image = []
        for image_scores in similarities:
            scores = {}
            for index, label in enumerate(self.categories):
                scores[label] = float(image_scores[index])
            scores_by_image.append(scores)
            if self.trace:
                print(f"   View {len(scores_by_image)}: {scores}")

        return scores_by_image, timing

    def predict(self, paths):
        scores_by_image, timing = self.predict_views(paths)
        average_scores = {}
        for label in self.categories:
            label_scores = []
            for image_scores in scores_by_image:
                label_scores.append(image_scores[label])
            average_scores[label] = float(np.mean(label_scores))
        if self.trace:
            print("4. Average the scores across views")
            for label, score in average_scores.items():
                print(f"   {label}: {score:.4f}")
            print("5. Rank labels from highest to lowest score")
        return average_scores, timing
