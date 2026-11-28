"""Offline CPU encoder. One inference at a time, queued queries before index work."""
import asyncio
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


class LocalEncoder:
    def __init__(self, config):
        self.path = Path(config["model_path"]).resolve()
        self.threads = int(config.get("threads", 4))
        self.max_tokens = int(config.get("max_tokens", 512))
        if not 1 <= self.threads <= 8 or not 32 <= self.max_tokens <= 512:
            raise ValueError("CPU 线程或编码长度无效")
        digest = hashlib.sha256()
        for name in ("config.json", "tokenizer.json", "pytorch_model.bin", "model.safetensors"):
            file = self.path / name
            if file.exists():
                with file.open("rb") as source:
                    while block := source.read(1024 * 1024):
                        digest.update(block)
        self.fingerprint = hashlib.sha256(json.dumps([digest.hexdigest(), self.max_tokens, "cls-normalized-chunks-v1"]).encode()).hexdigest()
        self.queue = asyncio.PriorityQueue()
        self.sequence = itertools.count()
        self.worker = None

    async def open(self):
        await asyncio.to_thread(self._load)
        self.worker = asyncio.create_task(self._work())
        await self.get_query_embedding("编码器启动预热")

    def open_batch(self):
        self._load()

    def document_vectors_batch(self, text):
        return [self._encode(chunk) for chunk in self._chunks(text)]

    def _load(self):
        torch.set_num_threads(self.threads)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.path, local_files_only=True).to("cpu").eval()
        self.dimension = self.model.config.hidden_size
        if self.max_tokens > self.model.config.max_position_embeddings:
            raise ValueError("编码长度超过模型上限")

    def get_dim(self):
        return self.dimension

    def _chunks(self, text):
        # Offset slices preserve original negations and punctuation without storing a second text copy.
        offsets = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"]
        budget = self.max_tokens - self.tokenizer.num_special_tokens_to_add(False)
        if not offsets:
            return [text]
        return [text[offsets[start][0]:offsets[min(start + budget, len(offsets)) - 1][1]]
                for start in range(0, len(offsets), budget - min(32, budget // 4))]

    def _encode(self, text):
        encoded = self.tokenizer(text, padding=True, truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[1] > self.max_tokens:
            raise ValueError("编码输入超过分块长度")
        with torch.inference_mode():
            vector = self.model(**encoded).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(vector, p=2, dim=1)[0].numpy().astype(np.float32)

    async def _work(self):
        while True:
            _, _, future, operation, text = await self.queue.get()
            if future.cancelled():
                continue
            try:
                value = await asyncio.to_thread(operation, text)
                if not future.done():
                    future.set_result(value)
            except Exception as error:
                if not future.done():
                    future.set_exception(error)

    async def _submit(self, operation, text, priority):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((priority, next(self.sequence), future, operation, text))
        return await future

    async def get_query_embedding(self, text):
        chunks = await self._submit(self._chunks, text, 0)
        vectors = [await self._submit(self._encode, chunk, 0) for chunk in chunks]
        vector = np.mean(vectors, axis=0)
        return vector / np.linalg.norm(vector)

    async def document_vectors(self, text):
        chunks = await self._submit(self._chunks, text, 1)
        return [await self._submit(self._encode, chunk, 1) for chunk in chunks]

    async def close(self):
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
        while not self.queue.empty():
            _, _, future, _, _ = self.queue.get_nowait()
            future.cancel()
