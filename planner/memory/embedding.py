"""Local Chinese ONNX embeddings; semantic degradation is always explicit."""
from __future__ import annotations

import os
import threading
from pathlib import Path


class LocalEmbedder:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()

    def encode(self, texts):
        with self.lock:
            return [vector.tolist() for vector in self.model.embed(texts)]


def build_embedder(config):
    config["embedding_status"] = {"mode": "lexical_degraded", "model": None}
    if os.getenv("CASEG_MEMORY_EMBEDDING", "local") == "off":
        return None
    try:
        from fastembed import TextEmbedding
        name = "BAAI/bge-small-zh-v1.5"
        cache = Path(config["runtime_dir"]) / "embedding-cache"
        model = TextEmbedding(model_name=name, cache_dir=str(cache), threads=2, local_files_only=True)
        config["embedding_status"] = {"mode": "local_semantic", "model": name, "dimensions": 512}
        return LocalEmbedder(model)
    except Exception as exc:
        config["embedding_status"]["error"] = type(exc).__name__
        return None
