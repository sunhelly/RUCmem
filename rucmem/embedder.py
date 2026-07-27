"""Local embedding + cross-encoder rerank models (Apple MPS; zero API tokens)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import CFG


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(CFG.embed_model, device=CFG.device)
    if CFG.device == "mps":  # fp16 roughly doubles MPS throughput; cosine drift is negligible
        model = model.half()
    model.max_seq_length = 384
    return model


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CFG.rerank_model, device=CFG.device, max_length=512)


def embed_passages(texts: list[str], batch_size: int = 128) -> np.ndarray:
    return _embedder().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )


def embed_query(text: str) -> np.ndarray:
    return _embedder().encode(
        [CFG.embed_query_prefix + text], normalize_embeddings=True, show_progress_bar=False
    )[0]


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    if not texts:
        return []
    pairs = [(query, t) for t in texts]
    scores = _reranker().predict(pairs, batch_size=32, show_progress_bar=False)
    return [float(s) for s in scores]
