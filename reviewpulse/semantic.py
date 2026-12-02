"""Hybrid search: keyword (TF-IDF) + semantic (sentence embeddings), fused with RRF.

Keyword search misses synonyms: "force closes" finds nothing when users wrote
"crashes". Embeddings catch meaning but can miss exact terms like a version
number or feature name. Reciprocal Rank Fusion (RRF) combines the two rankings
without having to calibrate their scores:  score(d) = sum 1 / (k + rank_i(d)).

Embeddings are optional. If sentence-transformers isn't installed, ReviewPulse
falls back to keyword-only search.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .analytics import ReviewSearch, _text, review_card

Encoder = Callable[[list[str]], np.ndarray]
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder(model_name: str = DEFAULT_MODEL) -> Encoder | None:
    """Return an encode(texts) -> unit vectors function, or None if unavailable."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
    except Exception:
        return None

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, normalize_embeddings=True,
                            show_progress_bar=False)
    return encode


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over several ranked lists of document indices."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class HybridSearch(ReviewSearch):
    """Same interface as ReviewSearch, so the agent's tools don't change."""

    mode = "hybrid (TF-IDF + embeddings, RRF)"

    def __init__(self, df: pd.DataFrame, encoder: Encoder, depth: int = 50):
        super().__init__(df)
        self.encoder = encoder
        self.depth = depth
        texts = _text(self.df).tolist()
        self.E = np.asarray(encoder(texts), dtype=np.float32) if texts else None

    def search(self, query: str, k: int = 5, version: str | None = None,
               max_rating: int | None = None) -> list[dict]:
        if self.E is None or not query.strip():
            return []
        mask = np.ones(len(self.df), dtype=bool)
        if version:
            mask &= (self.df["version"] == version).to_numpy()
        if max_rating:
            mask &= (self.df["rating"] <= max_rating).to_numpy()
        allowed = np.flatnonzero(mask)
        if not len(allowed):
            return []

        q = np.asarray(self.encoder([query]), dtype=np.float32)[0]
        sem = self.E[allowed] @ q
        sem_rank = allowed[np.argsort(sem)[::-1][: self.depth]].tolist()

        kw = (self.X[allowed] @ self.vec.transform([query]).T).toarray().ravel()
        kw_order = np.argsort(kw)[::-1][: self.depth]
        kw_rank = allowed[kw_order[kw[kw_order] > 0]].tolist()

        results, seen_text = [], set()
        for doc, score in rrf([kw_rank, sem_rank]):
            text = str(self.df.at[doc, "content"]).strip().lower()
            if text in seen_text:
                continue
            seen_text.add(text)
            results.append(review_card(self.df.iloc[doc], score=score))
            if len(results) >= k:
                break
        return results
