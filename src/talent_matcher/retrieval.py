"""Stage 1: hybrid retrieval. Keyword (BM25) and semantic (embedding) signals
are fused with Reciprocal Rank Fusion, so a candidate found by either signal
reaches the ranker."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25, tokenize
from .parsing import parse_years
from .skills import extract_skills


@dataclass
class Candidate:
    id: str
    name: str
    text: str
    group: str | None = None  # protected attribute: used only by the fairness audit
    skills: set[str] = field(default_factory=set)
    years: float = 0.0

    @classmethod
    def from_text(cls, id: str, name: str, text: str, group: str | None = None) -> "Candidate":
        return cls(id, name, text, group, extract_skills(text), parse_years(text))


def _ranks(scores: np.ndarray) -> np.ndarray:
    """Rank of each item, 0 = best."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(len(scores))
    return ranks


class HybridIndex:
    def __init__(self, candidates: list[Candidate], embedder):
        self.candidates = candidates
        self.bm25 = BM25([tokenize(c.text) for c in candidates])
        self.embedder = embedder
        texts = [c.text for c in candidates]
        embedder.fit(texts)
        self.vectors = embedder.encode(texts)

    def signals(self, job_text: str) -> tuple[np.ndarray, np.ndarray]:
        """Raw keyword and semantic scores for every candidate."""
        keyword = self.bm25.scores(tokenize(job_text))
        query_vec = self.embedder.encode([job_text])[0]
        semantic = self.vectors @ query_vec
        return keyword, semantic

    def retrieve(self, job_text: str, mode: str = "hybrid", top_n: int = 100,
                 rrf_k: int = 60) -> dict[int, dict[str, float]]:
        """Return the top_n candidates as {index: {"bm25": .., "dense": ..}}.

        mode: "hybrid" (RRF of both signals), "bm25" or "dense".
        """
        keyword, semantic = self.signals(job_text)
        if mode == "bm25":
            fused = keyword
        elif mode == "dense":
            fused = semantic
        elif mode == "hybrid":
            fused = 1.0 / (rrf_k + _ranks(keyword) + 1) + 1.0 / (rrf_k + _ranks(semantic) + 1)
        else:
            raise ValueError(f"unknown mode: {mode}")
        top = np.argsort(-fused, kind="stable")[:top_n]
        return {int(i): {"bm25": float(keyword[i]), "dense": float(semantic[i])} for i in top}
