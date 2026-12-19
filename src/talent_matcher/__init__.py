"""Explainable candidate-job matching with hybrid retrieval and a fairness audit."""

from .embedder import LSAEmbedder, SentenceTransformerEmbedder, get_embedder
from .ranker import WEIGHTS, Match, match, score_retrieved
from .retrieval import Candidate, HybridIndex
from .parsing import parse_job, parse_years

__all__ = [
    "Candidate", "HybridIndex", "LSAEmbedder", "SentenceTransformerEmbedder",
    "get_embedder", "Match", "match", "score_retrieved", "WEIGHTS",
    "parse_job", "parse_years",
]
__version__ = "0.1.0"
