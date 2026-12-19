"""Dense text embeddings behind one small interface.

Two backends:
  * LSAEmbedder (default): TF-IDF + truncated SVD. Needs no model download,
    so it runs offline and in CI. Captures word co-occurrence, not deep meaning.
  * SentenceTransformerEmbedder: pretrained transformer embeddings. Needs the
    optional `sentence-transformers` package and the model weights.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class LSAEmbedder:
    name = "lsa-tfidf-svd"

    def __init__(self, dim: int = 128, seed: int = 0):
        self.dim = dim
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english"
        )
        matrix = self.vectorizer.fit_transform(texts)
        k = max(2, min(self.dim, matrix.shape[0] - 1, matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.svd.fit(matrix)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None or self.svd is None:
            raise RuntimeError("call fit() before encode()")
        return normalize(self.svd.transform(self.vectorizer.transform(texts)))


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained: nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True))


def get_embedder(spec: str = "lsa", seed: int = 0):
    """'lsa' or 'st:<huggingface-model-name>'."""
    if spec == "lsa":
        return LSAEmbedder(seed=seed)
    if spec.startswith("st:"):
        return SentenceTransformerEmbedder(spec[3:])
    raise ValueError(f"unknown embedder spec: {spec}")
