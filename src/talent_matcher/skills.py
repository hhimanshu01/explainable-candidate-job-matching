"""Skill taxonomy, synonym normalisation and skill extraction.

Different people write the same skill in different ways ("k8s", "Kubernetes",
"K8S"). Every surface form is mapped to one canonical skill name so that the
rest of the pipeline compares like with like.
"""
from __future__ import annotations

import re

# canonical skill -> list of alternative surface forms
TAXONOMY: dict[str, list[str]] = {
    "python": ["python3"],
    "sql": [],
    "postgresql": ["postgres", "psql"],
    "git": ["github", "version control"],
    "docker": ["containers", "containerization"],
    "kubernetes": ["k8s"],
    "aws": ["amazon web services"],
    "gcp": ["google cloud", "google cloud platform"],
    "pytorch": ["torch"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "huggingface": ["hugging face", "transformers library"],
    "machine learning": ["ml", "deep learning"],
    "mlops": ["ml ops", "model deployment", "ml pipelines"],
    "embeddings": ["sentence embeddings", "word embeddings", "embedding models"],
    "vector search": ["vector database", "vector databases", "approximate nearest neighbor", "ann search"],
    "faiss": [],
    "pgvector": [],
    "retrieval": ["information retrieval", "semantic search"],
    "ranking": ["learning to rank", "ltr", "re-ranking", "reranking", "rankings"],
    "bm25": ["okapi bm25"],
    "nlp": ["natural language processing"],
    "llm": ["llms", "large language models", "large language model", "gpt", "llama"],
    "rag": ["retrieval augmented generation", "retrieval-augmented generation"],
    "model evaluation": ["evaluation metrics"],
    "etl": ["data pipelines", "data pipeline"],
    "airflow": ["apache airflow"],
    "spark": ["pyspark", "apache spark"],
    "fastapi": [],
    "javascript": ["js"],
    "react": ["reactjs", "react.js"],
    "pandas": [],
    "statistics": ["statistical analysis"],
    "mcp": ["model context protocol"],
    "tensorflow": [],
    "recommender systems": ["recsys", "recommendation systems"],
}

# surface form (lower-case) -> canonical name
_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in TAXONOMY.items():
    for _surface in [_canon, *_aliases]:
        _ALIAS_TO_CANON[_surface.lower()] = _canon

# Longest surface forms first so "machine learning" wins over "ml" and
# "vector database" wins over "vector". Word boundaries stop "ml" matching "xml".
_PATTERN = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(s) for s in sorted(_ALIAS_TO_CANON, key=len, reverse=True))
    + r")(?![a-z0-9])"
)


def canonical(term: str) -> str | None:
    """Return the canonical skill for a single term, or None if unknown."""
    return _ALIAS_TO_CANON.get(term.strip().lower())


def extract_skills(text: str) -> set[str]:
    """Return the set of canonical skills mentioned anywhere in `text`."""
    return {_ALIAS_TO_CANON[m.group(1)] for m in _PATTERN.finditer(text.lower())}


def surface_forms(skill: str) -> list[str]:
    """All ways of writing a canonical skill, canonical form first."""
    return [skill, *TAXONOMY[skill]]
