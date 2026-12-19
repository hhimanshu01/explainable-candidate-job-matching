"""Stage 2: an explainable ranker.

The score is a weighted sum of five features in [0, 1]. Because it is linear,
each feature's contribution is exact: the contributions add up to the score,
so the explanation shown to a recruiter is the real reason for the score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parsing import Job, parse_job
from .retrieval import Candidate, HybridIndex
from .skills import extract_skills

WEIGHTS: dict[str, float] = {
    "required_coverage": 0.35,
    "preferred_coverage": 0.15,
    "experience_fit": 0.15,
    "keyword_match": 0.15,
    "semantic_match": 0.20,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


@dataclass
class Match:
    candidate_id: str
    name: str
    score: float
    features: dict[str, float]
    contributions: dict[str, float]
    matched_required: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    matched_preferred: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)


def _evidence(text: str, skills: set[str], limit: int = 3) -> list[str]:
    """Sentences from the CV that mention one of the matched skills."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", text) if s.strip()]
    out = []
    for sentence in sentences:
        if extract_skills(sentence) & skills:
            out.append(sentence)
        if len(out) == limit:
            break
    return out


def score_retrieved(job: Job, index: HybridIndex, retrieved: dict[int, dict[str, float]],
                    weights: dict[str, float] = WEIGHTS) -> list[Match]:
    if not retrieved:
        return []
    max_keyword = max(sig["bm25"] for sig in retrieved.values()) or 1.0
    matches: list[Match] = []
    for idx, sig in retrieved.items():
        cand: Candidate = index.candidates[idx]
        req_hit = job.required & cand.skills
        pref_hit = job.preferred & cand.skills
        features = {
            "required_coverage": len(req_hit) / len(job.required) if job.required else 0.0,
            "preferred_coverage": len(pref_hit) / len(job.preferred) if job.preferred else 0.0,
            "experience_fit": min(cand.years / job.min_years, 1.0) if job.min_years > 0 else 1.0,
            "keyword_match": sig["bm25"] / max_keyword,
            "semantic_match": max(0.0, sig["dense"]),
        }
        contributions = {name: weights[name] * features[name] for name in weights}
        matches.append(Match(
            candidate_id=cand.id,
            name=cand.name,
            score=sum(contributions.values()),
            features=features,
            contributions=contributions,
            matched_required=sorted(req_hit),
            missing_required=sorted(job.required - cand.skills),
            matched_preferred=sorted(pref_hit),
            evidence=_evidence(cand.text, req_hit | pref_hit),
        ))
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches


def match(job_text: str, index: HybridIndex, top_n: int = 100, top_k: int = 10,
          job_id: str = "job") -> tuple[Job, list[Match]]:
    """Full pipeline: parse the job, retrieve candidates, score and explain."""
    job = parse_job(job_text, job_id)
    retrieved = index.retrieve(job.text, mode="hybrid", top_n=top_n)
    return job, score_retrieved(job, index, retrieved)[:top_k]
