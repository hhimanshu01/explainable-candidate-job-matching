"""JSON payloads shared by the web server and tests."""
from __future__ import annotations

from .evaluate import run as run_evaluation
from .ranker import match
from .retrieval import HybridIndex


def match_payload(index: HybridIndex, job_text: str, top_k: int = 10) -> dict:
    if not job_text.strip():
        raise ValueError("job posting is empty")
    job, matches = match(job_text, index, top_k=top_k)
    return {
        "job": {
            "title": job.title,
            "required": sorted(job.required),
            "preferred": sorted(job.preferred),
            "min_years": job.min_years,
        },
        "matches": [
            {
                "rank": rank,
                "candidate_id": m.candidate_id,
                "name": m.name,
                "score": round(m.score, 4),
                "features": {k: round(v, 4) for k, v in m.features.items()},
                "contributions": {k: round(v, 4) for k, v in m.contributions.items()},
                "matched_required": m.matched_required,
                "missing_required": m.missing_required,
                "matched_preferred": m.matched_preferred,
                "evidence": m.evidence,
            }
            for rank, m in enumerate(matches, 1)
        ],
    }


def evaluation_payload(n: int = 1000, jobs_per_family: int = 10, seed: int = 7) -> dict:
    result = run_evaluation(n=n, jobs_per_family=jobs_per_family, seed=seed)
    fair = result["fairness"]
    return {
        "candidates": result["candidates"],
        "jobs": result["jobs"],
        "metrics": result["metrics"],
        "fairness": {
            "k": fair["k"],
            "selection_rates": fair["selection_rates"],
            "disparate_impact_ratio": fair["disparate_impact_ratio"],
            "passes_four_fifths": fair["passes_four_fifths"],
        },
    }
