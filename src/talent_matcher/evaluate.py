"""Offline evaluation: compares keyword-only, semantic-only and the full pipeline
on synthetic jobs with known relevance labels, then runs the fairness audit."""
from __future__ import annotations

import numpy as np

from .bm25 import tokenize
from .data_gen import generate_jobs, generate_population, relevance
from .embedder import LSAEmbedder
from .fairness import audit
from .parsing import parse_job
from .ranker import score_retrieved
from .retrieval import Candidate, HybridIndex


def ndcg_at_k(ranked: list[str], labels: dict[str, int], k: int = 10) -> float:
    gains = [2 ** labels.get(c, 0) - 1 for c in ranked[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum((2 ** l - 1) / np.log2(i + 2) for i, l in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def precision_at_k(ranked: list[str], labels: dict[str, int], k: int = 10,
                   threshold: int = 2) -> float:
    top = ranked[:k]
    return sum(labels.get(c, 0) >= threshold for c in top) / k


def run(n: int = 1000, jobs_per_family: int = 10, seed: int = 7, top_n: int = 100,
        k: int = 10, embedder=None) -> dict:
    population = generate_population(n, seed)
    job_specs = generate_jobs(jobs_per_family, seed + 4)
    candidates = [Candidate.from_text(p.id, p.name, p.text, p.group) for p in population]
    index = HybridIndex(candidates, embedder or LSAEmbedder(seed=seed))
    groups = {p.id: p.group for p in population}

    scores = {"keyword only (BM25)": [], "semantic only (LSA)": [],
              "hybrid + explainable ranker": []}
    audit_results: dict[str, list[str]] = {}

    for spec in job_specs:
        job = parse_job(spec["text"], spec["id"])
        labels = {p.id: relevance(p, spec) for p in population}
        ids = [c.id for c in candidates]

        keyword, semantic = index.signals(job.text)
        order_keyword = [ids[i] for i in np.argsort(-keyword, kind="stable")]
        order_semantic = [ids[i] for i in np.argsort(-semantic, kind="stable")]

        retrieved = index.retrieve(job.text, mode="hybrid", top_n=top_n)
        order_full = [m.candidate_id for m in score_retrieved(job, index, retrieved)]

        for name, order in [("keyword only (BM25)", order_keyword),
                            ("semantic only (LSA)", order_semantic),
                            ("hybrid + explainable ranker", order_full)]:
            scores[name].append((ndcg_at_k(order, labels, k),
                                 precision_at_k(order, labels, k)))
        audit_results[spec["id"]] = order_full[:k]

    table = {
        name: {"NDCG@10": float(np.mean([s[0] for s in vals])),
               "Precision@10": float(np.mean([s[1] for s in vals]))}
        for name, vals in scores.items()
    }
    return {
        "candidates": n,
        "jobs": len(job_specs),
        "metrics": table,
        "fairness": audit(audit_results, groups, k=k),
    }


def format_report(result: dict) -> str:
    lines = [f"Candidates: {result['candidates']}   Jobs: {result['jobs']}", "",
             f"{'method':32s} {'NDCG@10':>8s} {'P@10':>8s}"]
    for name, m in result["metrics"].items():
        lines.append(f"{name:32s} {m['NDCG@10']:8.3f} {m['Precision@10']:8.3f}")
    fair = result["fairness"]
    lines += ["", f"Selection rate by group (top-{fair['k']}):"]
    for group, rate in sorted(fair["selection_rates"].items()):
        lines.append(f"  {group}: {rate:.3f}")
    verdict = "PASS" if fair["passes_four_fifths"] else "REVIEW"
    lines.append(f"Disparate impact ratio: {fair['disparate_impact_ratio']:.3f} "
                 f"(four-fifths rule: {verdict})")
    return "\n".join(lines)
