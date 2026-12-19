"""Fairness audit: compares selection rates across groups in the top-k results.

Uses the four-fifths rule from US employment guidance: if the lowest group's
selection rate is below 80% of the highest group's, the result needs review.
This is a screening signal, not a legal determination.
"""
from __future__ import annotations

from collections import Counter

FOUR_FIFTHS = 0.8


def audit(results: dict[str, list[str]], groups: dict[str, str], k: int = 10) -> dict:
    """results: job_id -> ranked candidate ids (the full pool, best first).
    groups: candidate id -> group label. Each job's pool is every candidate."""
    if not results:
        raise ValueError("no results to audit")
    applicants = Counter(groups.values())
    selected: Counter = Counter()
    for ranked in results.values():
        for cid in ranked[:k]:
            selected[groups[cid]] += 1
    n_jobs = len(results)
    rates = {g: selected[g] / (applicants[g] * n_jobs) for g in applicants}
    highest = max(rates.values())
    ratio = min(rates.values()) / highest if highest > 0 else 1.0
    return {
        "k": k,
        "selection_rates": rates,
        "disparate_impact_ratio": ratio,
        "passes_four_fifths": ratio >= FOUR_FIFTHS,
    }
