import math

from talent_matcher.bm25 import BM25, tokenize
from talent_matcher.data_gen import generate_population, relevance, make_job, FAMILIES
from talent_matcher.embedder import LSAEmbedder
from talent_matcher.fairness import audit
from talent_matcher.parsing import parse_job
from talent_matcher.ranker import WEIGHTS, match, score_retrieved
from talent_matcher.retrieval import Candidate, HybridIndex
import random


def _small_index(n=300, seed=3):
    pop = generate_population(n, seed)
    cands = [Candidate.from_text(p.id, p.name, p.text, p.group) for p in pop]
    return pop, cands, HybridIndex(cands, LSAEmbedder(seed=0))


def test_bm25_ranks_document_with_query_term_first():
    docs = [tokenize("python sql etl"), tokenize("java spring boot"), tokenize("python pytorch")]
    scores = BM25(docs).scores(tokenize("pytorch"))
    assert scores.argmax() == 2 and scores[0] == 0


def test_contributions_sum_exactly_to_score():
    _, cands, index = _small_index()
    job = parse_job("Search Engineer\nRequired: python, embeddings, ranking\nMinimum years: 2")
    retrieved = index.retrieve(job.text, top_n=50)
    for m in score_retrieved(job, index, retrieved):
        assert math.isclose(sum(m.contributions.values()), m.score, abs_tol=1e-12)
        assert 0.0 <= m.score <= 1.0 + 1e-9
        assert set(m.contributions) == set(WEIGHTS)


def test_missing_and_matched_required_are_consistent():
    _, cands, index = _small_index()
    job, matches = match("Data Engineer\nRequired: python, sql, etl\nMinimum years: 1", index, top_k=20)
    for m in matches:
        assert set(m.matched_required).isdisjoint(m.missing_required)
        assert set(m.matched_required) | set(m.missing_required) == job.required


def test_group_label_does_not_change_scores():
    """The protected attribute must not influence the ranking."""
    _, cands, index = _small_index()
    job_text = "NLP Engineer\nRequired: python, nlp, llm\nMinimum years: 2"
    job, before = match(job_text, index, top_k=10)
    for c in cands:
        c.group = "group_b" if c.group == "group_a" else "group_a"
    _, after = match(job_text, index, top_k=10)
    assert [(m.candidate_id, round(m.score, 12)) for m in before] == \
           [(m.candidate_id, round(m.score, 12)) for m in after]


def test_relevance_labels_are_graded():
    pop = generate_population(50, 1)
    spec = make_job(random.Random(0), "nlp", 0)
    labels = {relevance(p, spec) for p in pop}
    assert labels <= {0, 1, 2, 3}


def test_pipeline_surfaces_people_with_the_required_skills():
    pop, cands, index = _small_index(n=600, seed=5)
    spec_job = make_job(random.Random(2), "search_ranking", 0)
    _, matches = match(spec_job["text"], index, top_k=10)
    by_id = {p.id: p for p in pop}
    # The top results should, on average, cover more required skills than the pool.
    top_cov = sum(len(by_id[m.candidate_id].skills & set(spec_job["required"])) for m in matches) / len(matches)
    pool_cov = sum(len(p.skills & set(spec_job["required"])) for p in pop) / len(pop)
    assert top_cov > pool_cov


def test_fairness_audit_flags_disparate_impact():
    groups = {f"c{i}": ("a" if i < 50 else "b") for i in range(100)}
    # Every job puts group a at the top and group b at the bottom.
    results = {f"j{j}": [f"c{i}" for i in range(100)] for j in range(5)}
    report = audit(results, groups, k=10)
    assert report["selection_rates"]["a"] > report["selection_rates"]["b"]
    assert report["disparate_impact_ratio"] == 0.0
    assert report["passes_four_fifths"] is False


def test_fairness_audit_passes_for_balanced_selection():
    groups = {f"c{i}": ("a" if i % 2 else "b") for i in range(100)}
    results = {f"j{j}": [f"c{i}" for i in range(100)] for j in range(5)}
    report = audit(results, groups, k=100)
    assert report["disparate_impact_ratio"] == 1.0
    assert report["passes_four_fifths"] is True
