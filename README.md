# explainable-candidate-job-matching

Explainable, fair candidate-job matching with hybrid search (BM25 + embeddings).

The system ranks candidates for a job posting, shows the reason for every score,
and audits selection rates across groups. It is built for the "AI Search &
Matching" problem: rank people for a role on skills, experience and context,
not keywords.

## Pipeline

```
job posting ──► parse skills/years ──┐
                                     ▼
candidate CVs ─► skill extraction ─► hybrid retrieval (BM25 + embeddings, RRF)
                                     │  top 100
                                     ▼
                       explainable ranker (5 weighted features)
                                     │
                                     ▼
          ranked list + per-feature contributions + CV evidence
                                     │
                                     ▼
                     fairness audit (selection rates, four-fifths rule)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

python -m pytest -q                                    # 17 tests
python -m talent_matcher.cli evaluate --n 1000         # metrics + fairness audit
python -m talent_matcher.cli serve                     # web UI at http://127.0.0.1:8000
python -m talent_matcher.cli match \
  --candidates data/candidates.jsonl \
  --job examples/job_search_engineer.txt --top 5 --explain
```

With Docker:

```bash
docker build -t skill-matcher .
docker run --rm skill-matcher                          # runs the tests
```

## Web UI

`python -m talent_matcher.cli serve` starts a single page at http://127.0.0.1:8000. Paste a job
posting, choose how many candidates to show, and see each score broken down by feature,
the matched and missing skills, the CV evidence, and the fairness report.

## Job posting format

Plain text. The first line is the title. These optional lines are recognised:

```
Required: Python, embeddings, vector search, ranking
Preferred: Docker, FAISS, PostgreSQL
Minimum years: 2
```

If no `Required:` or `Preferred:` line exists, every skill in the text counts as required.

## Results (synthetic data, 1,000 candidates, 40 jobs)

| Method | NDCG@10 | Precision@10 |
|---|---|---|
| Keyword only (BM25) | 0.586 | 0.738 |
| Semantic only (LSA) | 0.525 | 0.693 |
| Hybrid + explainable ranker | 0.913 | 0.990 |

These numbers are optimistic: the labels and the ranker share a skill model.
Validate on real, consented, labelled outcomes before trusting them.

## Layout

```
src/talent_matcher/
  skills.py      taxonomy, synonyms, skill extraction
  parsing.py     job-posting parser, "N years" extraction
  bm25.py        keyword retrieval (from scratch)
  embedder.py    LSA embeddings (default) or sentence-transformers
  retrieval.py   candidate model and hybrid index (RRF)
  ranker.py      explainable linear ranker and evidence extraction
  fairness.py    selection-rate audit, four-fifths rule
  data_gen.py    synthetic candidates and jobs with ground-truth labels
  evaluate.py    NDCG, precision, ablation, audit
  cli.py         command-line interface (generate, match, evaluate, serve)
  api.py         JSON payloads for the web UI
  web.py         standard-library web server (no extra dependencies)
  static/        single-page UI (index.html)
tests/           unit, pipeline and HTTP tests
docs/MODEL_CARD.md
```

## Optional: transformer embeddings

```bash
pip install sentence-transformers
python -m talent_matcher.cli match --embedder st:sentence-transformers/all-MiniLM-L6-v2 ...
```

The first run downloads the model. The default LSA embedder needs no download.

## Responsible use

Read `docs/MODEL_CARD.md` before using this on real people. Use only synthetic or
anonymised data for development. Keep a human reviewing every ranking.
