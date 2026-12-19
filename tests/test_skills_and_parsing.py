from talent_matcher.parsing import parse_job, parse_years
from talent_matcher.skills import canonical, extract_skills


def test_synonyms_map_to_one_canonical_skill():
    assert extract_skills("Ran workloads on K8s and Postgres") == {"kubernetes", "postgresql"}
    assert canonical("Sklearn") == "scikit-learn"


def test_word_boundaries_prevent_false_matches():
    # "ml" must not match inside "xml"; "sql" must not match inside "postgresql"
    assert "machine learning" not in extract_skills("Parsed XML feeds")
    assert "sql" not in extract_skills("Tuned PostgreSQL indexes")


def test_longest_surface_form_wins():
    assert "machine learning" in extract_skills("Five years of ML and deep learning")
    assert "vector search" in extract_skills("Built a vector database for search")


def test_parse_years_takes_largest_figure():
    assert parse_years("Engineer with 4.5 years of experience") == 4.5
    assert parse_years("3+ yrs in data, 7 years in total") == 7.0
    assert parse_years("No experience stated") == 0.0


def test_parse_job_required_preferred_and_min_years():
    job = parse_job(
        "Search Engineer\nRequired: Python, embeddings, ranking\n"
        "Preferred: Docker, FAISS\nMinimum years: 2\n"
    )
    assert job.required == {"python", "embeddings", "ranking"}
    assert job.preferred == {"docker", "faiss"}
    assert job.min_years == 2.0


def test_parse_job_falls_back_to_all_skills_when_unstructured():
    job = parse_job("We use Python and SQL daily.")
    assert job.required == {"python", "sql"}
    assert job.preferred == set()
