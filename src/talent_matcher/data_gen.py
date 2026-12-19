"""Synthetic candidates and job postings for development and evaluation.

No real personal data is produced. Each candidate has a ground-truth skill set
(`skills`) that is kept apart from the CV text, so retrieval can be evaluated
against known relevance labels. Text is written with noise: about 15% of real
skills are never mentioned, and skills appear under random synonyms.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .skills import TAXONOMY, surface_forms

FAMILIES: dict[str, dict] = {
    "search_ranking": {
        "title": "Search and Ranking Engineer",
        "required": ["python", "embeddings", "vector search", "ranking"],
        "preferred": ["retrieval", "faiss", "docker", "sql", "bm25"],
        "min_years": 2,
    },
    "nlp": {
        "title": "NLP Engineer",
        "required": ["python", "nlp", "llm"],
        "preferred": ["pytorch", "huggingface", "model evaluation", "rag"],
        "min_years": 2,
    },
    "data_engineering": {
        "title": "Data Engineer",
        "required": ["python", "sql", "etl", "airflow"],
        "preferred": ["spark", "aws", "postgresql", "git"],
        "min_years": 1,
    },
    "mlops": {
        "title": "MLOps Engineer",
        "required": ["docker", "kubernetes", "mlops", "python"],
        "preferred": ["aws", "gcp", "git", "fastapi"],
        "min_years": 2,
    },
}

FIRST_NAMES = ["Aarav", "Diya", "Kabir", "Meera", "Ishaan", "Ananya", "Rohan", "Sara",
               "Vikram", "Neha", "Arjun", "Priya", "Samir", "Kavya", "Tara", "Dev"]
LAST_NAMES = ["Mehta", "Sharma", "Verma", "Iyer", "Kapoor", "Singh", "Nair", "Gupta",
              "Reddy", "Joshi", "Khan", "Bose", "Patel", "Das", "Rao", "Malhotra"]
DEGREES = ["B.Tech", "B.E.", "B.Sc.", "M.Tech", "M.Sc.", "PhD"]
GROUPS = ["group_a", "group_b"]  # synthetic labels for the fairness audit only

SINGLE_TEMPLATES = [
    "Hands-on experience with {a} in production.",
    "Built projects using {a}.",
    "Worked with {a} on a team of engineers.",
]
PAIR_TEMPLATES = [
    "Delivered features involving {a} and {b}.",
    "Used {a} together with {b} day to day.",
]


@dataclass
class LatentCandidate:
    id: str
    name: str
    text: str
    years: float
    skills: frozenset  # ground truth, not shown to the matcher
    family: str
    group: str

    def to_record(self) -> dict:
        return {"id": self.id, "name": self.name, "text": self.text, "group": self.group}


def _render(rng: random.Random, skill: str) -> str:
    forms = surface_forms(skill)
    return forms[0] if rng.random() < 0.6 else rng.choice(forms)


def _sentences(rng: random.Random, skills: list[str]) -> list[str]:
    items = list(skills)
    rng.shuffle(items)
    sentences = []
    for i in range(0, len(items), 2):
        chunk = [_render(rng, s) for s in items[i:i + 2]]
        if len(chunk) == 2:
            sentences.append(rng.choice(PAIR_TEMPLATES).format(a=chunk[0], b=chunk[1]))
        else:
            sentences.append(rng.choice(SINGLE_TEMPLATES).format(a=chunk[0]))
    return sentences


def make_candidate(rng: random.Random, idx: int) -> LatentCandidate:
    family = rng.choice(list(FAMILIES))
    spec = FAMILIES[family]
    skills: set[str] = set()
    for s in spec["required"]:
        if rng.random() < 0.7:
            skills.add(s)
    for s in spec["preferred"]:
        if rng.random() < 0.5:
            skills.add(s)
    skills.update(rng.sample(sorted(TAXONOMY), rng.randint(2, 4)))

    years = round(rng.uniform(0, 10), 1)
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    written = [s for s in sorted(skills) if rng.random() < 0.85]
    header = f"{name}. {rng.choice(DEGREES)} graduate with {years:g} years of experience."
    text = " ".join([header, *_sentences(rng, written)])
    return LatentCandidate(
        id=f"cand-{idx:05d}", name=name, text=text, years=years,
        skills=frozenset(skills), family=family, group=rng.choice(GROUPS),
    )


def generate_population(n: int, seed: int = 7) -> list[LatentCandidate]:
    rng = random.Random(seed)
    return [make_candidate(rng, i) for i in range(n)]


def make_job(rng: random.Random, family: str, idx: int) -> dict:
    spec = FAMILIES[family]
    req_text = ", ".join(_render(rng, s) for s in spec["required"])
    pref_text = ", ".join(_render(rng, s) for s in spec["preferred"])
    text = (
        f"{spec['title']}\n"
        f"We are hiring a {spec['title'].lower()} to build and run search and AI systems.\n"
        f"Required: {req_text}\n"
        f"Preferred: {pref_text}\n"
        f"Minimum years: {spec['min_years']}\n"
    )
    return {"id": f"job-{family}-{idx:02d}", "family": family, "text": text,
            "required": list(spec["required"]), "min_years": spec["min_years"]}


def generate_jobs(per_family: int = 10, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    return [make_job(rng, family, i) for family in FAMILIES for i in range(per_family)]


def relevance(candidate: LatentCandidate, job: dict) -> int:
    """Graded ground truth from 0 (no fit) to 3 (every required skill, enough years)."""
    required = set(job["required"])
    coverage = len(required & candidate.skills) / len(required)
    meets_years = candidate.years >= job["min_years"]
    if coverage == 1 and meets_years:
        return 3
    if coverage >= 0.75:
        return 2
    if coverage >= 0.5:
        return 1
    return 0


def write_candidates(population: list[LatentCandidate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for cand in population:
            fh.write(json.dumps(cand.to_record(), ensure_ascii=False) + "\n")
