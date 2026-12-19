"""Parse candidate experience and job postings into structured fields."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .skills import extract_skills

_YEARS = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def parse_years(text: str) -> float:
    """Largest 'N years' figure in the text, or 0.0 if none is stated."""
    values = [float(v) for v in _YEARS.findall(text)]
    return max(values, default=0.0)


@dataclass
class Job:
    id: str
    title: str
    text: str
    required: set[str]
    preferred: set[str]
    min_years: float


def parse_job(text: str, job_id: str = "job") -> Job:
    """Parse a job posting.

    Recognised lines (case-insensitive, all optional):
        Required: python, sql, ...
        Preferred: docker, ...
        Minimum years: 2
    If neither Required nor Preferred is present, every skill mentioned in the
    posting is treated as required.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    title = lines[0].strip() if lines else ""
    req_text, pref_text, min_years = "", "", 0.0
    for line in lines:
        low = line.lower().strip()
        if low.startswith("required:"):
            req_text = line.split(":", 1)[1]
        elif low.startswith("preferred:") or low.startswith("nice to have:"):
            pref_text = line.split(":", 1)[1]
        elif low.startswith("minimum years:"):
            numbers = _NUMBER.findall(line)
            min_years = float(numbers[0]) if numbers else 0.0

    required = extract_skills(req_text)
    preferred = extract_skills(pref_text) - required
    if not required and not preferred:
        required = extract_skills(text)
    return Job(job_id, title, text, required, preferred, min_years)
