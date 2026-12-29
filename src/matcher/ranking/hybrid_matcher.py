
import json
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "ranking_weights.json"
)


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load ranking weights and guardrail settings from JSON."""
    with Path(config_path).open("r", encoding="utf-8") as file:
        config = json.load(file)

    weights = config["weights"]
    expected = {
        "mandatory_skill_coverage",
        "preferred_skill_coverage",
        "text_similarity_cosine",
        "experience_alignment",
    }

    if set(weights) != expected:
        raise ValueError("Configuration must define all four ranking weights.")

    if any(not 0 <= value <= 1 for value in weights.values()):
        raise ValueError("Every ranking weight must be between 0 and 1.")

    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("Ranking weights must sum to 1.0.")

    return config


def _coverage(candidate_skills: set[str], target_skills: set[str]) -> float:
    """Return the proportion of target skills found in the candidate."""
    if not target_skills:
        return 1.0

    return len(candidate_skills & target_skills) / len(target_skills)


def _text_similarity(resume_text: str, job_text: str) -> float:
    """Calculate TF-IDF cosine similarity, safely handling empty text."""
    if not resume_text.strip() or not job_text.strip():
        return 0.0

    try:
        matrix = TfidfVectorizer(
            sublinear_tf=True,
            stop_words="english",
        ).fit_transform([resume_text, job_text])

        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    except ValueError:
        # For example, both texts contain only stop words.
        return 0.0


def rank_candidate(
    resume: dict[str, Any],
    job: dict[str, Any],
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Score one resume against one job.

    Resume fields:
      skills, text, years_experience

    Job fields:
      mandatory_skills, preferred_skills, description,
      min_years_experience
    """
    config = load_config(config_path)
    weights = config["weights"]

    candidate_skills = {
        str(skill).strip().casefold()
        for skill in resume.get("skills", [])
        if str(skill).strip()
    }
    mandatory = {
        str(skill).strip().casefold()
        for skill in job.get("mandatory_skills", [])
        if str(skill).strip()
    }
    preferred = {
        str(skill).strip().casefold()
        for skill in job.get("preferred_skills", [])
        if str(skill).strip()
    }

    mandatory_coverage = _coverage(candidate_skills, mandatory)
    preferred_coverage = _coverage(candidate_skills, preferred)

    resume_text = str(resume.get("text", ""))
    job_text = str(job.get("description", ""))
    similarity = _text_similarity(resume_text, job_text)

    candidate_years = max(0.0, float(resume.get("years_experience", 0)))
    required_years = max(0.0, float(job.get("min_years_experience", 0)))

    if required_years == 0:
        experience_alignment = 1.0
    else:
        experience_alignment = min(candidate_years / required_years, 1.0)

    components = {
        "mandatory_skill_coverage": mandatory_coverage * 100,
        "preferred_skill_coverage": preferred_coverage * 100,
        "text_similarity_cosine": similarity * 100,
        "experience_alignment": experience_alignment * 100,
    }

    raw_score = sum(
        weights[name] * components[name]
        for name in weights
    )

    score = min(raw_score, config["maximum_component_score"])
    capped = mandatory_coverage < config["mandatory_skill_coverage_threshold"]

    if capped:
        score = min(score, config["maximum_score_below_threshold"])

    matched_required = sorted(candidate_skills & mandatory)
    missing_required = sorted(mandatory - candidate_skills)

    return {
        "score": round(score, 2),
        "raw_score": round(raw_score, 2),
        "mandatory_skill_coverage": round(mandatory_coverage, 4),
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "components": {
            name: round(value, 2)
            for name, value in components.items()
        },
        "weighted_contributions": {
            name: round(weights[name] * components[name], 2)
            for name in weights
        },
        "mandatory_skill_cap_applied": capped,
    }
