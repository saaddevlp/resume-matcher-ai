
import pytest

from matcher.ranking.hybrid_matcher import rank_candidate

@pytest.fixture
def job():
    return {
        "mandatory_skills": ["Python", "FastAPI", "SQL", "Pytest"],
        "preferred_skills": ["Docker", "AWS"],
        "description": (
            "Junior Python FastAPI developer building tested SQL REST APIs."
        ),
        "min_years_experience": 1,
    }


def test_score_stays_between_zero_and_100(job):
    resume = {
        "skills": ["Python", "SQL", "Pytest", "Docker"],
        "text": "Python SQL Pytest Docker REST API",
        "years_experience": 1,
    }

    result = rank_candidate(resume, job)

    assert 0.0 <= result["score"] <= 100.0


def test_mandatory_skill_cap_is_applied(job):
    resume = {
        "skills": ["Docker", "AWS"],
        "text": (
            "Experienced developer with Docker and AWS "
            "cloud deployment experience."
        ),
        "years_experience": 10,
    }

    result = rank_candidate(resume, job)

    assert result["mandatory_skill_coverage"] < 0.50
    assert result["mandatory_skill_cap_applied"] is True
    assert result["score"] <= 55.0


def test_cap_is_not_applied_at_exact_threshold(job):
    resume = {
        "skills": ["Python", "FastAPI"],
        "text": "Python FastAPI developer",
        "years_experience": 1,
    }

    result = rank_candidate(resume, job)

    assert result["mandatory_skill_coverage"] == 0.50
    assert result["mandatory_skill_cap_applied"] is False


def test_missing_required_skills_are_reported(job):
    resume = {
        "skills": ["Python", "SQL"],
        "text": "Python developer using SQL",
        "years_experience": 1,
    }

    result = rank_candidate(resume, job)

    assert result["matched_required_skills"] == ["python", "sql"]
    assert result["missing_required_skills"] == ["fastapi", "pytest"]


def test_component_scores_stay_between_zero_and_100(job):
    resume = {
        "skills": ["Python", "FastAPI", "SQL", "Pytest", "Docker", "AWS"],
        "text": "Python FastAPI SQL Pytest Docker AWS developer",
        "years_experience": 20,
    }

    result = rank_candidate(resume, job)

    for component_score in result["components"].values():
        assert 0.0 <= component_score <= 100.0


def test_empty_resume_does_not_crash(job):
    resume = {
        "skills": [],
        "text": "",
        "years_experience": 0,
    }

    result = rank_candidate(resume, job)

    assert 0.0 <= result["score"] <= 55.0
    assert result["mandatory_skill_cap_applied"] is True
