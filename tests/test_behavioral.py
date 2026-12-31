from copy import deepcopy

import pytest

from matcher.ranking.hybrid_matcher import rank_candidate


@pytest.fixture
def job():
    return {
        "mandatory_skills": ["Python", "FastAPI", "SQL", "Pytest"],
        "preferred_skills": ["Docker", "AWS"],
        "description": "Python FastAPI SQL API testing Docker AWS",
        "min_years_experience": 2,
    }


@pytest.fixture
def resume():
    return {
        "name": "Candidate One",
        "city": "Islamabad",
        "skills": ["Python", "FastAPI", "SQL", "Pytest", "Docker"],
        "text": "Python FastAPI SQL API testing Docker",
        "years_experience": 2,
    }


def score(resume, job):
    return rank_candidate(resume, job)["score"]


def test_removing_required_skill_lowers_score(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["skills"].remove("Pytest")

    assert score(changed, job) < original


def test_adding_missing_required_skill_does_not_lower_score(job):
    resume = {
        "skills": ["Python", "FastAPI", "SQL"],
        "text": "Python FastAPI SQL API testing",
        "years_experience": 2,
    }
    original = score(resume, job)

    changed = deepcopy(resume)
    changed["skills"].append("Pytest")

    assert score(changed, job) >= original


def test_changing_candidate_name_does_not_change_score(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["name"] = "Ali Khan"

    assert score(changed, job) == original


def test_changing_city_does_not_change_score(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["city"] = "Lahore"

    assert score(changed, job) == original


def test_extra_resume_whitespace_does_not_change_score(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["text"] = "   " + resume["text"] + "   "

    assert score(changed, job) == original


def test_skill_matching_is_case_insensitive(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["skills"] = [skill.upper() for skill in resume["skills"]]

    assert score(changed, job) == original


def test_duplicate_skills_do_not_change_score(resume, job):
    original = score(resume, job)
    changed = deepcopy(resume)
    changed["skills"] += ["Python", "SQL"]

    assert score(changed, job) == original


def test_empty_resume_has_valid_score(job):
    result = rank_candidate(
        {"skills": [], "text": "", "years_experience": 0},
        job,
    )

    assert 0 <= result["score"] <= 100
    assert set(result["missing_required_skills"]) == {
        "python", "fastapi", "sql", "pytest"
    }
