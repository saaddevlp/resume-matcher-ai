
from fastapi.testclient import TestClient

from matcher.api.app import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_version"] == "hybrid-v1.0"


def test_valid_match_request():
    payload = {
        "candidate_resume": (
            "Python developer with experience in SQL, FastAPI, "
            "and machine learning."
        ),
        "candidate_years_exp": 2.0,
        "job_title": "Python Backend Developer",
        "required_skills": ["Python", "SQL", "Docker"],
        "preferred_skills": ["FastAPI", "Machine Learning"],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 200

    result = response.json()
    assert isinstance(result["score"], (int, float))
    assert "python" in [s.lower() for s in result["matched_required"]]
    assert "docker" in [s.lower() for s in result["missing_required"]]
    assert result["model_version"] == "hybrid-v1.0"
    assert result["latency_ms"] >= 0
    assert result["request_id"]


def test_missing_required_skills():
    payload = {
        "candidate_resume": "I have experience with Python only.",
        "candidate_years_exp": 1.0,
        "job_title": "Backend Developer",
        "required_skills": ["Python", "Docker"],
        "preferred_skills": [],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 200
    assert response.json()["missing_required"]


def test_invalid_payload_returns_422():
    payload = {
        "candidate_resume": "Python developer",
        "candidate_years_exp": -1,
        "job_title": "Backend Developer",
        "required_skills": ["Python"],
        "preferred_skills": [],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_more_than_100_required_skills_returns_422():
    payload = {
        "candidate_resume": "Python developer",
        "candidate_years_exp": 1.0,
        "job_title": "Backend Developer",
        "required_skills": [f"skill-{i}" for i in range(101)],
        "preferred_skills": [],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_more_than_100_combined_skills_returns_422():
    payload = {
        "candidate_resume": "Python developer",
        "candidate_years_exp": 1.0,
        "job_title": "Backend Developer",
        "required_skills": [f"required-{i}" for i in range(60)],
        "preferred_skills": [f"preferred-{i}" for i in range(41)],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_oversized_resume_returns_422():
    payload = {
        "candidate_resume": "a" * 60_000,
        "candidate_years_exp": 1.0,
        "job_title": "Backend Developer",
        "required_skills": ["Python"],
        "preferred_skills": [],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422


def test_resume_utf8_byte_limit_returns_422():
    # Each "é" takes two bytes in UTF-8.
    payload = {
        "candidate_resume": "é" * 26_000,
        "candidate_years_exp": 1.0,
        "job_title": "Backend Developer",
        "required_skills": ["Python"],
        "preferred_skills": [],
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/match", json=payload)

    assert response.status_code == 422
