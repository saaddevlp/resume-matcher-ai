import json
import math
from pathlib import Path

import pytest

from matcher.ranking.hybrid_matcher import rank_candidate


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DATA = ROOT / "data" / "synthetic"
GOLDEN_BENCHMARK_PATH = ROOT / "data" / "golden_benchmark.jsonl"


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def precision_at_k(rows, k=5, relevance_threshold=1):
    ranked = sorted(
        rows,
        key=lambda row: (-row["score"], row["candidate_id"]),
    )[:k]
    if not ranked:
        return 0.0
    return sum(
        1 for row in ranked if row["relevant"] >= relevance_threshold
    ) / len(ranked)


def dcg_at_k(items, k=10):
    return sum(
        (2 ** row["relevant"] - 1) / math.log2(rank + 1)
        for rank, row in enumerate(items[:k], start=1)
    )


def ndcg_at_k(rows, k=10):
    ranked = sorted(
        rows,
        key=lambda row: (-row["score"], row["candidate_id"]),
    )[:k]
    ideal = sorted(rows, key=lambda row: -row["relevant"])[:k]

    ideal_dcg = dcg_at_k(ideal, k=k)
    return dcg_at_k(ranked, k=k) / ideal_dcg if ideal_dcg else 0.0


@pytest.fixture(scope="module")
def golden_evaluation():
    records = load_jsonl(GOLDEN_BENCHMARK_PATH)
    by_job = {}

    for record in records:
        result = rank_candidate(
            {
                "skills": record["candidate_skills"],
                "text": record["candidate_text"],
                "years_experience": record["candidate_years_experience"],
            },
            {
                "mandatory_skills": record["mandatory_skills"],
                "preferred_skills": record["preferred_skills"],
                "description": record["job_description"],
                "min_years_experience": record["min_years_experience"],
            },
        )
        by_job.setdefault(record["job_id"], []).append(
            {
                "candidate_id": record["candidate_id"],
                "relevant": int(record["relevance"]),
                "score": result["score"],
            }
        )

    return by_job


@pytest.fixture(scope="module")
def synthetic_evaluation():
    candidates = {
        row["candidate_id"]: row
        for row in load_jsonl(SYNTHETIC_DATA / "candidates.jsonl")
    }
    jobs = {
        row["job_id"]: row
        for row in load_jsonl(SYNTHETIC_DATA / "jobs.jsonl")
    }
    outcomes = load_jsonl(SYNTHETIC_DATA / "outcomes.jsonl")

    by_job = {}

    for outcome in outcomes:
        candidate = candidates[outcome["candidate_id"]]
        job = jobs[outcome["job_id"]]

        result = rank_candidate(
            {
                "skills": candidate.get("raw_skills", []),
                "text": candidate.get("resume_text", ""),
                "years_experience": candidate.get("years_exp", 0),
            },
            {
                "mandatory_skills": job.get("required_skills", []),
                "preferred_skills": job.get("preferred_skills", []),
                "description": " ".join(
                    [
                        job.get("title", ""),
                        *job.get("required_skills", []),
                        *job.get("preferred_skills", []),
                    ]
                ),
                "min_years_experience": 0,
            },
        )

        by_job.setdefault(job["job_id"], []).append(
            {
                "candidate_id": candidate["candidate_id"],
                "relevant": int(outcome["shortlisted"]),
                "score": result["score"],
            }
        )

    return by_job


def test_golden_benchmark_contains_expected_data(golden_evaluation):
    assert len(golden_evaluation) == 8
    assert sum(len(rows) for rows in golden_evaluation.values()) == 96


def test_precision_at_5_meets_assignment_target(golden_evaluation):
    mean_precision = sum(
        precision_at_k(rows, k=5, relevance_threshold=2)
        for rows in golden_evaluation.values()
    ) / len(golden_evaluation)

    assert mean_precision >= 0.75


def test_ndcg_at_10_meets_assignment_target(golden_evaluation):
    mean_ndcg = sum(
        ndcg_at_k(rows, k=10) for rows in golden_evaluation.values()
    ) / len(golden_evaluation)

    assert mean_ndcg >= 0.80


def test_ndcg_matches_exact_dcg_over_idcg_definition():
    rows = [
        {"candidate_id": "C1", "relevant": 3, "score": 90.0},
        {"candidate_id": "C2", "relevant": 0, "score": 80.0},
        {"candidate_id": "C3", "relevant": 2, "score": 70.0},
    ]
    dcg = (2**3 - 1) / math.log2(2) + (2**0 - 1) / math.log2(3) + (2**2 - 1) / math.log2(4)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**0 - 1) / math.log2(4)
    assert ndcg_at_k(rows, k=10) == pytest.approx(dcg / idcg)


def test_synthetic_benchmark_contains_expected_evaluation_data(synthetic_evaluation):
    assert len(synthetic_evaluation) == 60
    assert sum(len(rows) for rows in synthetic_evaluation.values()) == 1200


def test_synthetic_precision_at_5_is_in_valid_range(synthetic_evaluation):
    values = [
        precision_at_k(rows, k=5, relevance_threshold=1)
        for rows in synthetic_evaluation.values()
    ]
    mean_precision = sum(values) / len(values)

    assert 0.0 <= mean_precision <= 1.0


def test_synthetic_ndcg_at_10_is_in_valid_range(synthetic_evaluation):
    values = [ndcg_at_k(rows, k=10) for rows in synthetic_evaluation.values()]
    mean_ndcg = sum(values) / len(values)

    assert 0.0 <= mean_ndcg <= 1.0
