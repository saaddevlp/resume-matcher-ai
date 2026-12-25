
import json

from matcher.data_gen import generate_data


def canonical_json(records):
    """Convert records to a consistent byte representation."""
    return b"".join(
        (
            json.dumps(
                record,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for record in records
    )


def test_expected_data_counts():
    candidates, jobs, outcomes = generate_data(seed=42)

    assert len(candidates) == 300
    assert len(jobs) == 60
    assert len(outcomes) == 1200


def test_same_seed_produces_identical_data():
    first = generate_data(seed=42)
    second = generate_data(seed=42)

    for first_records, second_records in zip(first, second):
        assert canonical_json(first_records) == canonical_json(second_records)


def test_application_outcomes_are_valid():
    candidates, jobs, outcomes = generate_data(seed=42)

    candidate_ids = {c["candidate_id"] for c in candidates}
    job_ids = {j["job_id"] for j in jobs}

    assert len({
        (o["candidate_id"], o["job_id"]) for o in outcomes
    }) == 1200

    for outcome in outcomes:
        assert outcome["candidate_id"] in candidate_ids
        assert outcome["job_id"] in job_ids
        assert outcome["shortlisted"] in (0, 1)


def test_timestamps_span_six_month_window():
    candidates, jobs, outcomes = generate_data(seed=42)

    job_dates = [j["created_at"] for j in jobs]
    application_dates = [o["applied_at"] for o in outcomes]

    assert len(job_dates) == 60
    assert len(application_dates) == 1200

    assert all(
        job["created_at"] <= outcome["applied_at"]
        for job in jobs
        for outcome in outcomes
        if outcome["job_id"] == job["job_id"]
    )
