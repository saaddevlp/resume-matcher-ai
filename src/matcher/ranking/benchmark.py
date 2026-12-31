import json
import math
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_DIR / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
GOLDEN_BENCHMARK_PATH = DATA_DIR / "golden_benchmark.jsonl"

sys.path.insert(0, str(PROJECT_DIR / "src"))

from matcher.ranking.hybrid_matcher import rank_candidate


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def normalize(skills):
    return {str(s).strip().casefold() for s in skills if str(s).strip()}


def required_only_score(candidate_skills_raw, required_skills_raw):
    candidate_skills = normalize(candidate_skills_raw)
    required = normalize(required_skills_raw)
    return (
        len(candidate_skills & required) / len(required)
        if required else 0.0
    )


def required_preferred_score(
    candidate_skills_raw,
    required_skills_raw,
    preferred_skills_raw,
):
    candidate_skills = normalize(candidate_skills_raw)
    required = normalize(required_skills_raw)
    preferred = normalize(preferred_skills_raw)

    required_coverage = (
        len(candidate_skills & required) / len(required)
        if required else 1.0
    )
    preferred_coverage = (
        len(candidate_skills & preferred) / len(preferred)
        if preferred else 1.0
    )

    return 0.75 * required_coverage + 0.25 * preferred_coverage


def precision_at_k(rows, score_key, k=5, relevance_threshold=1):
    ranked = sorted(
        rows,
        key=lambda row: (-row[score_key], row["candidate_id"]),
    )[:k]
    return (
        sum(1 for row in ranked if row["relevant"] >= relevance_threshold)
        / len(ranked)
        if ranked else 0.0
    )


def ndcg_at_k(rows, score_key, k=10):
    ranked = sorted(
        rows,
        key=lambda row: (-row[score_key], row["candidate_id"]),
    )[:k]
    ideal = sorted(rows, key=lambda row: -row["relevant"])[:k]

    def dcg(items):
        return sum(
            (2 ** row["relevant"] - 1) / math.log2(rank + 1)
            for rank, row in enumerate(items, start=1)
        )

    ideal_dcg = dcg(ideal)
    return dcg(ranked) / ideal_dcg if ideal_dcg else 0.0


def evaluate_golden_benchmark():
    records = load_jsonl(GOLDEN_BENCHMARK_PATH)
    by_job = {}

    for record in records:
        hybrid_result = rank_candidate(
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
        by_job.setdefault(record["job_id"], []).append({
            "candidate_id": record["candidate_id"],
            "relevant": int(record["relevance"]),
            "required_only": required_only_score(
                record["candidate_skills"], record["mandatory_skills"]
            ),
            "required_preferred": required_preferred_score(
                record["candidate_skills"],
                record["mandatory_skills"],
                record["preferred_skills"],
            ),
            "hybrid": hybrid_result["score"],
        })

    return by_job, len(records)


def evaluate_synthetic_benchmark():
    candidates = {
        row["candidate_id"]: row
        for row in load_jsonl(SYNTHETIC_DIR / "candidates.jsonl")
    }
    jobs = {
        row["job_id"]: row
        for row in load_jsonl(SYNTHETIC_DIR / "jobs.jsonl")
    }
    outcomes = load_jsonl(SYNTHETIC_DIR / "outcomes.jsonl")

    by_job = {}
    for outcome in outcomes:
        candidate = candidates[outcome["candidate_id"]]
        job = jobs[outcome["job_id"]]

        hybrid_result = rank_candidate(
            {
                "skills": candidate.get("raw_skills", []),
                "text": candidate.get("resume_text", ""),
                "years_experience": candidate.get("years_exp", 0),
            },
            {
                "mandatory_skills": job.get("required_skills", []),
                "preferred_skills": job.get("preferred_skills", []),
                "description": " ".join([
                    job.get("title", ""),
                    *job.get("required_skills", []),
                    *job.get("preferred_skills", []),
                ]),
                "min_years_experience": 0,
            },
        )

        by_job.setdefault(job["job_id"], []).append({
            "candidate_id": candidate["candidate_id"],
            "relevant": int(outcome["shortlisted"]),
            "required_only": required_only_score(
                candidate.get("raw_skills", []),
                job.get("required_skills", []),
            ),
            "required_preferred": required_preferred_score(
                candidate.get("raw_skills", []),
                job.get("required_skills", []),
                job.get("preferred_skills", []),
            ),
            "hybrid": hybrid_result["score"],
        })

    return by_job, len(outcomes)


def print_report(title, by_job, total_pairs, relevance_threshold=1):
    methods = ["required_only", "required_preferred", "hybrid"]
    metrics = {method: {"p5": [], "ndcg10": []} for method in methods}

    for rows in by_job.values():
        for method in methods:
            metrics[method]["p5"].append(
                precision_at_k(
                    rows, method, k=5, relevance_threshold=relevance_threshold
                )
            )
            metrics[method]["ndcg10"].append(ndcg_at_k(rows, method, k=10))

    print(f"\n=== {title} ===")
    print(f"Jobs evaluated: {len(by_job)}")
    print(f"Application pairs evaluated: {total_pairs}")
    print("\nMethod              Precision@5    NDCG@10")

    for method in methods:
        p5 = sum(metrics[method]["p5"]) / len(metrics[method]["p5"])
        ndcg = sum(metrics[method]["ndcg10"]) / len(metrics[method]["ndcg10"])
        print(f"{method:<20} {p5:.4f}         {ndcg:.4f}")


def main():
    golden_by_job, golden_total = evaluate_golden_benchmark()
    print_report(
        "Week 2 Golden Benchmark",
        golden_by_job,
        golden_total,
        relevance_threshold=2,
    )
    print("\nAssignment targets: Precision@5 >= 0.7500; NDCG@10 >= 0.8000")

    synthetic_by_job, synthetic_total = evaluate_synthetic_benchmark()
    print_report(
        "Week 1 Noisy Synthetic Reference",
        synthetic_by_job,
        synthetic_total,
        relevance_threshold=1,
    )


if __name__ == "__main__":
    main()
