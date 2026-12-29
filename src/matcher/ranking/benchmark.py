
import json
import math
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_DIR / "data" / "synthetic"

sys.path.insert(0, str(PROJECT_DIR / "src"))

from matcher.ranking.hybrid_matcher import rank_candidate


def load_jsonl(filename):
    with (DATA_DIR / filename).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


candidates = {
    item["candidate_id"]: item
    for item in load_jsonl("candidates.jsonl")
}
jobs = {
    item["job_id"]: item
    for item in load_jsonl("jobs.jsonl")
}
outcomes = load_jsonl("outcomes.jsonl")


def baseline_score(candidate, job):
    skills = {s.strip().casefold() for s in candidate.get("raw_skills", [])}
    required = {s.strip().casefold() for s in job.get("required_skills", [])}
    preferred = {s.strip().casefold() for s in job.get("preferred_skills", [])}
    all_skills = required | preferred

    return len(skills & all_skills) / len(all_skills) if all_skills else 0.0


def precision_at_5(rows, score_key):
    ranked = sorted(rows, key=lambda r: (-r[score_key], r["candidate_id"]))
    top = ranked[:5]
    return sum(r["relevant"] for r in top) / len(top) if top else 0.0


def ndcg_at_10(rows, score_key):
    ranked = sorted(rows, key=lambda r: (-r[score_key], r["candidate_id"]))[:10]
    ideal = sorted(rows, key=lambda r: -r["relevant"])[:10]

    def dcg(items):
        return sum(
            (2**item["relevant"] - 1) / math.log2(i + 2)
            for i, item in enumerate(items)
        )

    ideal_dcg = dcg(ideal)
    return dcg(ranked) / ideal_dcg if ideal_dcg else 0.0


by_job = {}

for outcome in outcomes:
    candidate = candidates[outcome["candidate_id"]]
    job = jobs[outcome["job_id"]]

    resume_input = {
        "skills": candidate.get("raw_skills", []),
        "text": candidate.get("resume_text", ""),
        "years_experience": candidate.get("years_exp", 0),
    }
    job_input = {
        "mandatory_skills": job.get("required_skills", []),
        "preferred_skills": job.get("preferred_skills", []),
        "description": " ".join([
            job.get("title", ""),
            *job.get("required_skills", []),
            *job.get("preferred_skills", []),
        ]),
        "min_years_experience": 0,
    }

    result = rank_candidate(resume_input, job_input)

    by_job.setdefault(job["job_id"], []).append({
        "candidate_id": candidate["candidate_id"],
        "relevant": int(outcome["shortlisted"]),
        "baseline": baseline_score(candidate, job),
        "hybrid": result["score"],
    })


metrics = {
    "baseline": {"p5": [], "ndcg10": []},
    "hybrid": {"p5": [], "ndcg10": []},
}

for rows in by_job.values():
    for method in ("baseline", "hybrid"):
        metrics[method]["p5"].append(precision_at_5(rows, method))
        metrics[method]["ndcg10"].append(ndcg_at_10(rows, method))

print(f"Jobs evaluated: {len(by_job)}")
print(f"Application pairs evaluated: {len(outcomes)}")
print("\nMetric       Baseline    Hybrid      Change")
for name, key in [("Precision@5", "p5"), ("NDCG@10", "ndcg10")]:
    baseline = sum(metrics["baseline"][key]) / len(metrics["baseline"][key])
    hybrid = sum(metrics["hybrid"][key]) / len(metrics["hybrid"][key])
    print(f"{name:<12} {baseline:.4f}      {hybrid:.4f}      {hybrid - baseline:+.4f}")
