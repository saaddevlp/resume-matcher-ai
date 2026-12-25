
"""Generate reproducible synthetic data for Resume Matcher AI."""

import json
import random
from datetime import date, timedelta
from pathlib import Path


DEFAULT_SEED = 42
REFERENCE_DATE = date(2026, 6, 30)
START_DATE = REFERENCE_DATE - timedelta(days=181)

CITIES = [
    "Islamabad", "Rawalpindi", "Lahore", "Karachi",
    "Peshawar", "Haripur", "Faisalabad",
]

SKILL_VARIANTS = {
    "Python": ["Python", "python ", "PYTHON"],
    "JavaScript": ["JavaScript", "javascript "],
    "Node.js": ["Node.js", "NodeJS", "node.js "],
    "SQL": ["SQL", "sql "],
    "Machine Learning": ["Machine Learning", "machine learning"],
    "FastAPI": ["FastAPI", "fastapi "],
    "Docker": ["Docker", "docker"],
    "React": ["React", "react "],
    "Git": ["Git", "git"],
    "Pandas": ["Pandas", "pandas "],
}

JOB_TEMPLATES = [
    ("Python Developer", ["Python", "Git"], ["Docker", "FastAPI"]),
    ("Backend Developer", ["Python", "SQL"], ["FastAPI", "Docker"]),
    ("Machine Learning Engineer", ["Python", "Machine Learning"], ["Pandas", "SQL"]),
    ("Frontend Developer", ["JavaScript", "React"], ["Git", "Docker"]),
    ("Data Analyst", ["Python", "SQL"], ["Pandas", "Machine Learning"]),
    ("Full Stack Developer", ["JavaScript", "SQL"], ["React", "Docker"]),
    ("API Developer", ["Python", "FastAPI"], ["SQL", "Docker"]),
    ("Junior Software Engineer", ["Python", "Git"], ["SQL", "JavaScript"]),
]


def random_date(rng, start, end):
    """Return a deterministic date between start and end, inclusive."""
    days = (end - start).days
    return start + timedelta(days=rng.randint(0, days))


def generate_data(seed=DEFAULT_SEED):
    """Generate candidates, jobs, and application outcomes."""
    rng = random.Random(seed)

    # Generate 300 synthetic candidates.
    candidates = []

    for i in range(1, 301):
        # Include fresh graduates and candidates with sparse profiles.
        years_exp = rng.choices(
            [0, 1, 2, 3, 4, 5, 6, 8],
            weights=[25, 18, 16, 13, 10, 8, 6, 4],
            k=1,
        )[0]

        skill_count = rng.choices(
            [0, 1, 2, 3, 4, 5],
            weights=[5, 10, 20, 30, 25, 10],
            k=1,
        )[0]

        selected_skills = rng.sample(
            list(SKILL_VARIANTS.keys()), k=skill_count
        )
        raw_skills = [
            rng.choice(SKILL_VARIANTS[skill])
            for skill in selected_skills
        ]

        if not raw_skills:
            resume_text = rng.choice([
                "Recent graduate seeking an entry-level opportunity.",
                "Motivated applicant looking for a first software role.",
                "",
            ])
        else:
            resume_text = (
                f"Software professional with {years_exp} years of experience. "
                f"Skills include {', '.join(raw_skills)}."
            )

        candidates.append({
            "candidate_id": f"C{i:03d}",
            "city": rng.choice(CITIES),
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })

    # Generate 60 synthetic job postings.
    jobs = []

    for i in range(1, 61):
        title, required, preferred = rng.choice(JOB_TEMPLATES)
        created_at = random_date(
            rng, START_DATE, REFERENCE_DATE - timedelta(days=14)
        )

        jobs.append({
            "job_id": f"J{i:03d}",
            "title": title,
            "required_skills": required.copy(),
            "preferred_skills": preferred.copy(),
            "created_at": created_at.isoformat(),
        })

    # Generate 1,200 unique candidate-job application outcomes.
    possible_pairs = [
        (candidate["candidate_id"], job["job_id"])
        for candidate in candidates
        for job in jobs
    ]
    chosen_pairs = rng.sample(possible_pairs, k=1200)

    candidates_by_id = {
        candidate["candidate_id"]: candidate
        for candidate in candidates
    }
    jobs_by_id = {job["job_id"]: job for job in jobs}

    outcomes = []

    for candidate_id, job_id in chosen_pairs:
        job = jobs_by_id[job_id]
        job_date = date.fromisoformat(job["created_at"])

        # An application must happen on or after the job's creation date.
        applied_at = random_date(rng, job_date, REFERENCE_DATE)

        candidate = candidates_by_id[candidate_id]
        candidate_skills = {
            skill.strip().casefold()
            for skill in candidate["raw_skills"]
        }
        required_skills = {
            skill.casefold() for skill in job["required_skills"]
        }

        # Synthetic label: more matching skills slightly increase
        # the probability of being shortlisted.
        overlap = len(candidate_skills & required_skills)
        probability = min(0.2 + 0.3 * overlap, 0.9)
        shortlisted = int(rng.random() < probability)

        outcomes.append({
            "candidate_id": candidate_id,
            "job_id": job_id,
            "applied_at": applied_at.isoformat(),
            "shortlisted": shortlisted,
        })

    return candidates, jobs, outcomes


def write_jsonl(path, records):
    """Write records as deterministic JSON Lines."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            line = json.dumps(
                record,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            file.write(line + "\n")


def main():
    # Project root is the folder containing src/.
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "data" / "synthetic"
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates, jobs, outcomes = generate_data(seed=DEFAULT_SEED)

    write_jsonl(output_dir / "candidates.jsonl", candidates)
    write_jsonl(output_dir / "jobs.jsonl", jobs)
    write_jsonl(output_dir / "outcomes.jsonl", outcomes)

    print(f"Candidates generated: {len(candidates)}")
    print(f"Jobs generated: {len(jobs)}")
    print(f"Application outcomes generated: {len(outcomes)}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
