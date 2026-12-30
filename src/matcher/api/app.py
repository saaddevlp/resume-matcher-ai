
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

from matcher.ranking.hybrid_matcher import load_config, rank_candidate
from matcher.safety.guardrails import (
    CareerFeedback,
    generate_offline_feedback,
    sanitize_text,
)
from matcher.taxonomy.normalizer import extract_skills, load_taxonomy


MODEL_VERSION = "hybrid-v1.0"
MAX_TEXT_BYTES = 50 * 1024
MAX_SKILLS = 100


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    candidate_resume: StrictStr
    candidate_years_exp: int | float = Field(ge=0, le=80)
    job_title: StrictStr = Field(min_length=1, max_length=200)
    required_skills: list[StrictStr]
    preferred_skills: list[StrictStr]

    @field_validator("candidate_resume")
    @classmethod
    def validate_resume_size(cls, value: str) -> str:
        if len(value.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ValueError("Resume text must not exceed 50 KiB.")
        return value

    @model_validator(mode="after")
    def validate_skill_count(self):
        total = len(self.required_skills) + len(self.preferred_skills)
        if total > MAX_SKILLS:
            raise ValueError(
                "Required and preferred skills combined must not exceed 100."
            )
        return self


class MatchResponse(BaseModel):
    score: float
    matched_required: list[str]
    missing_required: list[str]
    feedback: CareerFeedback
    injection_detected: bool
    safety_flags: list[str]
    model_version: str
    latency_ms: float
    request_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ranking_config = load_config()
    app.state.taxonomy_data = load_taxonomy()
    app.state.taxonomy = extract_skills
    yield


app = FastAPI(
    title="Resume Matcher API",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.get("/healthz")
def health_check():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/api/v1/match", response_model=MatchResponse)
def match_candidate(payload: MatchRequest, request: Request):
    started = time.perf_counter()
    request_id = f"req_{uuid4().hex[:12]}"

    # Sanitize the resume before skill extraction or ranking.
    safety_result = sanitize_text(payload.candidate_resume)
    safe_resume = safety_result["sanitized_text"]

    extracted = request.app.state.taxonomy(safe_resume)
    candidate_skills = set(extracted["canonical_skills"])

    def normalize_list(skills):
        normalized = set()

        for skill in skills:
            result = request.app.state.taxonomy(skill)

            if result["canonical_skills"]:
                normalized.update(result["canonical_skills"])
            elif skill.strip():
                normalized.add(skill.strip().casefold())

        return sorted(normalized)

    required = normalize_list(payload.required_skills)
    preferred = normalize_list(payload.preferred_skills)

    # The deterministic ranking engine remains the source of the score.
    result = rank_candidate(
        resume={
            "skills": sorted(candidate_skills),
            "text": safe_resume,
            "years_experience": float(payload.candidate_years_exp),
        },
        job={
            "mandatory_skills": required,
            "preferred_skills": preferred,
            "description": (
                payload.job_title + " " + " ".join(required + preferred)
            ),
            "min_years_experience": 0,
        },
        config=request.app.state.ranking_config,
    )

    missing_required = result["missing_required_skills"]

    # Offline feedback uses only the trusted ranking result.
    feedback = generate_offline_feedback(missing_required)

    return MatchResponse(
        score=result["score"],
        matched_required=result["matched_required_skills"],
        missing_required=missing_required,
        feedback=feedback,
        injection_detected=safety_result["injection_detected"],
        safety_flags=safety_result["flags"],
        model_version=MODEL_VERSION,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        request_id=request_id,
    )
