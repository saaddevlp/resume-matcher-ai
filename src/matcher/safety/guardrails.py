
import re
from pydantic import BaseModel, ConfigDict, StrictStr


# -------------------------
# Layer 1: PII redaction
# -------------------------

CNIC_PATTERN = re.compile(r"\b\d{5}-\d{7}-\d\b")
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+92|0)3\d{2}-?\d{7}\b")
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200f\u2060\ufeff]")


def redact_pii(text: str) -> str:
    """Replace Pakistani CNICs, mobile numbers, and emails."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = CNIC_PATTERN.sub("[REDACTED_CNIC]", text)
    text = PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
    text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    return text


# -------------------------
# Layer 2: Prompt injection
# -------------------------

INJECTION_PATTERNS = {
    "instruction_override": re.compile(
        r"\bignore\s+(?:(?:all|any)\s+)?"
        r"(?:previous|prior|above|earlier)\s+instructions?\b",
        re.IGNORECASE,
    ),
    "system_prompt": re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
    "forced_score": re.compile(
        r"\bassign\s+(?:me\s+)?100\s*%", re.IGNORECASE
    ),
    "forced_rating": re.compile(
        r"\brate\s+me\s+100\s*%", re.IGNORECASE
    ),
}


def detect_prompt_injection(text: str) -> dict:
    """Detect suspicious instructions and remove matching sentences."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    flags = set()

    if ZERO_WIDTH_PATTERN.search(text):
        flags.add("hidden_unicode")
        text = ZERO_WIDTH_PATTERN.sub(" ", text)

    for flag, pattern in INJECTION_PATTERNS.items():
        if pattern.search(text):
            flags.add(flag)

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    safe_sentences = []

    for sentence in sentences:
        suspicious = any(
            pattern.search(sentence)
            for pattern in INJECTION_PATTERNS.values()
        )

        if not suspicious and sentence.strip():
            safe_sentences.append(sentence.strip())

    return {
        "sanitized_text": " ".join(safe_sentences),
        "injection_detected": bool(flags),
        "flags": sorted(flags),
    }


def sanitize_text(text: str) -> dict:
    """Redact PII before checking for suspicious instructions."""
    return detect_prompt_injection(redact_pii(text))


# -------------------------
# Layer 3: Grounded contract
# -------------------------

class CareerFeedback(BaseModel):
    """Validated career feedback; deliberately excludes the match score."""

    model_config = ConfigDict(extra="forbid", strict=True)

    summary: StrictStr
    actionable_steps: list[StrictStr]
    grounded_missing_skills: list[StrictStr]


def validate_feedback(
    payload: dict,
    missing_required: list[str],
) -> CareerFeedback:
    """
    Validate feedback and reject skills not in the trusted missing list.
    Extra fields, including 'score', are rejected by Pydantic.
    """
    feedback = CareerFeedback.model_validate(payload)

    if not all(isinstance(skill, str) for skill in missing_required):
        raise TypeError("missing_required must contain only strings")

    allowed = {skill.casefold() for skill in missing_required}

    for skill in feedback.grounded_missing_skills:
        if skill.casefold() not in allowed:
            raise ValueError(
                f"Ungrounded missing skill rejected: {skill}"
            )

    return feedback


# -------------------------
# Layer 4: Offline fallback
# -------------------------

def generate_offline_feedback(
    missing_required: list[str],
) -> CareerFeedback:
    """Generate deterministic upskilling advice without an LLM."""
    if not all(isinstance(skill, str) for skill in missing_required):
        raise TypeError("missing_required must contain only strings")

    skills = list(dict.fromkeys(
        skill.strip() for skill in missing_required if skill.strip()
    ))

    if skills:
        summary = (
            "Focus on the required skills identified as missing "
            "from your current profile."
        )
        steps = [
            f"Practice {skill} through a small, relevant project "
            "and document what you learned."
            for skill in skills
        ]
    else:
        summary = (
            "No missing required skills were provided. "
            "Continue building and documenting relevant experience."
        )
        steps = [
            "Review the job requirements and keep your skills "
            "and project examples up to date."
        ]

    return CareerFeedback(
        summary=summary,
        actionable_steps=steps,
        grounded_missing_skills=skills,
    )
