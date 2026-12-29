
import json
import re
from pathlib import Path
from typing import TypedDict


class SkillExtraction(TypedDict):
    canonical_skills: list[str]
    matched_aliases: list[str]


TAXONOMY_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"
)

# Require context for short, ambiguous programming-language names.
CONTEXT_RULES = {
    "go": re.compile(
        r"\b(programming|golang|developer|development|language|"
        r"backend|compiler)\b",
        re.IGNORECASE,
    ),
    "r": re.compile(
        r"\b(programming|language|statistics|statistical|"
        r"ggplot2|tidyverse|rstudio)\b",
        re.IGNORECASE,
    ),
}


def load_taxonomy() -> dict[str, list[str]]:
    """Load the skill taxonomy from JSON."""
    with TAXONOMY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    """Compile a case-insensitive pattern with safe token boundaries."""
    escaped = re.escape(alias.strip()).replace(r"\ ", r"\s+")

    return re.compile(
        rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#.])",
        re.IGNORECASE,
    )


def _has_required_context(
    text: str,
    canonical: str,
    start: int,
    end: int,
) -> bool:
    """Avoid interpreting ambiguous short aliases as skills without context."""
    rule = CONTEXT_RULES.get(canonical)

    if rule is None:
        return True

    context = text[max(0, start - 40):min(len(text), end + 40)]
    return bool(rule.search(context))


def extract_skills(text: str) -> SkillExtraction:
    """Return unique sorted canonical skills and matched text aliases."""
    if not text or not text.strip():
        return {"canonical_skills": [], "matched_aliases": []}

    taxonomy = load_taxonomy()
    found_skills: set[str] = set()
    found_aliases: set[str] = set()

    for canonical, aliases in taxonomy.items():
        candidates = sorted(
            set([canonical, *aliases]),
            key=len,
            reverse=True,
        )

        for alias in candidates:
            pattern = _compile_alias_pattern(alias)

            for match in pattern.finditer(text):
                if not _has_required_context(
                    text,
                    canonical,
                    match.start(),
                    match.end(),
                ):
                    continue

                found_skills.add(canonical)
                found_aliases.add(match.group(0))

    return {
        "canonical_skills": sorted(found_skills),
        "matched_aliases": sorted(found_aliases, key=str.casefold),
    }
