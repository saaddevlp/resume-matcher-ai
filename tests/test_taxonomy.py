
import pytest

from matcher.taxonomy.normalizer import extract_skills


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I use Python", ["python"]),
        ("Python3 and py", ["python"]),
        ("NodeJS developer", ["nodejs"]),
        ("I use Node.js", ["nodejs"]),
        ("sklearn and scikit-learn", ["scikit-learn"]),
        ("C++ developer", ["cpp"]),
        ("I build in C#", ["csharp"]),
        ("ASP.NET developer", ["dotnet"]),
        ("I use Go and Golang", ["go"]),
        ("React and R language", ["r", "react"]),
        ("PyTorch with TensorFlow", ["pytorch", "tensorflow"]),
        ("Docker and Kubernetes", ["docker", "kubernetes"]),
        ("Postgres and MongoDB", ["mongodb", "postgresql"]),
        ("FastAPI with Pydantic", ["fastapi", "pydantic"]),
        ("Python, Python, PYTHON", ["python"]),
    ],
)
def test_skill_extraction(text, expected):
    assert extract_skills(text)["canonical_skills"] == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I enjoy Google Sheets and good leadership",
        "I built a React application",
        "I am a great team player",
        "Nothing technical is mentioned here",
    ],
)
def test_empty_or_false_positive_text(text):
    result = extract_skills(text)

    if not text.strip() or text == "Nothing technical is mentioned here":
        assert result["canonical_skills"] == []

    assert "go" not in result["canonical_skills"] if "Google" in text else True
    assert "r" not in result["canonical_skills"] if "React" in text else True


def test_output_has_expected_keys():
    result = extract_skills("Python and Docker")

    assert set(result.keys()) == {
        "canonical_skills",
        "matched_aliases",
    }


def test_canonical_skills_are_unique_and_sorted():
    result = extract_skills("Python, python3, PY")

    assert result["canonical_skills"] == ["python"]


def test_raw_matched_aliases_preserve_spelling():
    result = extract_skills("I use NodeJS and sklearn")

    assert "NodeJS" in result["matched_aliases"]
    assert "sklearn" in result["matched_aliases"]


def test_punctuation_skills():
    result = extract_skills("C++ C# .NET Node.js")

    assert result["canonical_skills"] == [
        "cpp",
        "csharp",
        "dotnet",
        "nodejs",
    ]


def test_go_does_not_match_google():
    result = extract_skills("Google Sheets is useful")

    assert "go" not in result["canonical_skills"]
    assert "google" not in result["matched_aliases"]


def test_r_does_not_match_react():
    result = extract_skills("React developer")

    assert "r" not in result["canonical_skills"]

def test_go_requires_programming_context():
    assert "go" not in extract_skills(
        "Go is a great way to stay active"
    )["canonical_skills"]

    assert "go" in extract_skills(
        "Go programming and Golang development"
    )["canonical_skills"]


def test_r_requires_programming_context():
    assert "r" not in extract_skills(
        "I am running a project"
    )["canonical_skills"]

    assert "r" in extract_skills(
        "R programming and statistical analysis"
    )["canonical_skills"]


def test_ai_requires_clear_context():
    assert "artificial-intelligence" not in extract_skills(
        "I am a team player"
    )["canonical_skills"]


def test_google_sheets_never_matches_go():
    result = extract_skills(
        "Google Sheets and good leadership"
    )

    assert "go" not in result["canonical_skills"]


def test_react_never_matches_r():
    result = extract_skills("React development")

    assert "r" not in result["canonical_skills"]
