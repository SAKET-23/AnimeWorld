import re
from pathlib import Path

DIMS = [
    "Pose and anatomy",
    "Expressiveness",
    "Character consistency",
    "Composition and camera",
    "Line quality",
    "Colour / tone",
    "Production usability",
]
RUBRIC = Path(__file__).parents[3] / "reports/spikes/0.1-rubric.md"


def section(text: str, d: str) -> re.Match[str] | None:
    return re.search(rf"^## {re.escape(d)}\n(.*?)(?=^## |\Z)", text, re.DOTALL | re.MULTILINE)


def test_rubric_shape() -> None:
    text = RUBRIC.read_text()
    for d in DIMS:
        sec = section(text, d)
        assert sec, d
        anchors = [
            m.group(1) for m in re.finditer(r"^- \*\*([1-5])\*\*", sec.group(1), re.MULTILINE)
        ]
        assert anchors == list("12345"), d
    usability = section(text, "Production usability")
    assert usability is not None
    assert "unblinded" in usability.group(1).lower()
    assert "Anchors may be edited only before the first render" in text
