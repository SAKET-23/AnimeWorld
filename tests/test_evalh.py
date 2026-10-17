import json
from pathlib import Path

import pytest

from studio.evalh import (
    DummyChecker,
    EvalReport,
    load_manifest,
    run_eval,
    wilson_lower,
    write_report,
)

D = Path(__file__).parent / "fixtures" / "eval"
MANIFEST, EXPECTED = D / "manifest.jsonl", D / "expected.json"
MP = "ERR_STATE_MISSING_PROP"
# h1,h2 hit; h3 missed; h4 (truly MIRRORED_MARK) mislabelled MP; u1 is unconfirmed so ignored.
PRED = {"h1": {MP}, "h2": {MP}, "h4": {MP}, "u1": {MP}}


def test_fixture_matches_hand_values():
    rep = run_eval(MANIFEST, DummyChecker(PRED), split="heldout")
    exp = json.loads(EXPECTED.read_text())["heldout"]
    assert {s.code for s in rep.per_code} == set(exp)
    for s in rep.per_code:
        assert {"tp": s.tp, "fp": s.fp, "fn": s.fn, "tn": s.tn} == exp[s.code]
    mp = next(s for s in rep.per_code if s.code == MP)
    assert mp.precision == pytest.approx(2 / 3) and mp.recall == pytest.approx(2 / 3)


def test_wilson_lower_known():
    assert wilson_lower(51, 60) == pytest.approx(0.7388, abs=1e-3)
    assert wilson_lower(54, 60) == pytest.approx(0.7985, abs=1e-3)
    assert wilson_lower(0, 0) is None


def test_zero_denominator_none():
    rep = run_eval(MANIFEST, DummyChecker({}), split="heldout")
    s = next(c for c in rep.per_code if c.code == MP)
    assert s.precision is None and s.precision_wilson_low is None


def test_unconfirmed_dropped():
    assert run_eval(MANIFEST, DummyChecker(PRED)).n_dropped_unconfirmed == 1


def test_by_tag():
    assert "stylised" in run_eval(MANIFEST, DummyChecker(PRED)).by_tag


def test_write_report(tmp_path: Path):
    rep = run_eval(MANIFEST, DummyChecker(PRED))
    write_report(rep, tmp_path)
    assert EvalReport.model_validate_json((tmp_path / "report.json").read_text()) == rep
    lines = (tmp_path / "report.md").read_text().splitlines()
    assert len([ln for ln in lines if ln.startswith("| ERR_")]) == len(rep.per_code)


def test_duplicate_shot_id_rejected(tmp_path: Path):
    row = '{"shot_id": "h1", "image_path": "h1.png", "defect_codes": [], "split": "heldout"}'
    p = tmp_path / "m.jsonl"
    p.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="h1"):
        load_manifest(p)
