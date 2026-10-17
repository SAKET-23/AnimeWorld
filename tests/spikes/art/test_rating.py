import csv
import json
import re
from pathlib import Path
from statistics import mean

import pytest
from PIL import Image

from studio.spikes.art.rating import (
    BLIND_DIMS,
    RubricOrderError,
    build_session,
    render_results,
    rerate_session,
    score_session,
    write_results,
)

from .rating_fixtures import (
    DIMS,
    N_SHOTS,
    SHOT_ID,
    SHOT_IDS,
    csv_rows,
    empty_repo,
    fill_sheet,
    gen_size,
    good_repo,
    groups_by_shot_target,
    make_run,
    no_text_pixels,
    panel_row,
    repo_with_dirty_rubric,
    repo_with_late_rubric,
)


def _build(tmp_path: Path, name: str = "fx", variants: bool = False) -> tuple[Path, Path, Path]:
    run = make_run(tmp_path / name, variants)
    root = tmp_path / "rating"
    return run, root, build_session(run, name, seed=1, repo=good_repo(tmp_path / name), root=root)


def _scored(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Session where pipeline/manga images score 3 and 4 on pose_anatomy (mean 3.5)."""
    run, root, s = _build(tmp_path)
    scores: dict[str, dict[str, float]] = {}
    pose = iter([3.0, 4.0, 3.5])
    for name, k in json.loads((s / "key.json").read_text()).items():
        scores[name] = {d: 2.0 for d in DIMS}
        if (k["method"], k["target"]) == ("pipeline", "manga"):
            scores[name]["pose_anatomy"] = next(pose)
    fill_sheet(s / "sheet.csv", scores)
    return run, root, s


def test_build_blind(tmp_path):
    _, _, s = _build(tmp_path)
    names = [p.name for p in (s / "images").iterdir()]
    assert all(re.fullmatch(r"[0-9a-f]{12}\.png", n) for n in names)
    assert not any(
        sid in n or m in n for n in names for sid in SHOT_IDS for m in ("pipeline", "baseline")
    )
    assert (s / "key.json").exists() and not (s / "images" / "key.json").exists()
    assert len(names) == 2 * 2 * N_SHOTS
    for (shot_id, _target), group in groups_by_shot_target(s).items():
        sizes = {Image.open(s / "images" / n).size for n in group}
        assert len(sizes) == 1 and max(sizes.pop()) == 1600
        w, h = Image.open(s / "images" / group[0]).size
        g = gen_size(shot_id)
        assert abs(w / h - g[0] / g[1]) < 0.005
    assert all(not Image.open(s / "images" / n).info for n in names)
    assert no_text_pixels(s / "images") and any((s / "refs").iterdir())
    assert {r["image"] for r in csv_rows(s / "sheet.csv")} == set(names)


def test_sheet_order_is_salted_name_order_not_seed(tmp_path):
    run = make_run(tmp_path / "fx")
    repo, root = good_repo(tmp_path / "fx"), tmp_path / "rating"
    for seed in (1, 7):
        s = build_session(run, f"s{seed}", seed=seed, repo=repo, root=root)
        names = [r["image"] for r in csv_rows(s / "sheet.csv")]
        assert names == sorted(names)


def test_no_size_or_time_leak(tmp_path):
    _, _, s = _build(tmp_path)
    for group in groups_by_shot_target(s).values():
        assert len({(s / "images" / n).stat().st_size for n in group}) == 1
    assert len({p.stat().st_mtime for p in (s / "images").iterdir()}) == 1


def test_build_refuses_without_rubric(tmp_path):
    run = make_run(tmp_path)
    for repo in (
        empty_repo(tmp_path),
        repo_with_late_rubric(tmp_path),
        repo_with_dirty_rubric(tmp_path),
    ):
        with pytest.raises(RubricOrderError):
            build_session(run, "t", seed=1, repo=repo, root=tmp_path / "rating")


def test_rerate_10(tmp_path):
    _, root, s = _build(tmp_path)
    r = rerate_session("fx", "re", 10, seed=2, root=root)
    assert len(csv_rows(r / "sheet.csv")) == 10 and len(list((r / "images").iterdir())) == 10
    assert not {p.name for p in r.glob("images/*")} & {p.name for p in s.glob("images/*")}


def test_score_math(tmp_path):
    _, root, _ = _scored(tmp_path)
    r = score_session("fx", target=None, root=root)
    assert r.per_cell["pipeline/manga"]["pose_anatomy"] == pytest.approx(3.5)
    cell = r.per_cell["pipeline/manga"]
    assert cell["overall"] == pytest.approx(mean(cell[d] for d in BLIND_DIMS))
    assert r.per_cell["baseline/webtoon"]["overall"] == pytest.approx(2.0)
    assert set(r.per_cell) == {
        "pipeline/manga",
        "pipeline/webtoon",
        "baseline/manga",
        "baseline/webtoon",
    }
    assert set(score_session("fx", "manga", root=root).per_cell) == {
        "pipeline/manga",
        "baseline/manga",
    }


def test_mad_low_confidence(tmp_path):
    _, root, s = _scored(tmp_path)
    assert score_session("fx", None, root=root).low_confidence is False  # no re-rate yet
    r = rerate_session("fx", "re", 10, seed=2, root=root)
    first = {row["image"]: row for row in csv_rows(s / "sheet.csv")}
    # shift one dimension by 1.2 on every shared image: that MAD alone exceeds 1.0
    remap = json.loads((r / "key.json").read_text())  # new name -> original name
    fill_sheet(
        r / "sheet.csv",
        {
            n: {d: float(first[o][d]) + (1.2 if d == "colour_tone" else 0.0) for d in DIMS}
            for n, o in remap.items()
        },
    )
    out = score_session("fx", None, root=root)
    assert out.mad["colour_tone"] == pytest.approx(1.2) and out.mad[
        "pose_anatomy"
    ] == pytest.approx(0.0)
    assert out.low_confidence is True


def test_results_per_scene_and_panel_tables(tmp_path):
    run, root, _ = _scored(tmp_path)
    md = render_results(run, "fx", root=root)
    for scene in ("fight", "dialogue", "technique"):
        assert re.search(rf"^\| {scene} \|", md, re.MULTILINE)
    assert "## Per panel" in md
    for k in (
        "silhouette_iou",
        "flats_disagree_pct",
        "flats_ambiguous",
        "gpu_sec",
        "flats_leaks_founder",
        "lines_hold_up",
        "text_overflow_en",
        "text_overflow_ja",
    ):
        assert k in md
    assert "pipeline/manga" in md


def test_usability_counts(tmp_path):
    run, root, s = _build(tmp_path)
    rows = csv_rows(s / "usability.csv")
    for r in rows:
        r["lines_hold_up"] = "y" if r["psd"].startswith(SHOT_ID) else "n"
    with (s / "usability.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert panel_row(render_results(run, "fx", root=root), SHOT_ID)["lines_hold_up"] == 2


def test_variants_aggregation(tmp_path):
    run, root, _ = _build(tmp_path, variants=True)
    row = panel_row(render_results(run, "fx", root=root), SHOT_ID)
    assert row["silhouette_iou"] == pytest.approx(0.9) and row["gpu_sec"] == pytest.approx(10.0)


def test_score_preserves_founder_text(tmp_path):
    run, root, _ = _scored(tmp_path)
    results = tmp_path / "r" / "res.md"
    results.parent.mkdir()
    results.write_text(
        "G0.1: PASS (2026-11-01)\n<!-- BEGIN GENERATED -->\nSTALE\n<!-- END GENERATED -->\nKrita open check: ok\n"
    )
    write_results(results, run, "fx", root=root)
    write_results(results, run, "fx", root=root)  # idempotent
    t = results.read_text()
    assert "G0.1: PASS" in t and "Krita open check: ok" in t and "STALE" not in t
    assert t.count("<!-- BEGIN GENERATED -->") == 1 and "## Per panel" in t
    assert (results.parent / "key.json").exists()


@pytest.mark.parametrize("bad", ["../x", "/abs/x", "a/b", ".x"])
def test_session_names_allowlisted(tmp_path, bad):
    run = make_run(tmp_path / "fx")
    root = tmp_path / "rating"
    with pytest.raises(ValueError):
        build_session(run, bad, seed=1, repo=good_repo(tmp_path / "fx"), root=root)
    with pytest.raises(ValueError):
        rerate_session("fx", bad, 1, seed=2, root=root)
    with pytest.raises(ValueError):
        score_session(bad, None, root=root)
    assert not (tmp_path / "x").exists() and not (tmp_path / ".x.tmp").exists()
