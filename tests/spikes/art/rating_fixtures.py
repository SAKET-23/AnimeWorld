"""Synthetic run folder, git repos and rating sheets for test_rating (no pipeline needed)."""

import csv
import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from PIL import Image

from studio.runrec import CostBreakdown, RunRecord

SCENES = {"ch01_p01_s01": "fight", "ch01_p01_s02": "dialogue", "ch01_p02_s01": "technique"}
SHOT_IDS = list(SCENES)
SHOT_ID = SHOT_IDS[0]
N_SHOTS = len(SHOT_IDS)
GEN = {SHOT_IDS[0]: (64, 48), SHOT_IDS[1]: (48, 64), SHOT_IDS[2]: (60, 60)}
PRD_SHOTSPEC = Path(__file__).parents[2] / "fixtures" / "contracts" / "shotspec_prd_trimmed.json"
T0 = datetime(2026, 11, 1, tzinfo=UTC)
RUBRIC = "reports/spikes/0.1-rubric.md"
DIMS = (
    "pose_anatomy",
    "expressiveness",
    "consistency",
    "composition",
    "line_quality",
    "colour_tone",
)


def gen_size(shot_id: str) -> tuple[int, int]:
    return GEN[shot_id]


def _rec(shot_id: str | None, stage: str, gpu: float = 0.0, **metrics: object) -> RunRecord:
    cost = CostBreakdown(llm_usd=0, gpu_usd=0, total_usd=0, price_table_id="t")
    return RunRecord(
        run_id="r", shot_id=shot_id, stage=stage, started_at=T0, status="ok", gpu_sec=gpu,
        cost_usd=0, cost=cost, metrics=metrics,  # type: ignore[arg-type]
    )  # fmt: skip


def make_run(tmp_path: Path, variants: bool = False) -> Path:
    """var/runs/r with 3 shots; picked lines variant is 3 (iou 0.9) when `variants`."""
    var = tmp_path / "var"
    run = var / "runs" / "r"
    recs: list[RunRecord] = []
    (var / "characters" / "char_a").mkdir(parents=True)
    Image.new("RGB", (16, 16), (10, 200, 10)).save(
        var / "characters" / "char_a" / "front_outfitA.png"
    )
    for i, (sid, scene) in enumerate(SCENES.items()):
        sd = run / "shots" / sid
        (sd / "passes").mkdir(parents=True)
        w, h = GEN[sid]
        spec = json.loads((PRD_SHOTSPEC).read_text())
        spec.update(shot_id=sid, scene_id=scene)
        spec["characters_in_shot"][0]["character_id"] = "char_a"
        (sd / "shotspec.json").write_text(json.dumps(spec))
        Image.new("RGB", (w * 2, h * 2), (200, 30, 30)).save(
            sd / "passes" / "flatten_notext@out_manga.png"
        )
        Image.new("RGB", (w, h), (200, 30, 30)).save(
            sd / "passes" / "flatten_notext@out_webtoon.png"
        )
        Image.new("RGB", (w, h), (0, 0, 0)).save(sd / "passes" / "with_text@out_manga.png")  # decoy
        (run / "baseline").mkdir(exist_ok=True)
        for t in ("manga", "webtoon"):
            Image.frombytes("RGB", (w, h), bytes(64 + b % 128 for b in os.urandom(w * h * 3))).save(
                run / "baseline" / f"{sid}_{t}.png"
            )  # noisy like SDXL
        (sd / "pick.json").write_text(json.dumps({"lines": 3 if variants else 1}))
        n = 4 if variants else 1
        for k in range(1, n + 1):
            recs.append(
                _rec(sid, "lines", gpu=float(k), variant=k, silhouette_iou=0.9 if k == 3 else 0.1)
            )
        recs.append(
            _rec(
                sid,
                "flats",
                flats_disagree_pct=2.0 + i,
                flats_ambiguous=i,
                flats_split=1,
                flats_mode="bounded",
            )
        )
        recs.append(_rec(sid, "text", text_overflow_en=False, text_overflow_ja=i == 2))
        recs.append(_rec(sid, "baseline", gpu=50.0, variant=1))
    run.mkdir(exist_ok=True)
    (run / "records.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    return run


def _git(repo: Path, *args: str, date: datetime | None = None) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
    if date:
        env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = date.isoformat()
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def empty_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo_empty"
    repo.mkdir()
    _git(repo, "init", "-q")
    return repo


def _repo_with_rubric(tmp_path: Path, name: str, when: datetime) -> Path:
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / RUBRIC).parent.mkdir(parents=True)
    (repo / RUBRIC).write_text("rubric\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "rubric", date=when)
    return repo


def good_repo(tmp_path: Path) -> Path:
    return _repo_with_rubric(tmp_path, "repo_good", T0 - timedelta(days=1))


def repo_with_late_rubric(tmp_path: Path) -> Path:
    repo = _repo_with_rubric(tmp_path, "repo_late", T0 - timedelta(days=1))
    (repo / RUBRIC).write_text("edited later\n")
    _git(repo, "commit", "-q", "-am", "late edit", date=T0 + timedelta(days=1))
    return repo


def repo_with_dirty_rubric(tmp_path: Path) -> Path:
    repo = _repo_with_rubric(tmp_path, "repo_dirty", T0 - timedelta(days=1))
    (repo / RUBRIC).write_text("uncommitted\n")
    return repo


def groups_by_shot_target(session: Path) -> dict[tuple[str, str], list[str]]:
    out: dict[tuple[str, str], list[str]] = {}
    for name, k in json.loads((session / "key.json").read_text()).items():
        out.setdefault((k["shot_id"], k["target"]), []).append(name)
    return out


def no_text_pixels(images: Path) -> bool:
    """The decoy 'with_text' art is pure black; no built image may contain a black pixel."""
    return all(min(Image.open(p).convert("L").tobytes()) > 0 for p in images.glob("*.png"))


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fill_sheet(path: Path, score: dict[str, dict[str, float]]) -> None:
    """Rewrite sheet.csv with scores; `score` maps image name -> dim -> value (all dims)."""
    rows = csv_rows(path)
    for r in rows:
        r.update({d: str(v) for d, v in score.get(r["image"], {}).items()})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["image", *DIMS, "notes"])
        w.writeheader()
        w.writerows(rows)


def panel_row(md: str, shot_id: str) -> dict[str, float]:
    """Parse the 'Per panel' table row of `shot_id` into {column: float}."""
    table = md.split("## Per panel", 1)[1]
    lines = [ln for ln in table.splitlines() if ln.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if cells[0] == shot_id:
            return {
                h: float(c)
                for h, c in zip(head, cells, strict=True)
                if re.fullmatch(r"-?[\d.]+", c)
            }
    raise KeyError(shot_id)
