"""Blind rating kit and results report (SD-01-10): build, rerate, score."""

import argparse
import csv
import hashlib
import json
import os
import random
import secrets
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image

from studio.config import load_config
from studio.contracts.v0 import ShotSpec
from studio.runrec import RunRecord
from studio.spikes.art.data import check_name

BLIND_DIMS = (
    "pose_anatomy",
    "expressiveness",
    "consistency",
    "composition",
    "line_quality",
    "colour_tone",
)
METHODS = ("pipeline", "baseline")
TARGETS = ("manga", "webtoon")
RUBRIC = Path("reports/spikes/0.1-rubric.md")
RESULTS = Path("reports/spikes/0.1-results.md")
BEGIN, END = "<!-- BEGIN GENERATED -->", "<!-- END GENERATED -->"
LONG_EDGE = 1600
# Run-folder inputs this kit reads: shots/<id>/shotspec.json (scene = scene_id) and this text-free
# flatten, which the pipeline (Task 16) must write.
FLATTEN = "passes/flatten_notext@out_{target}.png"
REF_SHEET = "front_outfitA.png"
COLS = [
    "silhouette_iou",
    "gpu_sec",
    "flats_disagree_pct",
    "flats_ambiguous",
    "flats_split",
    "flats_mode",
    "text_overflow_en",
    "text_overflow_ja",
    "flats_leaks_founder",
    "lines_hold_up",
]


class RubricOrderError(RuntimeError):
    pass


def _default_root() -> Path:
    return load_config().paths.var_dir / "rating"


def _records(run_dir: Path) -> list[RunRecord]:
    text = (run_dir / "records.jsonl").read_text(encoding="utf-8")
    return [RunRecord.model_validate_json(x) for x in text.splitlines() if x.strip()]


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return r.stdout.strip()


def _check_rubric(repo: Path, recs: list[RunRecord]) -> None:
    rel = str(RUBRIC)
    newest = _git(repo, "log", "-1", "--format=%cI", "--", rel)
    if not newest:
        raise RubricOrderError(f"{rel} is not tracked in git")
    if _git(repo, "status", "--porcelain", "--", rel):
        raise RubricOrderError(f"{rel} has uncommitted changes")
    first = min((r.started_at for r in recs if r.stage == "lines"), default=None)
    if first is None:
        raise RubricOrderError("run has no lines record")
    if datetime.fromisoformat(newest) >= first:
        raise RubricOrderError(f"{rel} committed at {newest}, not before the first lines record")


def _shots(run_dir: Path) -> dict[str, tuple[str, list[str]]]:
    """shot_id -> (scene_id, character ids) from shots/<id>/shotspec.json."""
    out: dict[str, tuple[str, list[str]]] = {}
    for p in sorted((run_dir / "shots").glob("*/shotspec.json")):
        s = ShotSpec.model_validate_json(p.read_text(encoding="utf-8"))
        out[s.shot_id] = (s.scene_id, [c.character_id for c in s.characters_in_shot])
    if not out:
        raise ValueError(f"no shots/<id>/shotspec.json under {run_dir}")
    return out


def _clean(src: Path, gen: tuple[int, int] | None) -> Image.Image:
    """Resample to the long-edge size at gen aspect and rebuild from pixels: no metadata survives."""
    with Image.open(src) as im:
        rgb = im.convert("RGB")
    if gen is None:
        return Image.frombytes("RGB", rgb.size, rgb.tobytes())
    w, h = gen
    if abs(rgb.width / rgb.height - w / h) > 0.01:
        raise ValueError(f"{src} aspect differs from gen {gen}; refusing to crop or stretch")
    size = (
        (LONG_EDGE, round(LONG_EDGE * h / w)) if w >= h else (round(LONG_EDGE * w / h), LONG_EDGE)
    )
    out = rgb.resize(size, Image.Resampling.LANCZOS)
    return Image.frombytes("RGB", out.size, out.tobytes())


def _write_sheet(path: Path, names: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image", *BLIND_DIMS, "notes"])
        w.writeheader()
        w.writerows({"image": n} for n in names)


STAMP = 1_700_000_000  # one fixed mtime for every image, so file times reveal nothing


def _save(im: Image.Image, path: Path) -> None:
    im.save(path, compress_level=0)  # uncompressed: byte size depends on dimensions only
    os.utime(path, (STAMP, STAMP))


def build_session(
    run_dir: Path, session: str, seed: int, *, repo: Path | None = None, root: Path | None = None
) -> Path:
    check_name(session, "session")
    _check_rubric(repo or load_config().root, _records(run_dir))
    root = root or _default_root()
    final = root / session
    if final.exists():
        raise FileExistsError(final)
    root.mkdir(parents=True, exist_ok=True)
    out = root / f".{session}.tmp"
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "refs").mkdir()
    salt = secrets.token_hex(16)
    (out / "salt.txt").write_text(salt, encoding="utf-8")
    shots = _shots(run_dir)
    work: list[tuple[str, Path, tuple[int, int], dict[str, str]]] = []
    for shot_id in shots:
        for target in TARGETS:
            pipe = run_dir / "shots" / shot_id / FLATTEN.format(target=target)
            with Image.open(pipe) as im:
                gen = im.size  # only the aspect is used
            srcs = {"pipeline": pipe, "baseline": run_dir / "baseline" / f"{shot_id}_{target}.png"}
            for method in METHODS:
                name = hashlib.sha256((salt + shot_id + method + target).encode()).hexdigest()[:12]
                info = {"shot_id": shot_id, "method": method, "target": target}
                work.append((f"{name}.png", srcs[method], gen, info))
    # Salted-name order: unpredictable without salt.txt, unlike a seeded shuffle; seed is unused.
    work.sort(key=lambda w: w[0])
    key: dict[str, dict[str, str]] = {}
    for name, src, gen, info in work:
        _save(_clean(src, gen), out / "images" / name)
        key[name] = info
    for cid in sorted({c for _, cs in shots.values() for c in cs}):
        ref = run_dir.parent.parent / "characters" / cid / REF_SHEET
        name = hashlib.sha256((salt + cid).encode()).hexdigest()[:12]
        _save(_clean(ref, None), out / "refs" / f"{name}.png")
    (out / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    _write_sheet(out / "sheet.csv", [w[0] for w in work])
    cols = ["psd", "usable_1_5", "lines_hold_up", "flats_leaks_founder", "notes"]
    with (out / "usability.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(
            {"psd": f"{s}/{t}"} for s in shots for t in TARGETS
        )  # psd = "<shot_id>/<target>"
    out.rename(final)
    return final


def rerate_session(session: str, new: str, n: int, *, seed: int, root: Path | None = None) -> Path:
    """Blind re-rate: fresh salt, new image names; key.json maps new name -> original name."""
    root = root or _default_root()
    src, dst = root / check_name(session, "session"), root / check_name(new, "session")
    key = json.loads((src / "key.json").read_text(encoding="utf-8"))
    picked = random.Random(seed).sample(sorted(key), n)  # nosec B311  # non-secret subset choice
    salt = secrets.token_hex(16)
    (dst / "images").mkdir(parents=True)
    newkey: dict[str, str] = {}
    for orig in picked:
        name = hashlib.sha256((salt + orig).encode()).hexdigest()[:12] + ".png"
        shutil.copy(src / "images" / orig, dst / "images" / name)
        os.utime(dst / "images" / name, (STAMP, STAMP))
        newkey[name] = orig
    shutil.copytree(src / "refs", dst / "refs")
    (dst / "salt.txt").write_text(salt, encoding="utf-8")
    (dst / "key.json").write_text(json.dumps(newkey, indent=2), encoding="utf-8")
    (dst / "rerate_of.txt").write_text(session, encoding="utf-8")
    _write_sheet(dst / "sheet.csv", list(newkey))
    return dst


def _read_sheet(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if all((row.get(d) or "").strip() for d in BLIND_DIMS):
                out[row["image"]] = {d: float(row[d]) for d in BLIND_DIMS}
    return out


@dataclass(frozen=True)
class RatingSummary:
    per_cell: dict[str, dict[str, float]]  # "<method>/<target>" -> 6 dims + overall
    mad: dict[str, float]  # per dimension, first vs re-rate on shared images
    low_confidence: bool  # any(MAD_dim > 1.0)


def score_session(session: str, target: str | None, *, root: Path | None = None) -> RatingSummary:
    root = root or _default_root()
    key = json.loads(
        (root / check_name(session, "session") / "key.json").read_text(encoding="utf-8")
    )
    first = _read_sheet(root / session / "sheet.csv")
    cells: dict[str, list[dict[str, float]]] = {}
    for name, scores in first.items():
        k = key[name]
        if target is None or k["target"] == target:
            cells.setdefault(f"{k['method']}/{k['target']}", []).append(scores)
    per_cell: dict[str, dict[str, float]] = {}
    for cell, rows in sorted(cells.items()):
        avg = {d: mean(r[d] for r in rows) for d in BLIND_DIMS}
        per_cell[cell] = {**avg, "overall": mean(avg.values())}
    diffs: dict[str, list[float]] = {d: [] for d in BLIND_DIMS}
    for p in sorted(root.glob("*/rerate_of.txt")):
        if p.read_text(encoding="utf-8") != session:
            continue
        remap = json.loads((p.parent / "key.json").read_text(encoding="utf-8"))
        for name, scores in _read_sheet(p.parent / "sheet.csv").items():
            if remap[name] in first:
                for d in BLIND_DIMS:
                    diffs[d].append(abs(scores[d] - first[remap[name]][d]))
    mad = {d: mean(v) for d, v in diffs.items() if v}
    return RatingSummary(per_cell, mad, any(v > 1.0 for v in mad.values()))


def _usability(root: Path, session: str) -> dict[str, dict[str, str]]:
    p = root / session / "usability.csv"
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8") as f:
        return {r["psd"]: r for r in csv.DictReader(f)}


def _num(ms: list[dict[str, Any]], k: str) -> list[float]:
    return [float(m[k]) for m in ms if isinstance(m.get(k), int | float)]


def _panel(
    shot_id: str,
    scene: str,
    recs: list[RunRecord],
    run_dir: Path,
    usab: dict[str, dict[str, str]],
) -> dict[str, Any]:
    mine = [r for r in recs if r.shot_id == shot_id and r.stage != "baseline"]
    pick = json.loads((run_dir / "shots" / shot_id / "pick.json").read_text(encoding="utf-8"))
    lines = [r for r in mine if r.stage == "lines"]
    picked = [r for r in lines if r.metrics.get("variant") == pick["lines"]]
    if not picked:
        raise ValueError(f"{shot_id}: no lines record for picked variant {pick['lines']}")
    flats = [r.metrics for r in mine if r.stage == "flats"]
    text = [r.metrics for r in mine if r.stage == "text"]
    rows = [u for k, u in usab.items() if k.startswith(f"{shot_id}/")]

    def ys(col: str) -> int:
        return sum((u.get(col) or "").strip().lower() == "y" for u in rows)

    def overflows(col: str) -> int:
        return sum(str(m.get(col)).lower() in ("true", "1") for m in text)

    iou = _num([r.metrics for r in picked], "silhouette_iou")
    dis = _num(flats, "flats_disagree_pct")
    return {
        "shot_id": shot_id,
        "scene": scene,
        "silhouette_iou": mean(iou) if iou else None,
        "gpu_sec": sum(r.gpu_sec for r in mine),  # all variants: best-of-4 counts all four
        "flats_disagree_pct": mean(dis) if dis else None,
        "flats_ambiguous": sum(_num(flats, "flats_ambiguous")),
        "flats_split": sum(_num(flats, "flats_split")),
        "flats_mode": "/".join(
            sorted({str(m["flats_mode"]) for m in flats if m.get("flats_mode")})
        ),
        "text_overflow_en": overflows("text_overflow_en"),
        "text_overflow_ja": overflows("text_overflow_ja"),
        "flats_leaks_founder": ys("flats_leaks_founder"),
        "lines_hold_up": ys("lines_hold_up"),
    }


def _fmt(v: object) -> str:
    return "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _table(head: list[str], rows: list[list[object]]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows),
    ]


def _scene_row(scene: str, ps: list[dict[str, Any]]) -> list[object]:
    def agg(col: str) -> object:
        vals = [p[col] for p in ps if p[col] is not None]
        if col == "flats_mode":
            return "/".join(sorted({m for p in ps for m in p[col].split("/") if m}))
        if col in ("silhouette_iou", "flats_disagree_pct"):
            return mean(vals) if vals else None
        return sum(vals)

    return [scene, len(ps), *(agg(c) for c in COLS)]


def render_results(
    run_dir: Path, session: str, *, root: Path | None = None, target: str | None = None
) -> str:
    root = root or _default_root()
    recs, usab = _records(run_dir), _usability(root, session)
    panels = [_panel(s, sc, recs, run_dir, usab) for s, (sc, _) in _shots(run_dir).items()]
    scenes = [
        _scene_row(sc, [p for p in panels if p["scene"] == sc])
        for sc in dict.fromkeys(p["scene"] for p in panels)
    ]
    out = ["## Per scene", "", *_table(["scene", "panels", *COLS], scenes), "", "## Per panel", ""]
    out += _table(
        ["shot_id", "scene", *COLS],
        [[p["shot_id"], p["scene"], *(p[c] for c in COLS)] for p in panels],
    )
    if (root / session / "sheet.csv").exists():
        s = score_session(session, target, root=root)
        dims = [*BLIND_DIMS, "overall"]
        out += ["", "## Ratings (unblinded)", ""]
        out += _table(["cell", *dims], [[c, *(v[d] for d in dims)] for c, v in s.per_cell.items()])
        out += ["", f"low_confidence: {s.low_confidence}"]
    return "\n".join(out) + "\n"


def write_results(
    path: Path,
    run_dir: Path,
    session: str,
    *,
    root: Path | None = None,
    target: str | None = None,
) -> None:
    """Rewrite only the generated block; the founder's verdict text around it stays."""
    root = root or _default_root()
    block = f"{BEGIN}\n{render_results(run_dir, session, root=root, target=target)}{END}"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if BEGIN in old and END in old:
        head, rest = old.split(BEGIN, 1)
        text = head + block + rest.split(END, 1)[1]
    else:
        text = old + ("\n" if old else "") + block + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    shutil.copy(root / session / "key.json", path.parent / "key.json")


def _run_dir(arg: str) -> Path:
    return Path(arg) if Path(arg).is_dir() else load_config().paths.var_dir / "runs" / arg


def main() -> None:
    ap = argparse.ArgumentParser(prog="studio.spikes.art.rating")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--run", required=True)
    b.add_argument("--session", required=True)
    b.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("rerate")
    r.add_argument("--session", required=True)
    r.add_argument("--new", required=True)
    r.add_argument("--n", type=int, default=10)
    r.add_argument("--seed", type=int, default=2)
    s = sub.add_parser("score")
    s.add_argument("--session", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--target", choices=TARGETS)
    a = ap.parse_args()
    if a.cmd == "build":
        print(build_session(_run_dir(a.run), a.session, a.seed))
    elif a.cmd == "rerate":
        print(rerate_session(a.session, a.new, a.n, seed=a.seed))
    else:
        print(json.dumps(score_session(a.session, a.target).__dict__, indent=2))
        write_results(load_config().root / RESULTS, _run_dir(a.run), a.session, target=a.target)


if __name__ == "__main__":
    main()
