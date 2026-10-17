"""Golden-set eval harness: per-code precision/recall with Wilson lower bounds."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from studio.contracts.v0 import DefectCode


class ManifestRow(BaseModel):
    shot_id: str
    image_path: str  # relative to the manifest's folder
    defect_codes: list[DefectCode]  # [] = clean shot
    injection_mask_path: str | None = None
    clean_twin_shot_id: str | None = None
    split: Literal["calibration", "heldout"]
    confirmed: bool = True  # unconfirmed rows are dropped and counted
    tags: list[str] = []


Checker = Callable[[ManifestRow, Path], set[str]]  # (row, manifest_dir) -> predicted codes


class CodeStats(BaseModel):
    code: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    precision_wilson_low: float | None
    recall_wilson_low: float | None


class EvalReport(BaseModel):
    manifest: str
    split: str | None
    n_rows: int
    n_dropped_unconfirmed: int
    per_code: list[CodeStats]
    by_tag: dict[str, list[CodeStats]] = {}


def load_manifest(path: Path) -> list[ManifestRow]:
    rows = [
        ManifestRow.model_validate_json(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    seen: set[str] = set()
    for r in rows:  # predictions are keyed by shot_id, so a duplicate would be miscounted
        if r.shot_id in seen:
            raise ValueError(f"duplicate shot_id {r.shot_id!r} in {path}")
        seen.add(r.shot_id)
    return rows


def wilson_lower(successes: int, n: int, z: float = 1.959964) -> float | None:
    if n == 0:
        return None
    p, z2 = successes / n, z * z
    centre = p + z2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z2 / n))


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _stats(
    codes: list[str], rows: list[ManifestRow], preds: dict[str, set[str]]
) -> list[CodeStats]:
    out: list[CodeStats] = []
    for code in codes:
        pairs = [(code in r.defect_codes, code in preds[r.shot_id]) for r in rows]
        tp = sum(t and p for t, p in pairs)
        fp = sum(p and not t for t, p in pairs)
        fn = sum(t and not p for t, p in pairs)
        tn = sum(not t and not p for t, p in pairs)
        out.append(
            CodeStats(
                code=code,
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
                precision=_ratio(tp, tp + fp),
                recall=_ratio(tp, tp + fn),
                precision_wilson_low=wilson_lower(tp, tp + fp),
                recall_wilson_low=wilson_lower(tp, tp + fn),
            )
        )
    return out


def run_eval(
    manifest: Path,
    checker: Checker,
    *,
    split: Literal["calibration", "heldout"] | None = None,
) -> EvalReport:
    rows = [r for r in load_manifest(manifest) if split is None or r.split == split]
    kept = [r for r in rows if r.confirmed]
    preds = {r.shot_id: checker(r, manifest.parent) for r in kept}
    codes = sorted(
        {c for r in kept for c in r.defect_codes} | {c for p in preds.values() for c in p}
    )
    tags = sorted({t for r in kept for t in r.tags})
    return EvalReport(
        manifest=str(manifest),
        split=split,
        n_rows=len(kept),
        n_dropped_unconfirmed=len(rows) - len(kept),
        per_code=_stats(codes, kept, preds),
        by_tag={t: _stats(codes, [r for r in kept if t in r.tags], preds) for t in tags},
    )


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def write_report(report: EvalReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    lines = [
        f"# Eval report: {report.manifest}",
        "",
        f"split={report.split} rows={report.n_rows} dropped_unconfirmed={report.n_dropped_unconfirmed}",
        "",
        "| code | tp | fp | fn | tn | precision | recall | precision Wilson low | recall Wilson low |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s.code} | {s.tp} | {s.fp} | {s.fn} | {s.tn} | {_f(s.precision)} | {_f(s.recall)} "
        f"| {_f(s.precision_wilson_low)} | {_f(s.recall_wilson_low)} |"
        for s in report.per_code
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


class DummyChecker:
    def __init__(self, predictions: Mapping[str, set[str]]) -> None:
        self._p = predictions

    def __call__(self, row: ManifestRow, manifest_dir: Path) -> set[str]:
        return set(self._p.get(row.shot_id, set()))
