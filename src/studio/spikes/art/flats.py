# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Deterministic flats fill (ADR-09, SD-01-04): lines bound the regions, mask labels name them."""

import json
from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.morphology import disk

from studio.contracts.v0 import CharacterId
from studio.spikes.art.data import SET_COLOUR, check_name, load_palette

__all__ = [
    "SET_COLOUR",
    "FlatsParams",
    "FlatsResult",
    "fill_flats",
    "mask_only_flats",
    "palette_for_labels",
    "restamp_ids",
]

RESTAMP_PARTS = ("mark", "bandage", "eyes")


@dataclass(frozen=True)
class FlatsParams:
    close_px: int = 2
    split_min_frac: float = 0.25
    split_min_px: int = 200
    min_region_px: int = 30
    majority_min: float = 0.5
    ref_width: int = 1600


@dataclass(frozen=True)
class FlatsResult:
    label_map: NDArray[np.uint16]
    rgba: NDArray[np.uint8]
    disagree_pct: float
    n_regions: int
    n_ambiguous: int
    n_split: int


_DEFAULT = FlatsParams()


def _rgba(label_map: NDArray[np.uint16], palette: Mapping[int, str]) -> NDArray[np.uint8]:
    """Palette colours (#RRGGBB opaque, #RRGGBBAA with alpha); label 0 transparent unless named."""
    lut = np.zeros((int(label_map.max()) + 1, 4), np.uint8)
    for lab in np.unique(label_map):
        if lab == 0 and 0 not in palette:
            continue
        h = palette[int(lab)].lstrip("#")
        a = int(h[6:8], 16) if len(h) == 8 else 255
        lut[lab] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)
    return lut[label_map]


def _disagree(final: NDArray[np.uint16], labels: NDArray[np.uint16]) -> float:
    fg = labels != 0
    n = int(fg.sum())
    return float((final[fg] != labels[fg]).sum()) / n * 100 if n else 0.0


def mask_only_flats(labels: NDArray[np.uint16], palette: Mapping[int, str]) -> FlatsResult:
    """Last rung of the retry ladder: flats straight from the 3D labels."""
    lm = labels.copy()
    return FlatsResult(lm, _rgba(lm, palette), 0.0, len(np.unique(lm[lm != 0])), 0, 0)


def fill_flats(
    lines: NDArray[np.bool_],
    labels: NDArray[np.uint16],
    palette: Mapping[int, str],
    params: FlatsParams = _DEFAULT,
    restamp: Collection[int] = (),
) -> FlatsResult:
    """`restamp`: label ids copied back from the 3D mask after the vote (see restamp_ids)."""
    s = labels.shape[1] / params.ref_width
    r = round(params.close_px * s)
    # Pixel counts are areas, so they scale with s squared.
    split_px, min_px = params.split_min_px * s * s, params.min_region_px * s * s

    closed = lines.astype(np.uint8)
    if r > 0:
        closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, np.asarray(cast(Any, disk(r)), np.uint8))
    closed = closed.astype(bool)
    comp, n = cast(Any, ndimage.label(~closed))  # default structure is 4-connected
    if n == 0:
        return FlatsResult(labels.copy(), _rgba(labels, palette), 0.0, 0, 0, 0)

    # Per-region label histograms, from the unique (region, label) pairs.
    base = int(labels.max()) + 1
    keys, cnts = np.unique(
        comp[~closed].astype(np.int64) * base + labels[~closed], return_counts=True
    )
    hist: dict[int, dict[int, int]] = defaultdict(dict)
    for k, c in zip(keys.tolist(), cnts.tolist(), strict=True):
        hist[k // base][k % base] = c

    # Territories (line pixels join the nearest region) give region adjacency.
    iy, ix = cast(
        Any, ndimage.distance_transform_edt(closed, return_distances=False, return_indices=True)
    )
    terr = comp[iy, ix]
    border: dict[tuple[int, int], int] = defaultdict(int)
    for a, b in ((terr[:, :-1], terr[:, 1:]), (terr[:-1], terr[1:])):
        d = a != b
        pk, pc = np.unique(a[d].astype(np.int64) * (n + 1) + b[d], return_counts=True)
        for k, c in zip(pk.tolist(), pc.tolist(), strict=True):
            border[(k // (n + 1), k % (n + 1))] += c
            border[(k % (n + 1), k // (n + 1))] += c

    # Majority, ties to the lowest label id.
    major = np.zeros(n + 1, np.uint16)
    splits: dict[int, list[int]] = {}
    ambiguous: list[int] = []
    for reg, h in hist.items():
        total = sum(h.values())
        lab, cnt = min(h.items(), key=lambda kv: (-kv[1], kv[0]))
        major[reg] = lab
        keep = [lb for lb, c in h.items() if c / total >= params.split_min_frac and c >= split_px]
        if len(keep) > 1:
            splits[reg] = keep
        elif cnt / total < params.majority_min or total < min_px:
            ambiguous.append(reg)

    final_major = major.copy()
    for reg in ambiguous:
        nb = [(c, b) for (a, b), c in border.items() if a == reg and b != reg]
        if nb:
            best = min(nb, key=lambda cb: (-cb[0], major[cb[1]]))
            final_major[reg] = major[best[1]]

    out = final_major[comp]
    for reg, keep in splits.items():
        m = comp == reg
        out[m] = np.where(np.isin(labels[m], keep), labels[m], major[reg])
    out = out[iy, ix].astype(np.uint16)  # line pixels take the nearest region's label
    # No halo: a foreground line pixel that landed on background keeps its mask label.
    out = np.where(closed & (out == 0) & (labels != 0), labels, out).astype(np.uint16)
    # Small continuity parts the vote can erase come straight from the 3D mask (still ADR-09).
    out = np.where(np.isin(labels, list(restamp)), labels, out).astype(np.uint16)
    return FlatsResult(
        out, _rgba(out, palette), _disagree(out, labels), n, len(ambiguous), len(splits)
    )


def restamp_ids(table: Mapping[int, str]) -> set[int]:
    """Label ids of the mark, bandage and eyes parts, for fill_flats(restamp=...)."""
    return {
        lab
        for lab, name in table.items()
        if name.startswith("char_") and name.rpartition("/")[2] in RESTAMP_PARTS
    }


def palette_for_labels(
    table: Mapping[int, str],
    outfits: Mapping[CharacterId, Literal["A", "B"]],
    target: Literal["manga", "webtoon"],
    data_dir: Path,
) -> dict[int, str]:
    """Label id -> sRGB hex; the one palette builder shared with 0.2. set/* get alpha 00.

    Unknown labels raise KeyError; names that are not [a-z0-9_]+ ids raise ValueError.
    """
    out: dict[int, str] = {}
    for lab, name in table.items():
        if name.startswith("char_") and "/" in name:
            cid, part = name.split("/", 1)
            out[lab] = load_palette(cid, target, outfits[cid])[part]
        elif name.startswith("prop_"):
            f = data_dir / "props" / f"{check_name(name, 'prop')}.json"
            out[lab] = json.loads(f.read_text())["colour"][target]
        elif name.startswith("set/"):
            out[lab] = SET_COLOUR[target] + "00"  # transparent: the Background layer is the set
        else:
            raise KeyError(name)
    return out
