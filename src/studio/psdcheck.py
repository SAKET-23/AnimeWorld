"""CI-safe PSD round-trip checker: re-opens an exported .psd and diffs its layers."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from psd_tools import PSDImage


@dataclass(frozen=True)
class LayerSpec:
    name: str
    visible: bool
    width: int
    height: int


class PsdLayerMismatch(Exception):
    """Raised when a PSD's layers differ from the expected specs; the message is a diff."""


def verify_layers(path: Path, expected: Sequence[LayerSpec]) -> None:
    """Raise PsdLayerMismatch unless the top-level layers match `expected`.

    `expected` is ordered BOTTOM-TO-TOP (psd-tools order), not as Photoshop's panel shows it.
    Width/height are each layer's bounding-box size. Only top-level layers are compared;
    nested groups are not. A non-PSD or corrupt file raises psd-tools' own exception.
    """
    psd = PSDImage.open(path)  # pyright: ignore[reportUnknownMemberType]
    actual = [LayerSpec(layer.name, layer.visible, layer.width, layer.height) for layer in psd]
    if actual == list(expected):
        return
    lines = [f"PSD layers differ from expected (bottom-to-top): {path}"]
    if len(actual) != len(expected):
        lines.append(f"  count: expected {len(expected)}, got {len(actual)}")
    for i in range(max(len(actual), len(expected))):
        e = expected[i] if i < len(expected) else None
        a = actual[i] if i < len(actual) else None
        if e != a:
            lines.append(f"  [{i}] expected {e}, got {a}")
    raise PsdLayerMismatch("\n".join(lines))
