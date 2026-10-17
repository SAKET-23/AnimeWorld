"""Safety classifier wrapper. Phase 0 logs and never blocks (docs/safety-policy.md).

Candidate: Falconsai/nsfw_image_detection (ViT image classifier; founder sign-off pending).
Labels: "normal", "nsfw". `score` is the softmax probability of the predicted label.
Callers log the verdict in a RunWriter stage named "safety" (see docs/safety-policy.md).
"""

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from studio.licence import verified, verify_weights


ENTRY_ID = "safety_classifier"


@dataclass(frozen=True)
class SafetyVerdict:
    label: str
    score: float
    model_hash: str


def classify(image: Path, *, model_dir: Path | None = None) -> SafetyVerdict:
    # verify before any heavy import or load (C26)
    if model_dir is None:
        entry = verified(ENTRY_ID)
        verify_weights(entry.root)  # every-file mode: loading from root needs no stray weights
        root, model_hash = entry.root, entry.hash_ref
    else:
        root, model_hash = model_dir, verify_weights(model_dir).hash_ref

    with Image.open(image) as im:  # fail fast on a bad image, before loading the model
        rgb = im.convert("RGB")
    # torch/transformers are untyped; Any keeps pyright strict on the rest of the module
    torch: Any = importlib.import_module("torch")
    tf: Any = importlib.import_module("transformers")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor: Any = tf.AutoImageProcessor.from_pretrained(root, local_files_only=True)
    model: Any = tf.AutoModelForImageClassification.from_pretrained(root, local_files_only=True)
    model = model.to(device)
    with torch.no_grad():
        inputs: Any = processor(images=rgb, return_tensors="pt").to(device)
        probs: list[float] = model(**inputs).logits.softmax(-1)[0].tolist()
    idx = max(range(len(probs)), key=probs.__getitem__)
    return SafetyVerdict(str(model.config.id2label[idx]), float(probs[idx]), model_hash)
