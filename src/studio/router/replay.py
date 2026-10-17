"""Replay backend (I§5): content-addressed recordings; a miss never reaches a live call."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

from studio.router.core import (
    Backend,
    BackendError,
    LlmReply,
    LlmRequest,
    ReplayCorruptError,
    ReplayMissError,
)
from studio.runrec import LlmUsage


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _image_hashes(req: LlmRequest) -> list[str]:
    try:
        return [_sha(p.read_bytes()) for p in req.image_paths]
    except OSError as e:
        raise BackendError(f"cannot read image: {e}") from e


def request_key(req: LlmRequest, hashes: list[str] | None = None) -> str:
    return _sha(
        _canon(
            {
                "model": req.model,
                "prompt": req.prompt,
                "schema": req.json_schema,
                "images": _image_hashes(req) if hashes is None else hashes,
            }
        )
    )


class ReplayBackend:
    name = "replay"

    def __init__(self, dir: Path, mode: Literal["replay", "record"], live: Backend | None) -> None:
        if mode == "record" and live is None:
            raise ValueError("record mode needs a live backend")
        self.dir, self.mode, self.live = dir, mode, live

    def _file(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def complete(self, req: LlmRequest) -> LlmReply:
        hashes = _image_hashes(req)
        key = request_key(req, hashes)
        f = self._file(key)
        if f.is_file():
            try:
                stored = json.loads(f.read_text(encoding="utf-8"))["reply"]
                usage = [LlmUsage.model_validate({**u, "replayed": True}) for u in stored["usage"]]
                return LlmReply(stored["raw_json"], usage, stored["model"])
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise ReplayCorruptError(f"damaged recording {f}: {e!r}") from e
        if self.mode == "replay" or self.live is None:
            raise ReplayMissError(self._miss_message(key, req, hashes))
        reply = self.live.complete(req)
        body = {
            "key": key,
            "request": {
                "model": req.model,
                "prompt": req.prompt,
                "schema": req.json_schema,
                "image_sha256s": hashes,
            },
            "reply": {
                "raw_json": reply.raw_json,
                "usage": [u.model_dump() for u in reply.usage],
                "model": reply.model,
            },
        }
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, f)
        return reply

    def _miss_message(self, key: str, req: LlmRequest, hashes: list[str]) -> str:
        schema_h = _sha(_canon(req.json_schema))[:12]
        msg = (
            f"replay miss: key={key} model={req.model} prompt={_sha(req.prompt)[:12]} "
            f"schema={schema_h} images={[h[:12] for h in hashes]}"
        )
        for f in sorted(self.dir.glob("??/*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
                q = r["request"]
                if q["model"] == req.model and _sha(_canon(q["schema"]))[:12] == schema_h:
                    return (
                        f"{msg}; nearest recording: key={r['key']} prompt={_sha(q['prompt'])[:12]} "
                        f"schema={schema_h} images={[h[:12] for h in q['image_sha256s']]}"
                    )
            except (OSError, ValueError, KeyError, TypeError):
                continue  # damaged recording must not hide the real miss
        return msg
