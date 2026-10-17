"""Headless Claude Code backend (I§5): drives `claude -p` on the Max plan, read-only."""

import base64
import json
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from studio.config import RouterConfig
from studio.router.core import BackendError, LlmReply, LlmRequest
from studio.runrec import LlmUsage

_MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class ClaudeCliBackend:
    name = "claude_cli"

    def __init__(
        self,
        cfg: RouterConfig,
        *,
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.cfg = cfg
        self._run = run

    def _prompt(self, req: LlmRequest) -> str:
        # Paths go in argv only, never in LlmRequest.prompt, so the replay key stays portable.
        return " ".join([req.prompt, *(str(p.resolve()) for p in req.image_paths)])

    def build_argv(self, req: LlmRequest) -> list[str]:
        schema = json.dumps(req.json_schema, separators=(",", ":"))
        if self.cfg.image_mode == "stream_json":
            return [
                "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--verbose", "--model", req.model, "--tools", "", "--json-schema", schema,
                "--restricted", "--strict-mcp-config", "--no-session-persistence",
            ]  # fmt: skip
        argv = [
            "claude", "-p", self._prompt(req), "--output-format", "json", "--model", req.model,
            "--json-schema", schema, "--restricted", "--strict-mcp-config", "--tools", "Read",
        ]  # fmt: skip
        for d in dict.fromkeys(str(p.parent) for p in req.image_paths):
            argv += ["--add-dir", d]
        return [*argv, "--no-session-persistence", "--max-turns", str(self.cfg.max_turns)]

    def _stdin(self, req: LlmRequest) -> str | None:
        if self.cfg.image_mode != "stream_json":
            return None
        try:
            blocks: list[dict[str, Any]] = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": _MEDIA.get(p.suffix.lower(), "image/png"),
                        "data": base64.b64encode(p.read_bytes()).decode(),
                    },
                }
                for p in req.image_paths
            ]
        except OSError as e:
            raise BackendError(f"cannot read image: {e}") from e
        blocks.append({"type": "text", "text": req.prompt})
        return json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"

    def _stage(self, req: LlmRequest, cwd: Path) -> LlmRequest:
        """Copy the images into a private dir so --add-dir grants Read on them, not siblings."""
        if self.cfg.image_mode == "stream_json" or not req.image_paths:
            return req
        d = cwd / "images"
        d.mkdir()
        staged = [d / f"{i}{p.suffix.lower()}" for i, p in enumerate(req.image_paths)]
        for src, dst in zip(req.image_paths, staged, strict=True):
            shutil.copyfile(src, dst)
        return replace(req, image_paths=tuple(staged))

    def complete(self, req: LlmRequest) -> LlmReply:
        start = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as cwd:
                argv = self.build_argv(self._stage(req, Path(cwd).resolve()))
                stdin = self._stdin(req)
                p = self._run(
                    argv, cwd=cwd, input=stdin, capture_output=True, text=True,
                    timeout=self.cfg.timeout_s, check=False,
                )  # fmt: skip
        except subprocess.TimeoutExpired as e:
            raise BackendError(f"claude timed out after {self.cfg.timeout_s}s") from e
        except OSError as e:
            raise BackendError(f"cannot run claude: {e}") from e
        if p.returncode != 0:
            raise BackendError(f"claude exited {p.returncode}: {p.stderr[:300]}")
        return parse_stdout(p.stdout, (time.monotonic() - start) * 1000)


def parse_stdout(stdout: str, latency_ms: float) -> LlmReply:
    """Parse `--output-format json` stdout, or the final `result` line of stream-json."""
    obj: Any
    try:
        obj = json.loads(stdout)
    except json.JSONDecodeError:
        obj = None
        for line in reversed(stdout.splitlines()):
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(cand, dict) and cast(dict[str, Any], cand).get("type") == "result":
                obj = cand  # pyright: ignore[reportUnknownVariableType]
                break
    if not isinstance(obj, dict):
        raise BackendError(f"claude stdout is not a JSON result: {stdout[:200]!r}")
    res = cast(dict[str, Any], obj)
    if res.get("is_error"):
        raise BackendError(f"claude reported an error: {str(res.get('result'))[:300]}")
    raw = res.get("structured_output")
    if not isinstance(raw, dict):
        raise BackendError(f"structured_output missing or not an object: {str(raw)[:200]!r}")
    try:
        usage: dict[str, Any] = res["usage"]
        models: dict[str, dict[str, Any]] = res["modelUsage"]
        # modelUsage also lists CLI helper models (haiku wrote more tokens than sonnet in the
        # fixture); top-level `usage` is the main model's, so match it. shortcut: R-24's
        # "most output tokens" picks the helper here; fall back to it if nothing matches.
        by_out = sorted(models, key=lambda m: models[m]["outputTokens"], reverse=True)
        main = next(
            (m for m in models if models[m]["outputTokens"] == usage["output_tokens"]), by_out[0]
        )
        return LlmReply(
            cast(dict[str, Any], raw),
            [
                LlmUsage(
                    model=m,
                    input_tokens=u["inputTokens"],
                    output_tokens=u["outputTokens"],
                    cache_read_tokens=u.get("cacheReadInputTokens", 0),
                    cache_write_tokens=u.get("cacheCreationInputTokens", 0),
                    latency_ms=latency_ms if m == main else 0.0,  # wall time counted once
                    cli_reported_cost_usd=u.get("costUSD"),
                )
                for m, u in models.items()
            ],
            main,
        )
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise BackendError(f"unexpected usage shape in claude output: {e!r}") from e
