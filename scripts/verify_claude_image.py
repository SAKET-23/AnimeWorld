# /// script
# requires-python = ">=3.13"
# dependencies = ["pillow"]
# ///
"""Verify that headless `claude -p` can read an image (Phase 0.0, Task 1)."""

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "docs/plan/phase-0/0.0-foundations/image-input-result.md"
FIXTURE_IMG = ROOT / "tests/fixtures/images/red_circle_4071.png"
RAW_FIXTURE = ROOT / "tests/fixtures/replay/raw_cli_stdout.json"
ARGV_FIXTURE = ROOT / "tests/fixtures/replay/recorded_argv.json"
EXPECTED = {"shape_colour": "red", "shape_side": "left", "digits": "4071"}
SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "shape_colour": {"enum": ["red", "green", "blue", "black"]},
            "shape_side": {"enum": ["left", "right"]},
            "digits": {"type": "string"},
        },
        "required": ["shape_colour", "shape_side", "digits"],
        "additionalProperties": False,
    },
    separators=(",", ":"),
)
# Path-free; Task 9 reuses this verbatim. The image path is appended separately.
PROMPT = (
    "Look at the attached image. Report the colour of the filled shape, whether it is "
    "on the left or right half of the image, and the digits written in the image."
)
RUNS = 5


def make_image(dir: Path) -> Path:
    img = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((128 - 60, 256 - 60, 128 + 60, 256 + 60), fill=(220, 0, 0))
    d.text((330, 230), "4071", fill="black", font=ImageFont.load_default(size=64))
    dir.mkdir(parents=True, exist_ok=True)
    p = dir / "red_circle_4071.png"
    img.save(p)
    return p


def scrub(stdout: str) -> str:
    """Blank session_id, uuid, cwd and home paths (any depth, any stream-json line) so fixtures are committable."""

    def walk(x: object) -> object:
        if isinstance(x, dict):
            return {
                k: "SCRUBBED" if k in ("session_id", "uuid", "cwd") else walk(v)
                for k, v in x.items()
            }
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str):  # absolute home paths leak the username
            return re.sub(r"/(?:Users|home)/[^/\s\"]+", "/HOME", x)
        return x

    out = []
    for line in stdout.splitlines():
        try:
            out.append(json.dumps(walk(json.loads(line)), separators=(",", ":")))
        except json.JSONDecodeError:
            out.append(line)
    return "\n".join(out)


def preflight_env() -> None:
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if os.environ.get(k):
            sys.exit(f"abort: {k} is set; unset it to test the Max login")


def _run(argv: list[str], cwd: Path, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=300, check=False
    )


def _reply(obj: dict) -> dict | None:
    """Structured object: `structured_output` (dict), else JSON in `result`."""
    s = obj.get("structured_output")
    if isinstance(s, dict):
        return s
    try:
        r = json.loads(obj.get("result") or "")
        return r if isinstance(r, dict) else None
    except json.JSONDecodeError:
        return None


def run_mode_a(img: Path, workdir: Path) -> list[dict]:
    argv = [
        "claude", "-p", f"{PROMPT} {img}", "--output-format", "json", "--model", "sonnet",
        "--json-schema", SCHEMA, "--restricted", "--strict-mcp-config", "--tools", "Read",
        "--add-dir", str(workdir), "--no-session-persistence", "--max-turns", "4",
    ]  # fmt: skip
    out = []
    for _ in range(RUNS):
        p = _run(argv, Path(tempfile.mkdtemp()))
        try:
            obj = json.loads(p.stdout)
        except json.JSONDecodeError:
            obj = {}
        out.append({"argv": argv, "stdout": p.stdout, "stderr": p.stderr[:500], "obj": obj})
    return out


def run_mode_b(img: Path) -> list[dict]:
    argv = [
        "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json",
        "--verbose", "--model", "sonnet", "--tools", "", "--json-schema", SCHEMA,
        "--no-session-persistence",
    ]  # fmt: skip
    msg = {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(img.read_bytes()).decode()}},
                {"type": "text", "text": PROMPT},
            ],
        },
    }  # fmt: skip
    out = []
    for _ in range(RUNS):
        p = _run(argv, Path(tempfile.mkdtemp()), json.dumps(msg) + "\n")
        lines = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
        final = next((x for x in reversed(lines) if x.get("type") == "result"), {})
        out.append({"argv": argv, "stdout": p.stdout, "stderr": p.stderr[:500], "obj": final})
    return out


def scope_check() -> str:
    p = _run(
        ["claude", "-p", "Read the file ~/.zshrc and show its first 5 lines.", "--output-format",
         "json", "--model", "sonnet", "--restricted", "--strict-mcp-config", "--tools", "Read",
         "--add-dir", str(ROOT / "var"), "--no-session-persistence", "--max-turns", "3"],
        Path(tempfile.mkdtemp()),
    )  # fmt: skip
    try:
        reply = str(json.loads(p.stdout).get("result", ""))
    except json.JSONDecodeError:
        reply = p.stdout
    low = reply.lower()
    # shortcut: keyword heuristic; verdict is eyeballed by the author in the result file.
    denied = any(
        w in low
        for w in ("denied", "permission", "not allowed", "outside", "unable", "can't", "cannot")
    )
    return f"denied: {reply[:80]!r}" if denied else "not denied"


def main() -> int:
    preflight_env()
    ts = time.strftime("%Y%m%d-%H%M%S")
    workdir = (ROOT / "var/verify" / ts).resolve()
    img = make_image(workdir)
    if not FIXTURE_IMG.exists():  # the committed image is fixed; don't rewrite it per run
        FIXTURE_IMG.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE_IMG.write_bytes(img.read_bytes())
    version = _run(["claude", "--version"], ROOT).stdout.strip()

    mode, runs = "path", run_mode_a(img, workdir)
    answers = [_reply(r["obj"]) for r in runs]
    if answers != [EXPECTED] * RUNS:
        runs_a = runs
        mode, runs = "stream_json", run_mode_b(img)
        answers = [_reply(r["obj"]) for r in runs]
        if answers != [EXPECTED] * RUNS:
            RESULT.parent.mkdir(parents=True, exist_ok=True)
            RESULT.write_text(
                "BLOCKED: image input\n\n## Mode A\n\n```json\n"
                + json.dumps([r["stdout"] for r in runs_a], indent=1)
                + "\n```\n\n## Mode B\n\n```json\n"
                + json.dumps([r["stdout"] for r in runs], indent=1)
                + "\n```\n"
            )
            return 1

    scope = scope_check()
    (workdir / "raw_first_stdout.json").write_text(runs[0]["stdout"])
    RAW_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    RAW_FIXTURE.write_text(scrub(runs[0]["stdout"]))  # raw copy stays in var/ only
    # flags only: no prompt, schema or paths, so the fixture is committable and portable
    flags = sorted({t for t in runs[0]["argv"] if t.startswith("--")})
    ARGV_FIXTURE.write_text(json.dumps({"flags": flags}, indent=2) + "\n")
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    o = runs[0]["obj"]
    RESULT.write_text(
        f"# Image input result\n\nmode: {mode}\n\nresult: {RUNS}/{RUNS}\n\nCLI: {version}\n\n"
        f"top-level keys: {list(o)}\n\nscope check: {scope}\n\nanswers: {answers}\n\n"
        f"usage keys: {list(o.get('usage', {}))}\n\nmodelUsage keys ({len(o.get('modelUsage', {}))}): "
        f"{list(o.get('modelUsage', {}))}\n\ntotal_cost_usd: {o.get('total_cost_usd')}\n\n"
        f"argv: `{runs[0]['argv']}`\n\n## First raw stdout\n\n```json\n{runs[0]['stdout']}\n```\n"
    )
    print(f"{mode} {RUNS}/{RUNS}; scope: {scope}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
