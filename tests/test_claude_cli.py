import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel

from studio.config import RouterConfig, load_config
from studio.cost import load_prices, shadow_cost
from studio.router import BackendError, LlmRequest, ModelRouter
from studio.router.claude_cli import ClaudeCliBackend, parse_stdout

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config().router
IMAGE_MODE = CFG.image_mode
RAW = (ROOT / "tests/fixtures/replay/raw_cli_stdout.json").read_text()
IMG = ROOT / "tests/fixtures/images/red_circle_4071.png"
# Same text as scripts/verify_claude_image.py PROMPT; path-free so the replay key is portable.
PROMPT = (
    "Look at the attached image. Report the colour of the filled shape, whether it is "
    "on the left or right half of the image, and the digits written in the image."
)


class Answer(BaseModel):
    shape_colour: Literal["red", "green", "blue", "black"]
    shape_side: Literal["left", "right"]
    digits: str


def _recorded_flags() -> set[str]:
    # Written by scripts/verify_claude_image.py; flags only, so it's path-free and committable.
    return set(json.loads((ROOT / "tests/fixtures/replay/recorded_argv.json").read_text())["flags"])


def req(*images: Path) -> LlmRequest:
    return LlmRequest("p", Answer.model_json_schema(), tuple(images), CFG.model)


def fake_run(stdout: str = RAW, returncode: int = 0, seen: dict[str, Any] | None = None) -> Any:
    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if seen is not None:
            seen.update(kw, argv=argv)
        return subprocess.CompletedProcess(argv, returncode, stdout, "boom")

    return run


def test_argv_built(tmp_path: Path):
    img = tmp_path / "a" / "x.png"
    img.parent.mkdir()
    img.write_bytes(b"x")
    argv = ClaudeCliBackend(CFG).build_argv(req(img, img))
    for tok in ("-p", "--json-schema", "--restricted", "--strict-mcp-config"):
        assert tok in argv
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == "Read"
    assert argv.count("--add-dir") == 1 and argv[argv.index("--add-dir") + 1] == str(img.parent)


def test_argv_prompt_has_image_paths_but_request_does_not(tmp_path: Path):
    img = tmp_path / "x.png"
    img.write_bytes(b"x")
    r = req(img)
    argv = ClaudeCliBackend(CFG).build_argv(r)
    assert str(img.resolve()) in argv[argv.index("-p") + 1] and str(img.resolve()) not in r.prompt


@pytest.mark.skipif(IMAGE_MODE != "path", reason="recorded argv is mode A")
def test_argv_flags_match_recorded_argv(tmp_path: Path):
    img = tmp_path / "x.png"
    img.write_bytes(b"x")  # --add-dir only appears when there is an image dir to grant
    argv = ClaudeCliBackend(CFG).build_argv(req(img))
    assert {t for t in argv if t.startswith("--")} == _recorded_flags()


def test_read_grant_covers_only_the_request_images(tmp_path: Path):
    img = tmp_path / "a" / "x.png"
    img.parent.mkdir()
    img.write_bytes(b"x")
    (img.parent / "secret.txt").write_text("not for the model")
    seen: dict[str, Any] = {}

    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        grant = Path(argv[argv.index("--add-dir") + 1])
        seen["listing"] = sorted(f.name for f in grant.iterdir())
        seen["prompt"] = argv[argv.index("-p") + 1]
        return subprocess.CompletedProcess(argv, 0, RAW, "")

    ClaudeCliBackend(CFG, run=run).complete(req(img))
    assert seen["listing"] == ["0.png"] and str(img.parent) not in seen["prompt"]


@pytest.mark.parametrize("mode", ["path", "stream_json"])
def test_argv_isolates_mcp_in_every_mode(mode: Literal["path", "stream_json"]):
    cfg = CFG.model_copy(update={"image_mode": mode})
    argv = ClaudeCliBackend(cfg).build_argv(req())
    assert "--restricted" in argv and "--strict-mcp-config" in argv


def test_cwd_is_temp_dir():
    seen: dict[str, Any] = {}
    ClaudeCliBackend(CFG, run=fake_run(seen=seen)).complete(req())
    assert Path(seen["cwd"]) != Path.cwd() and seen["timeout"] == CFG.timeout_s


def test_parse_reply():
    r = parse_stdout(RAW, 1234.0)
    assert r.raw_json == {"shape_colour": "red", "shape_side": "left", "digits": "4071"}
    assert r.model == "claude-sonnet-5-5"  # the key whose tokens match top-level usage
    by = {u.model: u for u in r.usage}
    assert set(by) == {"claude-sonnet-5-5", "claude-haiku-5-5"}
    assert (
        by["claude-haiku-5-5"].output_tokens == 271 and by["claude-haiku-5-5"].input_tokens == 1256
    )
    assert (
        by["claude-sonnet-5-5"].output_tokens == 198
        and by["claude-sonnet-5-5"].cache_write_tokens == 4308
    )
    assert sum(u.latency_ms for u in r.usage) == 1234.0  # wall time counted once
    assert sum(u.cli_reported_cost_usd or 0 for u in r.usage) == pytest.approx(0.0198619)


def test_parse_empty_model_usage_is_backend_error():
    obj = json.loads(RAW) | {"modelUsage": {}}
    with pytest.raises(BackendError, match="usage shape"):
        parse_stdout(json.dumps(obj), 1.0)


def test_router_result_and_shadow_cost_include_helper_model():
    out = ModelRouter(CFG, backend=ClaudeCliBackend(CFG, run=fake_run())).call(PROMPT, Answer)
    assert {u.model for u in out.usage} == {"claude-sonnet-5-5", "claude-haiku-5-5"}
    prices = load_prices()
    both = shadow_cost(out.usage, 0, prices).llm_usd
    main = shadow_cost([u for u in out.usage if "sonnet" in u.model], 0, prices).llm_usd
    assert both > main  # haiku's tokens are priced, not dropped


@pytest.mark.parametrize(
    "stdout,code",
    [
        (RAW, 1),
        ('{"is_error": true, "result": "rate limited"}', 0),
        ("not json", 0),
        (json.dumps({**json.loads(RAW), "structured_output": "prose, not an object"}), 0),
        (json.dumps({k: v for k, v in json.loads(RAW).items() if k != "usage"}), 0),
    ],
)
def test_cli_error_raises(stdout: str, code: int):
    with pytest.raises(BackendError):
        ClaudeCliBackend(CFG, run=fake_run(stdout, code)).complete(req())


def test_timeout_raises():
    def boom(*a: Any, **k: Any):
        raise subprocess.TimeoutExpired("claude", 1)

    with pytest.raises(BackendError):
        ClaudeCliBackend(CFG, run=boom).complete(req())


def test_stream_json_mode(tmp_path: Path):
    cfg = RouterConfig(**{**CFG.model_dump(), "image_mode": "stream_json"})
    img = tmp_path / "x.png"
    img.write_bytes(b"x")
    seen: dict[str, Any] = {}
    stream = '{"type": "system"}\n' + RAW.replace("\n", "") + "\n"
    out = ClaudeCliBackend(cfg, run=fake_run(stream, seen=seen)).complete(req(img))
    assert out.raw_json["digits"] == "4071"
    assert seen["argv"][seen["argv"].index("--tools") + 1] == ""
    content = json.loads(seen["input"])["message"]["content"]
    assert content[0]["source"]["type"] == "base64" and content[1]["type"] == "text"
    assert str(img) not in content[1]["text"]


def test_scrub_removes_session_and_uuid():
    spec = importlib.util.spec_from_file_location("verify", ROOT / "scripts/verify_claude_image.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.scrub('{"session_id":"real-1","a":{"uuid":"real-2","k":1}}\nplain')
    assert "real" not in out and json.loads(out.splitlines()[0])["a"]["k"] == 1
    sysline = (
        '{"type":"system","cwd":"/private/var/x","memory_paths":["/Users/jo/.claude/m"],"n":1}'
    )
    out = mod.scrub(sysline)
    assert "/private" not in out and "/Users" not in out and json.loads(out)["n"] == 1


def test_committed_fixture_is_scrubbed():
    d = json.loads(RAW)
    assert d["session_id"] == "SCRUBBED" and d["uuid"] == "SCRUBBED"


def _cfg(backend: Literal["replay", "record"]) -> Any:
    c = load_config()
    return c.model_copy(
        update={
            "router": c.router.model_copy(
                update={"backend": backend, "replay_dir": ROOT / "tests/fixtures/replay"}
            )
        }
    )


@pytest.mark.max
def test_live_image_call():
    out = ModelRouter.from_config(_cfg("record")).call(PROMPT, Answer, images=[IMG])
    assert out.value.digits == "4071" and out.value.shape_colour == "red"
    assert out.value.shape_side == "left"


def test_ci_replays_image_call(monkeypatch: pytest.MonkeyPatch):
    def no_run(*a: Any, **k: Any):
        pytest.fail("subprocess called")

    monkeypatch.setattr(subprocess, "run", no_run)
    out = ModelRouter.from_config(_cfg("replay")).call(PROMPT, Answer, images=[IMG])
    assert out.value.digits == "4071" and out.usage[0].replayed
