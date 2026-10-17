"""Stub; Task 9 replaces this with the real subprocess backend."""

from studio.config import RouterConfig
from studio.router.core import LlmReply, LlmRequest


class ClaudeCliBackend:
    name = "claude_cli"

    def __init__(self, cfg: RouterConfig) -> None:
        self.cfg = cfg

    def complete(self, req: LlmRequest) -> LlmReply:
        raise NotImplementedError("ClaudeCliBackend lands in Task 9")
