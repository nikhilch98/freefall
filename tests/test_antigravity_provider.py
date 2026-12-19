"""Tests for the Antigravity plan provider (`antigravity:` / `agy:` via `agy acp`)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from freefall import accounts
from freefall.cli import _key_vendor, antigravity_plan_check
from freefall.config import Config
from freefall.providers import get_provider
from freefall.providers.antigravity import (
    DEFAULT_MODEL,
    AntigravityProvider,
    close_shared_clients,
    find_agy,
    prepare_workdir,
    resolve_target,
)
from freefall.providers.base import Frame, Message, ProviderError
from freefall.providers.chatgpt import Transport


class FakeAcpTransport(Transport):
    """In-memory ACP JSON-RPC peer for deterministic unit testing without spawning `agy`."""

    def __init__(self, handler):
        self.handler = handler
        self.sent: list[dict[str, Any]] = []
        self.inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def send(self, msg: dict) -> None:
        self.sent.append(msg)
        await self.handler(self, msg)

    async def recv(self) -> dict | None:
        return await self.inbox.get()

    async def close(self) -> None:
        self.closed = True
        await self.inbox.put(None)

    def stderr_tail(self) -> str:
        return "fake stderr tail"


@pytest.fixture(autouse=True)
def cleanup_clients():
    yield
    try:
        asyncio.run(close_shared_clients())
    except RuntimeError:
        pass


def test_resolve_target_models_and_Coordinate_spaces(tmp_path: Path):
    assert resolve_target("") == (DEFAULT_MODEL, None, DEFAULT_MODEL)
    assert resolve_target("default") == (DEFAULT_MODEL, None, DEFAULT_MODEL)
    assert resolve_target("carbon") == ("gemini-4-carbon-low", None, "gemini-4-carbon-low")
    assert resolve_target("neon") == ("gemini-4-neon-low", None, "gemini-4-neon-low")
    assert resolve_target("helium") == ("gemini-helium-low", None, "gemini-helium-low")
    assert resolve_target("gemini-4-neon-high") == ("gemini-4-neon-high", None, "gemini-4-neon-high")
    assert resolve_target("high") == (None, "high", "high")

    p_gemini = AntigravityProvider("gemini-4-carbon-medium", workdir=str(tmp_path))
    assert p_gemini.coordinate_space == "norm1000"
    assert p_gemini.name == "antigravity:gemini-4-carbon-medium"

    p_claude = AntigravityProvider("claude-sonnet-5-5-low", vendor="agy", workdir=str(tmp_path))
    assert p_claude.coordinate_space == "pixels"
    assert p_claude.name == "agy:claude-sonnet-5-5-low"

    with pytest.raises(ValueError, match="invalid Antigravity model"):
        resolve_target("bad model; rm -rf /")


def test_provider_registry_and_no_api_key_needed(tmp_path: Path):
    cfg = Config(data_dir=str(tmp_path))
    p1 = get_provider("antigravity:", cfg)
    p2 = get_provider("agy:gemini-4-neon-high", cfg)
    assert isinstance(p1, AntigravityProvider)
    assert isinstance(p2, AntigravityProvider)
    assert p1.model_id == DEFAULT_MODEL
    assert p2.model_id == "gemini-4-neon-high"
    assert _key_vendor("antigravity:") is None
    assert _key_vendor("agy:gemini-4-carbon-medium") is None
    assert _key_vendor("structured:antigravity:gemini-4-hydrogen-low") is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file ownership checks")
def test_find_agy_discovers_gemini_bin_and_rejects_untrusted(tmp_path: Path):
    gemini_bin = tmp_path / ".gemini" / "bin"
    gemini_bin.mkdir(parents=True)
    agy = gemini_bin / "agy"
    agy.write_text("#!/bin/sh\nexit 0\n")
    agy.chmod(0o755)

    assert find_agy(env={"PATH": ""}, home=tmp_path) == str(agy)
    antigravity_cli = next(c for c in accounts.CLIS if c.id == "antigravity")
    assert accounts.find(antigravity_cli, env={"PATH": ""}, home=tmp_path) == str(agy)

    # Explicit FREEFALL_AGY_BIN wins when absolute and trusted; relative is rejected.
    assert find_agy(env={"FREEFALL_AGY_BIN": "agy"}, home=tmp_path) is None
    assert find_agy(env={"FREEFALL_AGY_BIN": str(agy)}, home=tmp_path / "other") == str(agy)

    # World-writable folder is rejected.
    gemini_bin.chmod(gemini_bin.stat().st_mode | stat.S_IWOTH)
    try:
        assert find_agy(env={"PATH": ""}, home=tmp_path) is None
    finally:
        gemini_bin.chmod(0o755)


def test_prepare_workdir_writes_zero_tool_agent_and_deny_hook(tmp_path: Path):
    workdir = tmp_path / "agy-workdir"
    prepare_workdir(workdir)
    if sys.platform != "win32":
        assert (workdir.stat().st_mode & 0o777) == 0o700
    agent_md = (workdir / ".agents" / "agents" / "freefall-planner.md").read_text(encoding="utf-8")
    assert "tools: []" in agent_md
    assert "excludeDefaultComponents: true" in agent_md
    hooks = json.loads((workdir / ".agents" / "hooks.json").read_text(encoding="utf-8"))
    pre = hooks["freefall-deny-all"]["PreToolUse"][0]
    assert pre["matcher"] == "*"
    assert '"decision":"deny"' in pre["hooks"][0]["command"]


def test_stream_sends_image_sets_model_streams_chunks_and_closes_session(tmp_path: Path):
    closed_sessions: list[str] = []
    set_models: list[str] = []
    prompts: list[list[dict[str, Any]]] = []

    async def peer(t: FakeAcpTransport, msg: dict) -> None:
        method = msg.get("method")
        rid = msg.get("id")
        params = msg.get("params") or {}
        if method == "initialize":
            assert params["clientCapabilities"] == {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            }
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            assert params["mcpServers"] == []
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-1"}})
        elif method == "session/set_model":
            set_models.append(params["modelId"])
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/prompt":
            prompts.append(params["prompt"])
            for chunk in ('click 500 500\n', 'done "clicked"\n'):
                await t.inbox.put(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": "sess-1",
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": chunk},
                            },
                        },
                    }
                )
            await t.inbox.put(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"stopReason": "end_turn", "usage": {"inputTokens": 1200, "outputTokens": 18}},
                }
            )
        elif method == "session/close":
            closed_sessions.append(params["sessionId"])
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})

    async def run() -> tuple[str, AntigravityProvider]:
        provider = AntigravityProvider(
            "gemini-4-hydrogen-low",
            workdir=str(tmp_path / "workdir"),
            transport_factory=lambda argv, cwd: FakeAcpTransport(peer),
        )
        frame = Frame(jpeg=b"\xff\xd8\xff\xd9", width=100, height=100, t=1.0)
        out = []
        async for piece in provider.stream(
            [Message("system", "System rules"), Message("user", "Click the centre")],
            images=[frame],
        ):
            out.append(piece)
        return "".join(out), provider

    text, provider = asyncio.run(run())
    assert text == 'click 500 500\ndone "clicked"\n'
    assert set_models == ["gemini-4-hydrogen-low"]
    assert closed_sessions == ["sess-1"]
    assert prompts[0][0]["type"] == "image"
    assert prompts[0][0]["mimeType"] == "image/jpeg"
    assert "System rules" in prompts[0][1]["text"]
    assert "Click the centre" in prompts[0][1]["text"]
    assert provider.timing.input_tokens == 1200
    assert provider.timing.output_tokens == 18


def test_stream_fails_closed_on_tool_call_or_permission_request(tmp_path: Path):
    cancelled: list[str] = []
    permission_replies: list[dict[str, Any]] = []

    async def tool_peer(t: FakeAcpTransport, msg: dict) -> None:
        method = msg.get("method")
        rid = msg.get("id")
        if method == "initialize":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-tool"}})
        elif method == "session/set_config_option":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/prompt":
            await t.inbox.put(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": "sess-tool", "update": {"sessionUpdate": "tool_call"}},
                }
            )
        elif method == "session/cancel":
            cancelled.append((msg.get("params") or {}).get("sessionId", ""))
        elif method == "session/close":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})

    async def perm_peer(t: FakeAcpTransport, msg: dict) -> None:
        if "method" not in msg and "id" in msg:
            permission_replies.append(msg)
            return
        method = msg.get("method")
        rid = msg.get("id")
        if method == "initialize":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "sess-perm"}})
        elif method == "session/set_model":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "session/prompt":
            await t.inbox.put(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "session/request_permission",
                    "params": {"sessionId": "sess-perm"},
                }
            )
        elif method == "session/close":
            await t.inbox.put({"jsonrpc": "2.0", "id": rid, "result": {}})

    async def run_tool() -> None:
        p = AntigravityProvider(
            "low",
            workdir=str(tmp_path / "w1"),
            transport_factory=lambda argv, cwd: FakeAcpTransport(tool_peer),
        )
        async for _ in p.stream([Message("user", "try a tool")]):
            pass

    async def run_perm() -> None:
        p = AntigravityProvider(
            workdir=str(tmp_path / "w2"),
            transport_factory=lambda argv, cwd: FakeAcpTransport(perm_peer),
        )
        async for _ in p.stream([Message("user", "ask permission")]):
            pass

    with pytest.raises(ProviderError, match="tool call"):
        asyncio.run(run_tool())
    assert cancelled == ["sess-tool"]

    with pytest.raises(ProviderError, match="Freefall does not allow"):
        asyncio.run(run_perm())
    assert permission_replies[0]["result"] == {"outcome": {"outcome": "cancelled"}}


def test_doctor_antigravity_plan_check():
    cfg = Config(provider="antigravity:gemini-4-hydrogen-low")
    line, fix = antigravity_plan_check(cfg, find=lambda _: "/Users/u/.gemini/bin/agy", status=lambda _: "signed-in")
    assert "signed in; selected" in line
    assert fix is None

    line2, fix2 = antigravity_plan_check(cfg, find=lambda _: "/Users/u/.gemini/bin/agy", status=lambda _: "signed-out")
    assert "not signed in" in line2
    assert fix2 is not None and "agy login" in fix2
