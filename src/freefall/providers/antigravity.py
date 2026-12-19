"""Antigravity plan provider: plans through the user's own Antigravity CLI (`agy`).

`antigravity:` (alias `agy:`) runs the Antigravity CLI the user already
installed and signed in with (`agy login`), using its built-in Agent Client
Protocol server (`agy acp`) over stdio (JSON-RPC 2.0, one JSON object per
line). People with a Google AI plan (Free, Plus, Pro, Ultra, Gemini Team
plans, Workspace Pay-As-You-Go, or Gemini Enterprise) can run Freefall with
full screenshot vision and no API key.

What Freefall does and does not do here:

- It finds `agy` in the usual install folders (including `~/.gemini/bin`),
  then absolute PATH folders (never empty, relative or current-folder entries),
  or takes an absolute `agy_bin` / FREEFALL_AGY_BIN. The file and its folder
  must be owned by root or the user and not writable by others. It never
  installs or downloads `agy`, and every command runs with that one path and a
  trimmed environment (no API keys).
- It never reads, copies or opens `agy`'s credential files or keyring items.
  `agy` manages its own sign-in; sign-in checks run only `agy login --status`,
  whose exit status is classified and whose output is discarded.
- `agy acp` runs locked down as a pure text-and-vision planner:
  1. It starts with `--include-default-customizations=false` and `--agent
     freefall-planner` inside a private `0700` workdir whose custom agent sets
     `tools: []`, `excludeDefaultComponents: true`, and
     `commandExecutionPolicy: "off"`, omitting all built-in tools and global
     skills/MCPs/rules.
  2. `.agents/hooks.json` in that workdir defines a `PreToolUse` hook matching
     `*` that returns `{"decision": "deny"}`.
  3. ACP `initialize` advertises no filesystem or terminal client capabilities,
     and `session/new` passes `mcpServers: []`.
  4. Fail closed: if `agy` emits any `tool_call` update or permission request,
     the turn is cancelled immediately and raises `ProviderError`.
- Each `stream()` call creates one ephemeral ACP session, sends the system
  instructions, task context and JPEG screenshot frame(s), streams plain-text
  Freefall command lines through the normal `LineParser` and safety gate, and
  closes the ACP session when finished.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from .. import __version__
from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import (
     _LIVE_PIDS,
    Transport,
    _candidate_dirs,
    _path_dirs,
    _safe_owner,
    child_env,
    ownership_issue,
    trusted_executable,
)

DEFAULT_MODEL = "gemini-4-hydrogen-low"
THOUGHT_LEVELS = ("low", "medium", "high", "xhigh")
FAMILY_ALIASES: dict[str, str] = {
    "hydrogen": "gemini-4-hydrogen-low",
    "gemini-4-hydrogen": "gemini-4-hydrogen-low",
    "helium": "gemini-helium-low",
    "gemini-helium": "gemini-helium-low",
    "carbon": "gemini-4-carbon-low",
    "gemini-4-carbon": "gemini-4-carbon-low",
    "neon": "gemini-4-neon-low",
    "gemini-4-neon": "gemini-4-neon-low",
    "claude-sonnet-5-5": "claude-sonnet-5-5-low",
    "claude-opus-5-5": "claude-opus-5-5-low",
    "orchestrator": "gemini-pro-orchestrator",
    "orchestrator-neon": "gemini-pro-orchestrator-neon",
}
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

SIGN_IN_HINT = "Run `~/.gemini/bin/agy login` (or `agy login`) in Terminal and sign in with your Google account."
INSTALL_HINT = (
    "Freefall could not find a trusted Antigravity CLI (`agy`). Install Antigravity CLI "
    "(see antigravity.google/docs/getting-started), run `agy login`, or set agy_bin / FREEFALL_AGY_BIN "
    "to its absolute path."
)

PLANNER_AGENT_NAME = "freefall-planner"
PLANNER_AGENT_MD = """---
name: freefall-planner
description: Pure text and vision planner for Freefall with no tools.
tools: []
excludeDefaultComponents: true
mainAgent: true
subagent: false
commandExecutionPolicy: "off"
---
You are the planner inside Freefall, an app that controls this computer. You have no tools: no shell, no files, no web, no MCP. Follow the instructions in the prompt and reply only with Freefall command lines as plain text.
"""

DENY_ALL_HOOKS: dict[str, Any] = {
    "freefall-deny-all": {
        "PreToolUse": [
            {
                "matcher": "*",
                "hooks": [
                    {
                        "type": "command",
                        "command": 'printf \'{"decision":"deny","reason":"Freefall planner allows no tools"}\\n\'',
                        "timeout": 5,
                    }
                ],
            }
        ]
    }
}

PREAMBLE = (
    "You are the planner inside Freefall, an app that controls this computer. Do not call or ask for any tool: "
    "no shell, no files, no browser, no web, no MCP. Reply only with Freefall command lines as plain text, "
    "following the instructions below.\n\n"
)

_AUTH_ERR = re.compile(r"not logged in|unauthenticated|sign[ -]?in|login required|unauthorized|auth", re.I)
_MODEL_ERR = re.compile(r"model.*not (?:found|available|supported)|upgrade|plan does not include|invalid model", re.I)
_DONE = object()


def find_agy(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to a trusted `agy` executable, or None. Looks only; never installs."""
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "agy_bin", "") or env.get("FREEFALL_AGY_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = trusted_executable(os.path.join(folder, "agy"))
        if found:
            return found
    return None


def login_status(agy_bin: str, timeout: float = 5.0) -> str:
    """'signed-in', 'signed-out', or 'timed-out'. Runs `agy login --status`
    with a trimmed environment and discards stdout/stderr."""
    from .. import accounts

    home = Path.home()
    res = accounts.run_status([agy_bin, "login", "--status"], child_env(agy_bin, home=home), str(home), timeout)
    if res is None:
        return "timed-out"
    code, _ = res
    return "signed-in" if code == 0 else "signed-out"


def resolve_target(raw: str) -> tuple[str | None, str | None, str]:
    """Parse the `<model>` part of `antigravity:<model>` / `agy:<model>`.

    Returns `(model_id, thought_level, display_name)`:
    - `""` or `"default"` -> `(DEFAULT_MODEL, None, DEFAULT_MODEL)`
    - `"low" | "medium" | "high" | "xhigh"` -> `(None, level, level)`
    - family shorthand (`"carbon"`, `"gemini-4-neon"`, ...) -> `(mapped_id, None, mapped_id)`
    - explicit model id (`"gemini-4-carbon-medium"`, ...) -> `(model_id, None, model_id)`
    """
    spec = raw.strip().lower()
    if not spec or spec == "default":
        return DEFAULT_MODEL, None, DEFAULT_MODEL
    if spec in THOUGHT_LEVELS:
        return None, spec, spec
    if spec in FAMILY_ALIASES:
        mapped = FAMILY_ALIASES[spec]
        return mapped, None, mapped
    if not _MODEL_ID_RE.match(spec):
        raise ValueError(
            f"invalid Antigravity model or thinking level {raw!r}; expected e.g. {DEFAULT_MODEL}, "
            f"gemini-4-carbon-medium, gemini-4-neon-high, or {', '.join(THOUGHT_LEVELS)}"
        )
    return spec, None, spec


def agy_error(prefix: str, err: Any, model: str | None) -> str:
    """Format an ACP JSON-RPC error in plain words with actionable guidance."""
    raw = str((err.get("message") if isinstance(err, dict) else err) or "unknown")
    data = err.get("data") if isinstance(err, dict) else None
    if isinstance(data, str) and data.strip() and data.strip() not in raw:
        raw = f"{raw} ({data.strip()})"
    elif isinstance(data, dict):
        detail = data.get("details") or data.get("message")
        if isinstance(detail, str) and detail.strip() and detail.strip() not in raw:
            raw = f"{raw} ({detail.strip()})"
    out = f"{prefix}: {raw[:320]}"
    if _AUTH_ERR.search(raw):
        out += f" {SIGN_IN_HINT}"
    elif _MODEL_ERR.search(raw):
        asked = f' "{model}"' if model else ""
        out += (
            f" Your current Antigravity plan may not include{asked}. "
            f'Try "{DEFAULT_MODEL}" (available on all plans) or run `agy models` to see available models.'
        )
    return out


def prepare_workdir(workdir: Path) -> None:
    """Create the private `0700` planner workspace and rewrite its zero-tool
    custom agent and deny-all `PreToolUse` hook before launch."""
    workdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "chmod"):
        try:
            os.chmod(workdir, 0o700)
        except OSError:
            pass
    agents_dir = workdir / ".agents" / "agents"
    agents_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (agents_dir / f"{PLANNER_AGENT_NAME}.md").write_text(PLANNER_AGENT_MD, encoding="utf-8")
    (workdir / ".agents" / "hooks.json").write_text(json.dumps(DENY_ALL_HOOKS, indent=2) + "\n", encoding="utf-8")


def launch_argv(agy_bin: str) -> list[str]:
    return [
        agy_bin,
        "acp",
        "--include-default-customizations=false",
        "--agent",
        PLANNER_AGENT_NAME,
    ]


def build_prompt(messages: list[Message], images: Sequence[Frame]) -> list[dict[str, Any]]:
    """Build ACP prompt content blocks (JPEG/PNG frames first, then instructions & turn text)."""
    blocks: list[dict[str, Any]] = [
        {"type": "image", "mimeType": frame.mime, "data": frame.b64()} for frame in images
    ]
    parts: list[str] = [PREAMBLE]
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content.strip())
    if system:
        parts.append(system + "\n\n")
    convo = [m for m in messages if m.role != "system" and m.content.strip()]
    if len(convo) == 1 and convo[0].role == "user":
        parts.append(convo[0].content)
    else:
        for m in convo:
            tag = "Assistant" if m.role == "assistant" else "User"
            parts.append(f"{tag}:\n{m.content}\n\n")
    blocks.append({"type": "text", "text": "".join(parts).strip()})
    return blocks


class AcpProcessTransport(Transport):
    """Runs `agy acp` as a child process and speaks JSON-RPC 2.0 on its stdio."""

    def __init__(self, argv: list[str], cwd: str | None = None, env: dict[str, str] | None = None):
        self.argv, self.cwd = argv, cwd
        self.env = child_env(argv[0]) if env is None else env
        self.proc: asyncio.subprocess.Process | None = None
        self._err: deque[str] = deque(maxlen=20)
        self._err_task: asyncio.Task | None = None

    async def start(self) -> None:
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=32 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Antigravity CLI ({exc.strerror or exc})") from exc
        _LIVE_PIDS.add(self.proc.pid)
        self._err_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        while line := await self.proc.stderr.readline():
            self._err.append(line.decode("utf-8", "replace").rstrip())

    def stderr_tail(self) -> str:
        return " | ".join(list(self._err)[-3:])[-400:]

    async def send(self, msg: dict) -> None:
        if not self.proc or not self.proc.stdin or self.proc.stdin.is_closing():
            raise ProviderError("the Antigravity CLI is not running")
        payload = {"jsonrpc": "2.0", **msg}
        self.proc.stdin.write((json.dumps(payload, separators=(",", ":")) + "\n").encode())
        try:
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("the Antigravity CLI closed its input") from exc

    async def recv(self) -> dict | None:
        assert self.proc and self.proc.stdout
        while True:
            try:
                line = await self.proc.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError):
                continue
            if not line:
                return None
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    async def close(self) -> None:
        p = self.proc
        if p is None:
            return
        if p.returncode is None:
            try:
                if p.stdin and not p.stdin.is_closing():
                    p.stdin.close()
                async with asyncio.timeout(2):
                    await p.wait()
            except (TimeoutError, ProcessLookupError, OSError):
                try:
                    p.kill()
                    await p.wait()
                except ProcessLookupError:
                    pass
        _LIVE_PIDS.discard(p.pid)
        if self._err_task:
            self._err_task.cancel()


class AcpClient:
    """JSON-RPC 2.0 client for `agy acp`. Routes session updates and requests to the session's queue."""

    def __init__(self, transport: Transport):
        self.t = transport
        self._next = 0
        self._pending: dict[Any, asyncio.Future] = {}
        self._sessions: dict[str, asyncio.Queue] = {}
        self._reader: asyncio.Task | None = None
        self.closed = False
        self.capabilities: dict[str, Any] = {}
        self.loop = asyncio.get_running_loop()

    async def start(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())
        res = await self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientInfo": {"name": "freefall", "title": "Freefall", "version": __version__},
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
            },
            timeout=30,
        )
        if isinstance(res, dict):
            self.capabilities = res.get("agentCapabilities") or {}

    async def _read_loop(self) -> None:
        try:
            while (msg := await self.t.recv()) is not None:
                if "method" in msg:
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    sid = params.get("sessionId")
                    q = self._sessions.get(sid) if isinstance(sid, str) and sid else None
                    if q is not None:
                        q.put_nowait(msg)
                    elif "id" in msg:
                        await self._refuse(msg)
                elif "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
        except ProviderError:
            pass
        finally:
            self.closed = True
            tail = self.t.stderr_tail() if hasattr(self.t, "stderr_tail") else ""
            gone = ProviderError("the Antigravity CLI stopped" + (f": {tail}" if tail else ""))
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(gone)
            self._pending.clear()
            for q in self._sessions.values():
                q.put_nowait(None)

    async def _refuse(self, msg: dict) -> None:
        if msg.get("method") == "session/request_permission":
            await self.reply(msg, result={"outcome": {"outcome": "cancelled"}})
        else:
            await self.reply(msg, error={"code": -32601, "message": "not supported by Freefall"})

    async def request(self, method: str, params: dict, timeout: float = 60, *, model: str | None = None) -> Any:
        if self.closed:
            raise ProviderError("the Antigravity CLI is not running")
        self._next += 1
        rid = self._next
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self.t.send({"id": rid, "method": method, "params": params})
        try:
            async with asyncio.timeout(timeout):
                msg = await fut
        except TimeoutError as exc:
            self._pending.pop(rid, None)
            raise ProviderError(f"the Antigravity CLI did not answer {method} in {timeout:.0f} s") from exc
        if "error" in msg:
            err = msg["error"] if isinstance(msg["error"], dict) else {"message": str(msg["error"])}
            raise ProviderError(agy_error(f"Antigravity {method} failed", err, model))
        return msg.get("result")

    async def notify(self, method: str, params: dict) -> None:
        if self.closed:
            return
        try:
            await self.t.send({"method": method, "params": params})
        except ProviderError:
            pass

    async def reply(self, request: dict, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"id": request["id"]}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            await self.t.send(body)
        except ProviderError:
            pass

    def subscribe(self, session_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._sessions[session_id] = q
        if self.closed:
            q.put_nowait(None)
        return q

    def unsubscribe(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    async def close(self) -> None:
        self.closed = True
        await self.t.close()
        if self._reader:
            self._reader.cancel()


_CLIENTS: dict[tuple[str, ...], AcpClient] = {}
_CLIENT_LOCKS: dict[tuple[str, ...], asyncio.Lock] = {}


async def shared_client(
    argv: list[str],
    workdir: str | None,
    factory: Callable[[list[str], str | None], Transport] | None = None,
) -> AcpClient:
    """Return a warm `AcpClient` for `(argv, workdir)` on the active event loop."""
    loop = asyncio.get_running_loop()
    key = (*argv, workdir or "", str(id(loop)))
    existing = _CLIENTS.get(key)
    if existing and not existing.closed and existing.loop is loop:
        return existing
    lock = _CLIENT_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _CLIENT_LOCKS[key] = lock
    async with lock:
        existing = _CLIENTS.get(key)
        if existing and not existing.closed and existing.loop is loop:
            return existing
        make = factory or (lambda a, c: AcpProcessTransport(a, cwd=c))
        transport = make(argv, workdir)
        await transport.start()
        client = AcpClient(transport)
        try:
            await client.start()
        except BaseException:
            await client.close()
            raise
        _CLIENTS[key] = client
        return client


async def close_shared_clients() -> None:
    clients = list(_CLIENTS.values())
    _CLIENTS.clear()
    _CLIENT_LOCKS.clear()
    for c in clients:
        await c.close()


class AntigravityProvider:
    """Plans with the user's Antigravity subscription through their own `agy acp` CLI."""

    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        model: str = "",
        *,
        vendor: str = "antigravity",
        agy_bin: str | None = None,
        workdir: str | None = None,
        transport_factory: Callable[[list[str], str | None], Transport] | None = None,
        status_check: Callable[[str], str] | None = None,
        turn_timeout_s: float = 90.0,
    ):
        self.model_id, self.thought_level, display = resolve_target(model)
        self.vendor = vendor
        self.name = f"{vendor}:{display}"
        # Claude models use pixel coordinates; Gemini models output 0-1000 normalized coordinates.
        self.coordinate_space = "pixels" if (self.model_id or "").startswith("claude-") else "norm1000"
        self.agy_bin = agy_bin
        self.workdir = workdir
        self._factory = transport_factory
        self._status_check = status_check
        self._checked_login = False
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    async def _client(self) -> AcpClient:
        if not self.agy_bin and self._factory is None:
            if issue := ownership_issue():
                raise ProviderError(issue)
            raise ProviderError(INSTALL_HINT)
        if self.agy_bin and self._factory is None and not self._checked_login:
            check = self._status_check or login_status
            state = await asyncio.to_thread(check, self.agy_bin)
            if state == "signed-out":
                raise ProviderError(f"the Antigravity CLI is not signed in. {SIGN_IN_HINT}")
            if state == "signed-in":
                self._checked_login = True
        if self.workdir:
            prepare_workdir(Path(self.workdir))
        argv = launch_argv(self.agy_bin or "agy")
        return await shared_client(argv, self.workdir, self._factory)

    async def warm(self) -> None:
        """Start `agy acp` ahead of the first request without sending any screen frames."""
        await self._client()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        client = await self._client()
        cwd = self.workdir or str(Path.home())
        session = await client.request(
            "session/new",
            {"cwd": cwd, "mcpServers": []},
            timeout=30,
            model=self.model_id,
        )
        sid = str((session or {}).get("sessionId") or "")
        if not sid:
            raise ProviderError("Antigravity session/new returned no session id")

        queue = client.subscribe(sid)
        finished = False
        prompt_task: asyncio.Task | None = None
        try:
            if self.model_id is not None:
                await client.request(
                    "session/set_model",
                    {"sessionId": sid, "modelId": self.model_id},
                    timeout=15,
                    model=self.model_id,
                )
            elif self.thought_level is not None:
                await client.request(
                    "session/set_config_option",
                    {"sessionId": sid, "configId": "thought_level", "value": self.thought_level},
                    timeout=15,
                )

            prompt_task = asyncio.create_task(
                client.request(
                    "session/prompt",
                    {"sessionId": sid, "prompt": build_prompt(messages, images)},
                    timeout=self.turn_timeout_s,
                    model=self.model_id,
                )
            )
            prompt_task.add_done_callback(lambda _: queue.put_nowait(_DONE))
            self.timing.mark_headers()

            async with asyncio.timeout(self.turn_timeout_s + 5):
                while True:
                    msg = await queue.get()
                    if msg is _DONE:
                        result = prompt_task.result()
                        finished = True
                        usage = (result or {}).get("usage") or {}
                        if isinstance(usage, dict):
                            self.timing.input_tokens = usage.get("inputTokens", self.timing.input_tokens)
                            self.timing.output_tokens = usage.get("outputTokens", self.timing.output_tokens)
                        stop_reason = (result or {}).get("stopReason") if isinstance(result, dict) else None
                        if stop_reason not in (None, "end_turn", "max_tokens"):
                            raise ProviderError(f"Antigravity ended the turn early ({stop_reason})")
                        break
                    if msg is None:
                        tail = client.t.stderr_tail() if hasattr(client.t, "stderr_tail") else ""
                        raise ProviderError("the Antigravity CLI stopped mid-turn" + (f": {tail}" if tail else ""))
                    if "id" in msg:
                        method = msg.get("method") or "a permission"
                        await client._refuse(msg)
                        raise ProviderError(
                            f"Antigravity asked for {method}, which Freefall does not allow; the step was stopped"
                        )
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    update = params.get("update") if isinstance(params.get("update"), dict) else {}
                    kind = update.get("sessionUpdate")
                    if kind in ("tool_call", "tool_call_update"):
                        raise ProviderError(
                            "Antigravity started a tool call, which Freefall does not allow; the step was stopped"
                        )
                    if kind == "agent_message_chunk":
                        content = update.get("content") if isinstance(update.get("content"), dict) else {}
                        text = content.get("text") if content.get("type") == "text" else None
                        if isinstance(text, str) and text:
                            self.timing.mark_token()
                            yield text
        except TimeoutError as exc:
            raise ProviderError(f"the Antigravity turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            client.unsubscribe(sid)
            if prompt_task is not None and not prompt_task.done():
                prompt_task.cancel()
            if not finished and not client.closed:
                await client.notify("session/cancel", {"sessionId": sid})
            if not client.closed:
                try:
                    await client.request("session/close", {"sessionId": sid}, timeout=3)
                except ProviderError:
                    pass
            if prompt_task is not None:
                try:
                    await prompt_task
                except ( BaseException, asyncio.CancelledError ):
                    pass
            self.timing.mark_done()


def create(model: str, config: Any, *, vendor: str = "antigravity") -> AntigravityProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return AntigravityProvider(
        model,
        vendor=vendor,
        agy_bin=find_agy(config),
        workdir=str(data_dir / "antigravity-workdir"),
    )
