"""Tests for the v0.2 VibeAdapter (Mistral Vibe CLI).

Covers: _build_command (new/resumed session, auto-approve, cli_args validation),
stream-line and invoke-output parsing, invoke (subprocess mock) with session
persistence and stale-session retry, stream(), metadata, loader integration,
and flat import.
"""

import asyncio
import json
import os
import stat
import sys

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from a2a_adapter.integrations.vibe import VibeAdapter
from a2a_adapter.base_adapter import CommandResult
from a2a_adapter.loader import load_adapter


# ──── Helpers ────


def _make_context(task_id: str = "task-1"):
    """Create a mock RequestContext with a task_id attribute."""
    ctx = MagicMock()
    ctx.task_id = task_id
    return ctx


def _message_entry(text: str, role: str = "assistant") -> dict:
    """One completed history entry as the current CLI emits it."""
    return {
        "type": "message",
        "role": role,
        "content": [{"type": "text", "text": text}],
        "generationStatus": "completed",
    }


def _bare_message(text: str) -> dict:
    """A bare message object, as older Vibe releases print them."""
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _error_entry(message: str) -> dict:
    return {"type": "error", "message": message}


def _stdout(*events: object) -> str:
    return "\n".join(json.dumps(e) for e in events) + "\n"


class AsyncLineIterator:
    """Simulates proc.stdout; each readline() yields to the loop."""

    def __init__(self, lines: list[bytes]):
        self._lines = list(lines)

    async def readline(self) -> bytes:
        await asyncio.sleep(0)
        return self._lines.pop(0) if self._lines else b""


class AsyncChunkReader:
    """Simulates proc.stderr: returns its data once, then EOF."""

    def __init__(self, data: bytes = b""):
        self._data = data

    async def read(self, n: int = -1) -> bytes:
        data, self._data = self._data, b""
        return data


def _stdin_stub() -> MagicMock:
    """Simulates proc.stdin (asyncio StreamWriter): write()/close() are sync, drain() is async."""
    stdin = MagicMock()
    stdin.drain = AsyncMock()
    return stdin


def _invoke_proc(stdout: str, stderr: str = "", returncode: int = 0) -> AsyncMock:
    proc = AsyncMock()
    proc.communicate = AsyncMock(return_value=(stdout.encode(), stderr.encode()))
    proc.returncode = returncode
    proc.pid = 4242
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    proc.stdin = _stdin_stub()
    return proc


def _stream_proc(events: list[dict], stderr: bytes = b"", returncode: int = 0) -> AsyncMock:
    proc = AsyncMock()
    proc.returncode = returncode
    proc.pid = 4343
    proc.stdout = AsyncLineIterator([(json.dumps(e) + "\n").encode() for e in events])
    proc.stderr = AsyncChunkReader(stderr)
    proc.kill = MagicMock()
    proc.wait = AsyncMock()
    proc.stdin = _stdin_stub()
    return proc


# ──── Fixtures ────


@pytest.fixture
def adapter(tmp_path):
    """Create a VibeAdapter with a tmp_path working directory."""
    return VibeAdapter(
        working_dir=str(tmp_path),
        session_store_path=str(tmp_path / "sessions.json"),
    )


# ──── Test: _build_command ────


class TestBuildCommand:
    def test_first_invocation_starts_a_session(self, adapter):
        """First run: vibe -p --output streaming --session-id <uuid>, prompt on stdin."""
        cmd = adapter._build_command("hello world", "_default")
        assert isinstance(cmd, CommandResult)
        assert cmd.args[0] == "vibe"
        assert "-p" in cmd.args
        assert cmd.args[cmd.args.index("--output") + 1] == "streaming"
        session_index = cmd.args.index("--session-id")
        assert cmd.args[session_index + 1]  # a generated UUID
        assert "--resume" not in cmd.args
        assert "--auto-approve" not in cmd.args
        assert cmd.stdin == "hello world"
        assert cmd.used_resume is False

    def test_resume_with_session_id(self, adapter):
        adapter._sessions["ctx-1"] = "session-xyz"
        cmd = adapter._build_command("continue", "ctx-1")
        assert cmd.args[cmd.args.index("--resume") + 1] == "session-xyz"
        assert "--session-id" not in cmd.args
        assert cmd.stdin == "continue"
        assert cmd.used_resume is True

    def test_custom_vibe_path_and_cli_args(self, tmp_path):
        adapter = VibeAdapter(
            working_dir=str(tmp_path),
            vibe_path="/opt/vibe",
            cli_args=["--model", "mistral-large-4"],
            session_store_path=str(tmp_path / "s.json"),
        )
        cmd = adapter._build_command("hi", "ctx")
        assert cmd.args[0] == "/opt/vibe"
        assert cmd.args[1:3] == ["--model", "mistral-large-4"]

    def test_cli_args_must_be_a_sequence(self, tmp_path):
        with pytest.raises(TypeError):
            VibeAdapter(working_dir=str(tmp_path), cli_args="--model x")

    def test_cli_args_must_not_contain_separator(self, tmp_path):
        with pytest.raises(ValueError, match="--"):
            VibeAdapter(working_dir=str(tmp_path), cli_args=["--model", "x", "--"])

    @pytest.mark.parametrize(
        "managed", ["-p", "--prompt", "--output", "--resume", "--session-id", "-c"]
    )
    def test_cli_args_reject_managed_options(self, tmp_path, managed):
        with pytest.raises(ValueError, match="managed"):
            VibeAdapter(working_dir=str(tmp_path), cli_args=[managed])

    def test_auto_approve_flag(self, tmp_path):
        adapter = VibeAdapter(
            working_dir=str(tmp_path),
            auto_approve=True,
            session_store_path=str(tmp_path / "s.json"),
        )
        assert "--auto-approve" in adapter._build_command("hi", "ctx").args

    def test_auto_approve_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("A2A_VIBE_AUTO_APPROVE", "1")
        adapter = VibeAdapter(
            working_dir=str(tmp_path), session_store_path=str(tmp_path / "s.json")
        )
        assert adapter.auto_approve is True
        assert "--auto-approve" in adapter._build_command("hi", "ctx").args

    def test_auto_approve_off_by_default(self, tmp_path, monkeypatch):
        monkeypatch.delenv("A2A_VIBE_AUTO_APPROVE", raising=False)
        adapter = VibeAdapter(
            working_dir=str(tmp_path), session_store_path=str(tmp_path / "s.json")
        )
        assert adapter.auto_approve is False
        assert "--auto-approve" not in adapter._build_command("hi", "ctx").args


# ──── Test: output parsing ────


class TestParsing:
    def test_assistant_message_entry(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_message_entry("hello there")))
        assert event is not None
        assert event.text == "hello there"
        assert event.new_message is True
        assert event.error is None

    def test_bare_message_object(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_bare_message("bare")))
        assert event is not None and event.text == "bare"

    def test_multiple_text_blocks_joined(self, adapter):
        entry = _message_entry("x")
        entry["content"] = [
            {"type": "text", "text": "one"},
            {"type": "image", "attachment": {}},
            {"type": "text", "text": "two"},
        ]
        event = adapter._handle_stream_line(json.dumps(entry))
        assert event.text == "one\n\ntwo"

    def test_string_content(self, adapter):
        event = adapter._handle_stream_line(json.dumps({"role": "assistant", "content": "plain"}))
        assert event.text == "plain"

    def test_non_assistant_entries_ignored(self, adapter):
        assert adapter._handle_stream_line(json.dumps(_message_entry("hi", role="user"))) is None
        assert adapter._handle_stream_line(json.dumps({"type": "effect", "state": {}})) is None

    def test_discarded_draft_ignored(self, adapter):
        entry = _message_entry("draft")
        entry["outcome"] = {"type": "discarded", "cause": "hook"}
        assert adapter._handle_stream_line(json.dumps(entry)) is None

    def test_error_entry(self, adapter):
        event = adapter._handle_stream_line(json.dumps(_error_entry("boom")))
        assert event is not None
        assert event.error == "Vibe error: boom"
        assert event.text is None

    def test_non_json_line_skipped(self, adapter):
        assert adapter._handle_stream_line("not json") is None
        assert adapter._handle_stream_line("[1, 2]") is None

    def test_parse_invoke_output_joins_messages(self, adapter):
        stdout = _stdout(_message_entry("first"), _message_entry("second"), {"type": "effect"})
        result = adapter._parse_invoke_output(stdout, "ctx")
        assert result.text == "first\n\nsecond"

    def test_parse_invoke_output_error_raises(self, adapter):
        with pytest.raises(RuntimeError, match="Vibe error: turn failed"):
            adapter._parse_invoke_output(_stdout(_error_entry("turn failed")), "ctx")

    def test_parse_invoke_output_empty_raises(self, adapter):
        with pytest.raises(RuntimeError, match="no visible output"):
            adapter._parse_invoke_output(_stdout({"type": "effect"}), "ctx")

    def test_extract_error(self, adapter):
        assert adapter._extract_error(_stdout(_error_entry("kaput"))) == "kaput"
        assert adapter._extract_error(_stdout(_message_entry("fine"))) is None

    def test_stale_session_error_patterns(self, adapter):
        assert adapter._is_stale_session_error("", "error: no session found with id abc") is True
        assert adapter._is_stale_session_error("", "Unknown session id: abc") is True
        assert (
            adapter._is_stale_session_error(_stdout(_error_entry("session not found")), "") is True
        )
        assert adapter._is_stale_session_error("", "some other failure") is False
        # The transcript alone must not trigger a stale retry.
        assert (
            adapter._is_stale_session_error(_stdout(_message_entry("no session found")), "")
            is False
        )


# ──── Test: invoke() with mock subprocess ────


class TestInvoke:
    @pytest.mark.asyncio
    async def test_invoke_success_stores_generated_session(self, adapter):
        proc = _invoke_proc(_stdout(_message_entry("Vibe says hello")))
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            result = await adapter.invoke(
                "say hello", context_id="ctx-1", context=_make_context("task-1")
            )
        assert result == "Vibe says hello"
        # The adapter-chosen session id is stored for the next resume, and the
        # prompt went through stdin.
        assert adapter._sessions["ctx-1"]
        assert proc.communicate.await_args.kwargs["input"] == b"say hello"

    @pytest.mark.asyncio
    async def test_invoke_resumes_stored_session(self, adapter):
        adapter._sessions["ctx-1"] = "session-abc"
        proc = _invoke_proc(_stdout(_message_entry("again")))
        captured = {}

        async def spawn(*args, **kwargs):
            captured["args"] = args
            return proc

        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=spawn):
            result = await adapter.invoke("again", context_id="ctx-1", context=_make_context())
        assert result == "again"
        args = captured["args"]
        assert args[args.index("--resume") + 1] == "session-abc"
        assert "--session-id" not in args

    @pytest.mark.asyncio
    async def test_invoke_error_exit(self, adapter):
        # Runs with a custom build_command report the generic attachment-processing
        # failure; the exit code and stderr are logged server-side.
        proc = _invoke_proc("", stderr="usage error", returncode=1)
        with (
            patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc),
            pytest.raises(RuntimeError, match="Command failed"),
        ):
            await adapter.invoke("hi", context_id="ctx-1", context=_make_context())

    @pytest.mark.asyncio
    async def test_invoke_empty_output_fails(self, adapter):
        proc = _invoke_proc("")
        with (
            patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc),
            pytest.raises(RuntimeError, match="empty output"),
        ):
            await adapter.invoke("hi", context_id="ctx-1", context=_make_context())

    @pytest.mark.asyncio
    async def test_invoke_binary_not_found(self, adapter):
        with (
            patch(
                "a2a_adapter.base_adapter.create_subprocess_exec",
                side_effect=FileNotFoundError,
            ),
            pytest.raises(FileNotFoundError, match="Vibe binary not found"),
        ):
            await adapter.invoke("hi", context_id="ctx-1", context=_make_context())

    @pytest.mark.asyncio
    async def test_stale_session_retry_without_resume(self, adapter):
        """A resumed run that fails with no output retries once under a fresh session id."""
        adapter._sessions["ctx"] = "gone-session"
        procs = []

        async def spawn(*args, **kwargs):
            proc = AsyncMock()
            proc.pid = len(procs) + 1
            proc.kill = MagicMock()
            proc.wait = AsyncMock()
            if procs:
                proc.communicate = AsyncMock(
                    return_value=(_stdout(_message_entry("retried")).encode(), b"")
                )
                proc.returncode = 0
            else:
                proc.communicate = AsyncMock(return_value=(b"", b""))
                proc.returncode = 1
            proc.spawn_args = args
            procs.append(proc)
            return proc

        with patch("a2a_adapter.base_adapter.create_subprocess_exec", side_effect=spawn):
            result = await adapter.invoke("--help", context_id="ctx", context=_make_context())

        assert result == "retried"
        assert len(procs) == 2
        assert procs[0].spawn_args[procs[0].spawn_args.index("--resume") + 1] == "gone-session"
        assert "--resume" not in procs[1].spawn_args
        assert "--session-id" in procs[1].spawn_args
        # The prompt still goes through stdin on both attempts.
        for proc in procs:
            proc.communicate.assert_awaited_once_with(input=b"--help")
        # The retried run's fresh session replaces the stale one.
        assert adapter._sessions["ctx"] != "gone-session"


# ──── Test: stream() ────


class TestStream:
    @pytest.mark.asyncio
    async def test_stream_yields_assistant_text(self, adapter):
        proc = _stream_proc([_message_entry("part one"), _message_entry("part two")])
        with patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc):
            chunks = [
                chunk
                async for chunk in adapter.stream("hi", context_id="ctx-1", context=_make_context())
            ]
        assert chunks == ["part one", "\n\npart two"]
        assert adapter._sessions["ctx-1"]

    @pytest.mark.asyncio
    async def test_stream_error_line_fails(self, adapter):
        proc = _stream_proc([_error_entry("turn failed")])
        with (
            patch("a2a_adapter.base_adapter.create_subprocess_exec", return_value=proc),
            pytest.raises(RuntimeError, match="Vibe error: turn failed"),
        ):
            async for _ in adapter.stream("hi", context_id="ctx-1", context=_make_context()):
                pass

    def test_supports_streaming_returns_true(self, adapter):
        assert adapter.supports_streaming() is True

    def test_metadata(self, adapter):
        meta = adapter.get_metadata()
        assert meta.streaming is True
        assert meta.name == "Mistral Vibe"
        assert meta.input_modes == ["text"]


# ──── Test: prompt can never be parsed as CLI arguments ────

_STUB_VIBE = """#!{python}
# Mimics how Vibe's parser treats argv: the prompt arrives on stdin with bare -p.
import json, os, sys

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "argv.jsonl"), "a") as log:
    log.write(json.dumps(sys.argv) + "\\n")

if "-p" in sys.argv or "--prompt" in sys.argv:
    prompt = sys.stdin.buffer.read().decode("utf-8")
    if not prompt:
        print("No prompt provided via stdin", file=sys.stderr)
        sys.exit(1)
else:
    print("error: -p required", file=sys.stderr)
    sys.exit(2)

print(json.dumps({{"type": "message", "role": "assistant",
                  "content": [{{"type": "text", "text": prompt}}],
                  "generationStatus": "completed"}}))
"""


@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX shebang script")
class TestPromptNeverParsedAsArgs:
    @pytest.fixture
    def stub_adapter(self, tmp_path):
        stub = tmp_path / "vibe"
        stub.write_text(_STUB_VIBE.format(python=sys.executable))
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        return VibeAdapter(
            working_dir=str(tmp_path),
            vibe_path=str(stub),
            session_store_path=str(tmp_path / "s.json"),
        )

    @staticmethod
    def _recorded_argv(adapter):
        log = os.path.join(os.path.dirname(adapter.vibe_path), "argv.jsonl")
        with open(log) as f:
            return [json.loads(line) for line in f]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "prompt",
        ["--help", "--output", "--resume", "-c", "--", "help", "resume"],
    )
    async def test_prompt_reaches_vibe_verbatim(self, stub_adapter, prompt):
        result = await stub_adapter.invoke(prompt, context_id="ctx")
        assert result == prompt

    @pytest.mark.asyncio
    async def test_prompt_never_appears_in_argv(self, stub_adapter):
        sentinel = "sentinel-3f9a1c prompt text"
        assert await stub_adapter.invoke(sentinel, context_id="ctx") == sentinel
        recorded = self._recorded_argv(stub_adapter)
        assert len(recorded) == 1
        assert not any("sentinel-3f9a1c" in element for element in recorded[0])
        assert "-p" in recorded[0]

    @pytest.mark.asyncio
    async def test_large_and_multiline_prompts_arrive_intact(self, stub_adapter):
        prompt = "x" * (2 * 1024 * 1024) + "\nline two\n\u4f60\u597d \u00e9"
        assert await stub_adapter.invoke(prompt, context_id="ctx") == prompt


# ──── Test: loader and flat imports ────


class TestLoader:
    def test_load_adapter_by_name(self, tmp_path):
        adapter = load_adapter({"adapter": "vibe", "working_dir": str(tmp_path)})
        assert isinstance(adapter, VibeAdapter)

    def test_flat_import(self):
        import a2a_adapter

        assert a2a_adapter.VibeAdapter is VibeAdapter

    def test_integrations_import(self):
        from a2a_adapter.integrations import VibeAdapter as FromIntegrations

        assert FromIntegrations is VibeAdapter
