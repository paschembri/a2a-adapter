"""
Mistral Vibe CLI adapter for A2A Protocol.

Wraps the ``vibe`` CLI in programmatic (headless) mode as one subprocess per
message via BaseA2AAdapter's built-in subprocess infrastructure. Each run is
``vibe -p --output streaming`` with the prompt on stdin; the newline-delimited
JSON messages it prints are parsed line by line. Sessions are self-managed: a new
conversation starts under a caller-chosen ``--session-id`` UUID and later
messages resume it with ``--resume``, so the adapter always knows the session
id without parsing an export file.
"""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from ..base_adapter import (
    AdapterMetadata,
    BaseA2AAdapter,
    CommandResult,
    ParseResult,
    StreamEvent,
    default_state_dir,
)

logger = logging.getLogger(__name__)

# What Vibe can print when --resume names a session it no longer has. Lowercase;
# matched against stderr and the run's own error records, never the transcript.
_STALE_SESSION_PATTERNS = (
    "no session found",
    "no saved session",
    "unknown session",
    "session not found",
    "cannot resume",
)

# Options the adapter passes itself; users must not override them via cli_args.
_MANAGED_OPTIONS = {
    "-p",
    "--prompt",
    "--prompt-file",
    "--output",
    "--resume",
    "--session-id",
    "-c",
    "--continue",
    "--auto-approve",
    "--yolo",
    "--output-dir",
    "--workdir",
}


@dataclass
class _RunSession:
    """The session id one run used (set by the command builder, read by the caller)."""

    session_id: str | None = None


class VibeAdapter(BaseA2AAdapter):
    """Adapter for the Mistral Vibe CLI (``vibe``).

    Each message runs ``vibe -p --output streaming`` in ``working_dir`` with the
    prompt on stdin, so it cannot be parsed as a CLI flag and is not limited
    by the OS command-line length. The run's session id is chosen by the adapter
    (``--session-id`` on a new conversation, ``--resume`` afterwards) and kept
    per A2A context.

    Args:
        auto_approve: Pass ``--auto-approve`` so every tool call is approved
            without prompting (a headless run cannot answer approval prompts,
            so without it such calls are denied). When ``None`` (default),
            falls back to the ``A2A_VIBE_AUTO_APPROVE`` env var (``1`` or
            ``true`` to enable). **Security risk** — only enable in sandboxed,
            trusted environments.

    Example::

        from a2a_adapter import VibeAdapter, serve_agent

        adapter = VibeAdapter(working_dir="/path/to/project")
        serve_agent(adapter, port=9016)
    """

    # Vibe's tool helper and app-server can outlive the CLI process; a group
    # kill alone may leave them running, so sweep detached descendants too.
    _kill_detached_descendants = True

    def __init__(
        self,
        working_dir: str,
        timeout: int = 600,
        vibe_path: str = "vibe",
        cli_args: Sequence[str] | None = None,
        env_vars: dict[str, str] | None = None,
        session_store_path: str | None = None,
        name: str = "",
        description: str = "",
        skills: list[dict] | None = None,
        provider: dict | None = None,
        documentation_url: str | None = None,
        icon_url: str | None = None,
        auto_approve: bool | None = None,
    ) -> None:
        if isinstance(cli_args, str):
            raise TypeError("cli_args must be a sequence of arguments, not a string")
        if "--" in (cli_args or []):
            raise ValueError("cli_args must not contain '--'")
        managed = {arg.partition("=")[0] for arg in cli_args or []} & _MANAGED_OPTIONS
        if managed:
            raise ValueError(
                f"cli_args cannot contain adapter-managed options: {', '.join(sorted(managed))}"
            )
        super().__init__(
            working_dir=working_dir,
            timeout=timeout,
            env_vars=env_vars,
            session_store_path=session_store_path
            or os.path.join(default_state_dir("vibe", working_dir), "sessions.json"),
        )
        self.vibe_path = vibe_path
        self.cli_args = list(cli_args or [])
        self._name = name
        self._description = description
        self._skills = skills or []
        self._provider = provider
        self._documentation_url = documentation_url
        self._icon_url = icon_url

        if auto_approve is not None:
            self.auto_approve = auto_approve
        else:
            self.auto_approve = os.getenv("A2A_VIBE_AUTO_APPROVE", "").lower() in ("1", "true")
        if self.auto_approve:
            logger.warning(
                "VibeAdapter: --auto-approve is ENABLED. Vibe will run every tool "
                "call without approval. Only use in trusted, sandboxed environments."
            )

    # ──── Public Interface ────

    async def invoke(self, user_input: str, context_id: str | None = None, **kwargs: Any) -> str:
        context = kwargs.get("context")
        # As in the other CLI adapters: the transient key serves only the lock
        # and the task-id fallback; context_id=None resumes nothing and stores
        # nothing, while an explicit context_id does both.
        transient_key = context_id if context_id is not None else uuid.uuid4().hex
        task_id = context.task_id if context else transient_key
        async with self._get_context_lock(transient_key):
            run = _RunSession()
            answer = await self._run_subprocess(
                context_id,
                task_id,
                user_input=user_input,
                build_command=lambda: self._build_run_command(user_input, context_id, run),
                # Same stale rule as the base's default path: a resumed run
                # that failed with no output at all, or whose error the hook
                # recognises, is retried once under a fresh session id.
                retry_if=lambda out, err: (
                    (not out.strip() and not err.strip()) or self._is_stale_session_error(out, err)
                ),
            )
            if context_id is not None and run.session_id is not None:
                self._remember_session(context_id, run.session_id)
            return answer

    async def stream(
        self, user_input: str, context_id: str | None = None, **kwargs: Any
    ) -> AsyncIterator[str]:
        context = kwargs.get("context")
        transient_key = context_id if context_id is not None else uuid.uuid4().hex
        task_id = context.task_id if context else transient_key
        async with self._get_context_lock(transient_key):
            run = _RunSession()
            inner = self._run_subprocess_streaming(
                context_id,
                task_id,
                user_input=user_input,
                build_command=lambda: self._build_run_command(user_input, context_id, run),
            )
            try:
                async for chunk in inner:
                    yield chunk
            finally:
                await inner.aclose()
            if context_id is not None and run.session_id is not None:
                self._remember_session(context_id, run.session_id)

    def supports_streaming(self) -> bool:
        return True

    def get_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name=self._name or "Mistral Vibe",
            description=self._description or "Mistral Vibe coding agent",
            streaming=True,
            skills=self._skills,
            provider=self._provider,
            documentation_url=self._documentation_url,
            icon_url=self._icon_url,
        )

    # ──── Hooks ────

    def _build_command(self, message: str, context_key: str | None) -> CommandResult:
        # The public invoke()/stream() pass their own build_command so the run's
        # session id survives stale retries in a per-run cell; this hook keeps
        # the base default path working.
        return self._build_run_command(message, context_key, _RunSession())

    def _build_run_command(
        self, message: str, context_key: str | None, run: _RunSession
    ) -> CommandResult:
        cmd = [self.vibe_path, *self.cli_args]
        # Bare -p reads the prompt from stdin, so it cannot be parsed as a flag
        # or subcommand and argv stays small.
        cmd.extend(["-p", "--output", "streaming"])
        session_id = self._sessions.get(context_key) if context_key is not None else None
        if session_id:
            cmd.extend(["--resume", session_id])
            run.session_id = session_id
            used_resume = True
        else:
            # Start the session under an id the adapter chose, so --resume can
            # name it later without reading an export file.
            session_id = str(uuid.uuid4())
            cmd.extend(["--session-id", session_id])
            run.session_id = session_id
            used_resume = False
        if self.auto_approve:
            cmd.append("--auto-approve")
        return CommandResult(args=cmd, used_resume=used_resume, stdin=message)

    def _parse_invoke_output(self, stdout_text: str, context_key: str | None) -> ParseResult:
        text_parts: list[str] = []
        for line in stdout_text.splitlines():
            line = line.strip()
            if not line:
                continue
            event = self._handle_stream_line(line)
            if event is None:
                continue
            if event.error:
                raise RuntimeError(event.error)
            if event.text:
                text_parts.append(event.text)
        if not text_parts:
            raise RuntimeError("Vibe returned no visible output")
        # The session id is remembered by invoke(), which knows the run's id.
        return ParseResult(text="\n\n".join(text_parts), session_id=None)

    def _handle_stream_line(self, line: str) -> StreamEvent | None:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        error = self._entry_error(obj)
        if error is not None:
            return StreamEvent(error=f"Vibe error: {error}")
        text = self._assistant_text(obj)
        if text:
            return StreamEvent(text=text, new_message=True)
        return None

    def _extract_error(self, stdout_text: str) -> str | None:
        for line in stdout_text.splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                error = self._entry_error(obj)
                if error is not None:
                    return error
        return None

    def _is_stale_session_error(self, stdout_text: str, stderr_text: str) -> bool:
        # Only the CLI's own error records and stderr: the rest of stdout is the
        # transcript, where agent text or tool output may quote a pattern.
        errors = [*self._error_records(stdout_text), stderr_text]
        output = "\n".join(errors).lower()
        return any(pattern in output for pattern in _STALE_SESSION_PATTERNS)

    def _binary_not_found_message(self) -> str:
        return (
            f"Vibe binary not found at '{self.vibe_path}'. "
            "Install the Mistral Vibe CLI (pip install mistral-vibe) and ensure it is in PATH."
        )

    # ──── Private ────

    @staticmethod
    def _assistant_text(obj: dict) -> str | None:
        """Text of one completed assistant message entry, or None.

        Accepts both the tagged history entries of the current CLI
        (``{"type": "message", "role": "assistant", ...}``) and bare message
        objects, and skips discarded drafts, which never became the answer.
        """
        if obj.get("role") != "assistant":
            return None
        outcome = obj.get("outcome")
        if isinstance(outcome, dict) and outcome.get("type") == "discarded":
            return None
        content = obj.get("content", [])
        if isinstance(content, str):
            return content or None
        if not isinstance(content, list):
            return None
        texts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str) and block["text"]
        ]
        return "\n\n".join(texts) or None

    @staticmethod
    def _entry_error(obj: dict) -> str | None:
        """Error message of a streamed error entry, or None."""
        error = obj.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            return str(message) if message else None
        if isinstance(error, str) and error:
            return error
        if obj.get("type") == "error":
            message = obj.get("message")
            return str(message) if message else "Vibe reported an error"
        return None

    def _error_records(self, stdout_text: str) -> list[str]:
        """Messages of error entries in the newline-delimited output."""
        records = []
        for line in stdout_text.splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                error = self._entry_error(obj)
                if error is not None:
                    records.append(error)
        return records
