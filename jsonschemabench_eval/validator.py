"""Killable isolated subprocess bridge for JSONSchemaBench validation."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jsonschema import Draft202012Validator

DraftMode = Literal["draft202012", "declared"]

MAX_COMPLETION_BYTES = 1_048_576  # 1 MiB response cap
MAX_STDOUT_BYTES = 65_536
MAX_STDERR_BYTES = 8_192
DEFAULT_VALIDATION_TIMEOUT_S = 15.0

_WORKER_SCRIPT_PATH = str(Path(__file__).with_name("_worker.py"))

# All 19 Draft 2020-12 string formats registered by `jsonschema[format-nongpl]>=4.25.0`.
REQUIRED_FORMAT_CHECKERS: frozenset[str] = frozenset(
    {
        "date",
        "date-time",
        "duration",
        "email",
        "hostname",
        "idn-email",
        "idn-hostname",
        "ipv4",
        "ipv6",
        "iri",
        "iri-reference",
        "json-pointer",
        "regex",
        "relative-json-pointer",
        "time",
        "uri",
        "uri-reference",
        "uri-template",
        "uuid",
    }
)

# Minimal allowlist: strips API keys, PYTHONPATH, PYTHONHOME, and unrelated host env.
_ALLOWED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "VIRTUAL_ENV",
        "SYSTEMROOT",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
    }
)

_LOOP_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


class _StreamLimitExceededError(RuntimeError):
    """Raised if the validation worker exceeds its streaming stdout/stderr byte cap."""


@dataclass(frozen=True)
class ValidationResult:
    """Structured outcome of validating one model completion against a JSON schema."""

    schema_compliant: bool
    json_valid: bool
    raw_schema_compliant: bool
    raw_json_valid: bool
    extraction: Literal["raw", "fenced", "none"]
    failure_reason: str | None
    error_detail: str | None
    is_trivial_empty: bool
    validator_draft: str | None = None


def verify_validator_runtime() -> None:
    """Fail fast at task startup if any Draft 2020-12 format checker is missing.

    Without `jsonschema[format-nongpl]>=4.25.0` installed, `jsonschema` silently skips
    format checks such as `date-time`, `uri`, and `iri`. This startup check prevents
    silent scoring inflation.
    """
    registered = set(Draft202012Validator.FORMAT_CHECKER.checkers.keys())
    missing = sorted(REQUIRED_FORMAT_CHECKERS - registered)
    if missing:
        raise RuntimeError(
            "Missing required jsonschema Draft 2020-12 format checkers: "
            f"{', '.join(missing)}. Install dependencies with `uv sync --locked` "
            "(requires `jsonschema[format-nongpl]>=4.25.0`)."
        )


def _get_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _LOOP_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(min(8, os.cpu_count() or 4))
        _LOOP_SEMAPHORES[loop] = sem
    return sem


def _sanitized_worker_env() -> dict[str, str]:
    """Strip API keys, PYTHONPATH/PYTHONHOME, and host env before spawning the worker."""
    env = {k: v for k, v in os.environ.items() if k in _ALLOWED_ENV_KEYS}
    env["PYTHONNOUSERSITE"] = "1"
    return env


async def _terminate_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    with contextlib.suppress(BaseException):
        await asyncio.shield(proc.wait())


async def _read_bounded(
    stream: asyncio.StreamReader | None,
    *,
    limit: int,
    name: str,
) -> bytes:
    """Read from `stream` incrementally and abort immediately if bytes exceed `limit`."""
    if stream is None:
        return b""
    buf = bytearray()
    chunk_size = 4096
    while True:
        chunk = await stream.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > limit:
            raise _StreamLimitExceededError(
                f"Validation worker {name} exceeded {limit} bytes while streaming."
            )
    return bytes(buf)


async def _write_and_close(stream: asyncio.StreamWriter | None, data: bytes) -> None:
    if stream is None:
        return
    try:
        stream.write(data)
        await stream.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        stream.close()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
            await stream.wait_closed()


async def _communicate_bounded(
    proc: asyncio.subprocess.Process,
    payload_bytes: bytes,
) -> tuple[bytes, bytes]:
    _, stdout_bytes, stderr_bytes = await asyncio.gather(
        _write_and_close(proc.stdin, payload_bytes),
        _read_bounded(proc.stdout, limit=MAX_STDOUT_BYTES, name="stdout"),
        _read_bounded(proc.stderr, limit=MAX_STDERR_BYTES, name="stderr"),
    )
    await proc.wait()
    return stdout_bytes, stderr_bytes


async def validate_completion_isolated(
    schema_raw: str,
    completion: str,
    *,
    draft_mode: DraftMode = "draft202012",
    timeout_s: float = DEFAULT_VALIDATION_TIMEOUT_S,
) -> ValidationResult:
    """Validate `completion` against `schema_raw` inside a killable isolated subprocess.

    Spawns `[sys.executable, "-P", _WORKER_SCRIPT_PATH]` (skipping eager `inspect_ai`
    imports and cwd `sys.path` injection) with bounded streaming reads and a hard
    wall-clock `SIGKILL` timeout against ReDoS or deep schema backtracking.
    Infrastructure or schema crashes raise `RuntimeError` rather than silently scoring 0.
    """
    if len(completion.encode("utf-8", errors="replace")) > MAX_COMPLETION_BYTES:
        return ValidationResult(
            schema_compliant=False,
            json_valid=False,
            raw_schema_compliant=False,
            raw_json_valid=False,
            extraction="none",
            failure_reason="oversized_output",
            error_detail=f"Model response exceeded {MAX_COMPLETION_BYTES} bytes.",
            is_trivial_empty=False,
        )

    payload_bytes = json.dumps(
        {
            "schema": schema_raw,
            "completion": completion,
            "draft_mode": draft_mode,
        }
    ).encode("utf-8")

    async with _get_semaphore():
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-P",
            _WORKER_SCRIPT_PATH,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_sanitized_worker_env(),
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                _communicate_bounded(proc, payload_bytes),
                timeout=timeout_s,
            )
        except TimeoutError:
            await _terminate_and_reap(proc)
            return ValidationResult(
                schema_compliant=False,
                json_valid=False,
                raw_schema_compliant=False,
                raw_json_valid=False,
                extraction="none",
                failure_reason="validation_timeout",
                error_detail=f"Schema validation timed out after {timeout_s:.1f}s.",
                is_trivial_empty=False,
            )
        except _StreamLimitExceededError:
            await _terminate_and_reap(proc)
            raise
        except asyncio.CancelledError:
            await _terminate_and_reap(proc)
            raise

    if proc.returncode != 0:
        err_preview = stderr_bytes[:1024].decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Validation worker exited with code {proc.returncode}: {err_preview or '<no stderr>'}"
        )

    try:
        data = json.loads(stdout_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Validation worker emitted invalid JSON: {exc}") from exc

    if not data.get("ok"):
        raise RuntimeError(f"Validation worker error: {data.get('worker_error', 'unknown error')}")

    extraction = data["extraction"]
    if extraction not in ("raw", "fenced", "none"):
        raise RuntimeError(f"Unexpected extraction mode from worker: {extraction!r}")

    return ValidationResult(
        schema_compliant=bool(data["schema_compliant"]),
        json_valid=bool(data["json_valid"]),
        raw_schema_compliant=bool(data["raw_schema_compliant"]),
        raw_json_valid=bool(data["raw_json_valid"]),
        extraction=extraction,
        failure_reason=data.get("failure_reason"),
        error_detail=data.get("error_detail"),
        is_trivial_empty=bool(data.get("is_trivial_empty", False)),
        validator_draft=data.get("validator_draft"),
    )
