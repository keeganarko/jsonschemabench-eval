"""Isolated one-shot subprocess worker for strict JSON parsing and schema validation.

Invoked directly via `[sys.executable, "-P", "<path>/_worker.py"]` so it never imports
`inspect_ai` or places the current working directory on `sys.path`.

Reads a single JSON payload on stdin:
    {"schema": <str>, "completion": <str>, "draft_mode": "draft202012" | "declared"}
Writes a single bounded JSON result object on stdout and exits 0.

Runs with zero outbound network `$ref` resolution (static bundled
`jsonschema_specifications.REGISTRY` with no retrieve hook), RFC 8259 whitespace-only
trimming + I-JSON-style strictness (rejecting NaN/Infinity, overflow floats like 1e400,
and recursive duplicate keys), and Draft 2020-12 format checking (`jsonschema[format-nongpl]`).
"""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

from jsonschema import (
    Draft4Validator,
    Draft6Validator,
    Draft7Validator,
    Draft201909Validator,
    Draft202012Validator,
    SchemaError,
    ValidationError,
)
from jsonschema_specifications import REGISTRY as STATIC_REGISTRY
from referencing.exceptions import Unresolvable

# RFC 8259 Section 2 insignificant whitespace characters ONLY (never NBSP / form feed).
_RFC_WS = " \t\r\n"

# Opening/closing fence lines (RFC whitespace + optional `json` info string).
_OPEN_FENCE_LINE_RE = re.compile(r"^[ \t]*```(?:json)?[ \t]*$", flags=re.IGNORECASE)
_CLOSE_FENCE_LINE_RE = re.compile(r"^[ \t]*```[ \t]*$")

# Explicit mapping of supported `$schema` URIs for `draft_mode="declared"` (normalized
# to lowercase without trailing `#` and tolerating `http://` or `https://`).
_DECLARED_DRAFT_MAP: dict[str, Any] = {
    "http://json-schema.org/draft-04/schema": Draft4Validator,
    "https://json-schema.org/draft-04/schema": Draft4Validator,
    "http://json-schema.org/draft-06/schema": Draft6Validator,
    "https://json-schema.org/draft-06/schema": Draft6Validator,
    "http://json-schema.org/draft-07/schema": Draft7Validator,
    "https://json-schema.org/draft-07/schema": Draft7Validator,
    "http://json-schema.org/draft/2019-09/schema": Draft201909Validator,
    "https://json-schema.org/draft/2019-09/schema": Draft201909Validator,
    "http://json-schema.org/draft/2020-12/schema": Draft202012Validator,
    "https://json-schema.org/draft/2020-12/schema": Draft202012Validator,
}

_MAX_ERROR_DETAIL_CHARS = 300
_MAX_WORKER_ERROR_CHARS = 500


class _NonFiniteJsonError(ValueError):
    """Raised on unquoted NaN/Infinity/-Infinity or overflow floats such as 1e400."""


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_constant(token: str) -> Any:
    raise _NonFiniteJsonError(f"Non-RFC-8259 JSON constant: {token[:64]}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _NonFiniteJsonError(f"Non-finite floating-point literal: {token[:64]}")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Duplicate JSON object key: {key[:64]!r}")
        obj[key] = value
    return obj


def strict_json_loads(text: str) -> tuple[bool, Any, str | None, str | None]:
    """Strictly parse a JSON document under RFC 8259 + finite-float + unique-key rules."""
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
            object_pairs_hook=_reject_duplicate_keys,
        )
        return True, parsed, None, None
    except _NonFiniteJsonError as exc:
        return False, None, "non_finite_number", str(exc)[:_MAX_ERROR_DETAIL_CHARS]
    except _DuplicateKeyError as exc:
        return False, None, "duplicate_keys", str(exc)[:_MAX_ERROR_DETAIL_CHARS]
    except RecursionError as exc:
        return False, None, "recursion_limit", str(exc)[:_MAX_ERROR_DETAIL_CHARS]
    except json.JSONDecodeError as exc:
        return False, None, "invalid_json", str(exc)[:_MAX_ERROR_DETAIL_CHARS]
    except ValueError as exc:
        return False, None, "invalid_number", str(exc)[:_MAX_ERROR_DETAIL_CHARS]


def extract_fenced_json(text: str) -> str | None:
    """Extract body ONLY if the entire RFC-trimmed response is one fenced code block.

    Explicitly checks the first and last lines rather than counting triple backticks,
    so valid JSON string values containing literal Markdown fences remain accepted
    while surrounding prose and multi-block responses are still rejected.
    """
    trimmed = text.strip(_RFC_WS)
    lines = trimmed.splitlines()
    if len(lines) < 3:
        return None
    if _OPEN_FENCE_LINE_RE.fullmatch(lines[0]) is None:
        return None
    if _CLOSE_FENCE_LINE_RE.fullmatch(lines[-1]) is None:
        return None
    return "\n".join(lines[1:-1])


def _select_validator(schema: dict[str, Any] | bool, draft_mode: str) -> tuple[Any, str]:
    if draft_mode == "draft202012":
        validator_cls: Any = Draft202012Validator
    elif draft_mode == "declared":
        declared_uri = schema.get("$schema") if isinstance(schema, dict) else None
        if declared_uri is None:
            validator_cls = Draft202012Validator
        elif isinstance(declared_uri, str):
            norm = declared_uri.strip().rstrip("#").lower()
            validator_cls = _DECLARED_DRAFT_MAP.get(norm)
            if validator_cls is None:
                raise ValueError(f"Unsupported $schema declaration: {declared_uri!r}")
        else:
            raise ValueError(f"Non-string $schema declaration: {type(declared_uri).__name__}")
    else:
        raise ValueError(f"Unsupported draft_mode: {draft_mode!r}")

    validator_cls.check_schema(schema)
    # Static bundled metaschema registry ONLY — no remote retrieve hook (zero SSRF).
    validator = validator_cls(
        schema,
        format_checker=validator_cls.FORMAT_CHECKER,
        registry=STATIC_REGISTRY,
    )
    return validator, str(validator_cls.__name__)


def _validate_instance(
    validator: Any, instance: Any
) -> tuple[bool, bool, str | None, str | None]:
    """Return `(ok, compliant, failure_reason, error_detail)`.

    Genuine schema/validator crashes (including unresolvable `$ref`s) return `ok=False`
    so callers surface them as harness errors rather than silently scoring the model 0.
    """
    try:
        validator.validate(instance)
        return True, True, None, None
    except ValidationError as exc:
        return True, False, "noncompliant", exc.message[:_MAX_ERROR_DETAIL_CHARS]
    except RecursionError as exc:
        return True, False, "recursion_limit", str(exc)[:_MAX_ERROR_DETAIL_CHARS]
    except Unresolvable as exc:
        return False, False, "unresolvable_ref", f"Unresolvable $ref: {exc}"[:_MAX_WORKER_ERROR_CHARS]
    except Exception as exc:  # noqa: BLE001
        return (
            False,
            False,
            "validator_error",
            f"{type(exc).__name__}: {exc}"[:_MAX_WORKER_ERROR_CHARS],
        )


def _is_trivial_empty(value: Any) -> bool:
    return (not isinstance(value, bool)) and value in ({}, [], None, "", 0)


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a single completion against a JSON schema."""
    schema_raw = str(payload["schema"])
    completion = str(payload["completion"])
    draft_mode = str(payload.get("draft_mode", "draft202012"))

    try:
        schema_obj = json.loads(schema_raw)
        if not isinstance(schema_obj, (dict, bool)):
            return {
                "ok": False,
                "worker_error": (
                    f"Schema root must be a JSON object or boolean, got {type(schema_obj).__name__}"
                )[:_MAX_WORKER_ERROR_CHARS],
            }
        validator, validator_draft = _select_validator(schema_obj, draft_mode)
    except (json.JSONDecodeError, SchemaError, ValueError) as exc:
        return {
            "ok": False,
            "worker_error": f"Invalid schema ({type(exc).__name__}): {exc}"[
                :_MAX_WORKER_ERROR_CHARS
            ],
        }

    trimmed = completion.strip(_RFC_WS)
    if not trimmed:
        return {
            "ok": True,
            "schema_compliant": False,
            "json_valid": False,
            "raw_schema_compliant": False,
            "raw_json_valid": False,
            "extraction": "none",
            "failure_reason": "empty_output",
            "error_detail": "Model returned an empty response.",
            "is_trivial_empty": False,
            "validator_draft": validator_draft,
        }

    # 1. Try raw JSON first (strict RFC 8259 whitespace trimming only, zero extraction).
    raw_ok, raw_val, raw_reason, raw_detail = strict_json_loads(trimmed)
    if raw_ok:
        val_ok, compliant, val_reason, val_detail = _validate_instance(validator, raw_val)
        if not val_ok:
            return {
                "ok": False,
                "worker_error": (val_detail or val_reason or "validator_error")[
                    :_MAX_WORKER_ERROR_CHARS
                ],
            }
        return {
            "ok": True,
            "schema_compliant": compliant,
            "json_valid": True,
            "raw_schema_compliant": compliant,
            "raw_json_valid": True,
            "extraction": "raw",
            "failure_reason": val_reason,
            "error_detail": val_detail,
            "is_trivial_empty": _is_trivial_empty(raw_val),
            "validator_draft": validator_draft,
        }

    # 2. Fallback: allow ONLY a single full-response fenced block (no surrounding prose).
    fenced_body = extract_fenced_json(trimmed)
    if fenced_body is None:
        return {
            "ok": True,
            "schema_compliant": False,
            "json_valid": False,
            "raw_schema_compliant": False,
            "raw_json_valid": False,
            "extraction": "none",
            "failure_reason": raw_reason or "invalid_json",
            "error_detail": raw_detail,
            "is_trivial_empty": False,
            "validator_draft": validator_draft,
        }

    fenced_ok, fenced_val, fenced_reason, fenced_detail = strict_json_loads(
        fenced_body.strip(_RFC_WS)
    )
    if not fenced_ok:
        return {
            "ok": True,
            "schema_compliant": False,
            "json_valid": False,
            "raw_schema_compliant": False,
            "raw_json_valid": False,
            "extraction": "fenced",
            "failure_reason": fenced_reason or "invalid_json",
            "error_detail": fenced_detail,
            "is_trivial_empty": False,
            "validator_draft": validator_draft,
        }

    val_ok, compliant, val_reason, val_detail = _validate_instance(validator, fenced_val)
    if not val_ok:
        return {
            "ok": False,
            "worker_error": (val_detail or val_reason or "validator_error")[
                :_MAX_WORKER_ERROR_CHARS
            ],
        }
    return {
        "ok": True,
        "schema_compliant": compliant,
        "json_valid": True,
        "raw_schema_compliant": False,
        "raw_json_valid": False,
        "extraction": "fenced",
        "failure_reason": val_reason,
        "error_detail": val_detail,
        "is_trivial_empty": _is_trivial_empty(fenced_val),
        "validator_draft": validator_draft,
    }


def _apply_memory_limit() -> None:
    """Apply a 1 GiB virtual-memory cap on Linux where RLIMIT_AS is supported."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import resource

        limit_bytes = 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except (ImportError, OSError, ValueError):
        pass


def main() -> int:
    _apply_memory_limit()
    raw_in = sys.stdin.read()
    try:
        payload = json.loads(raw_in)
    except json.JSONDecodeError as exc:
        sys.stdout.write(
            json.dumps(
                {"ok": False, "worker_error": f"Bad worker stdin: {exc}"[:_MAX_WORKER_ERROR_CHARS]}
            )
        )
        return 1

    result = evaluate_payload(payload)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
