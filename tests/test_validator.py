"""Adversarial unit and subprocess isolation tests for JSONSchemaBench validation."""

from __future__ import annotations

import http.server
import json
import threading
import time

import pytest

from jsonschemabench_eval._worker import evaluate_payload
from jsonschemabench_eval.validator import (
    MAX_COMPLETION_BYTES,
    _sanitized_worker_env,
    validate_completion_isolated,
    verify_validator_runtime,
)


def test_verify_validator_runtime_all_19_formats_registered() -> None:
    verify_validator_runtime()


def test_raw_vs_fenced_vs_prose_and_backticks_in_json_string() -> None:
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "code": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": False,
        }
    )

    raw = evaluate_payload({"schema": schema, "completion": '{"a": 1}'})
    assert raw["ok"] is True
    assert raw["schema_compliant"] is True
    assert raw["raw_schema_compliant"] is True
    assert raw["raw_json_valid"] is True
    assert raw["extraction"] == "raw"

    fenced = evaluate_payload({"schema": schema, "completion": '```json\n{"a": 1}\n```'})
    assert fenced["schema_compliant"] is True
    assert fenced["json_valid"] is True
    assert fenced["raw_schema_compliant"] is False
    assert fenced["raw_json_valid"] is False
    assert fenced["extraction"] == "fenced"

    # Valid JSON string containing literal triple backticks inside a single fenced reply must pass.
    embedded_ticks = '```json\n{"a": 1, "code": "```py\\nx = 1\\n```"}\n```'
    res_ticks = evaluate_payload({"schema": schema, "completion": embedded_ticks})
    assert res_ticks["schema_compliant"] is True
    assert res_ticks["extraction"] == "fenced"

    # Non-RFC-8259 whitespace (NBSP, form feed) must be rejected.
    for bad_ws in ('\u00a0{"a": 1}\u00a0', '\f{"a": 1}\f'):
        res_ws = evaluate_payload({"schema": schema, "completion": bad_ws})
        assert res_ws["json_valid"] is False
        assert res_ws["schema_compliant"] is False

    prose_wrapped = evaluate_payload(
        {"schema": schema, "completion": 'Here is your JSON:\n```json\n{"a": 1}\n```'}
    )
    assert prose_wrapped["schema_compliant"] is False
    assert prose_wrapped["json_valid"] is False
    assert prose_wrapped["extraction"] == "none"

    multi_block = evaluate_payload(
        {"schema": schema, "completion": '```json\n{"a": 1}\n```\n```json\n{"a": 2}\n```'}
    )
    assert multi_block["schema_compliant"] is False
    assert multi_block["json_valid"] is False


def test_bare_non_object_json_values_and_boolean_schemas() -> None:
    # Regression test against EleutherAI's `.strip("json")` bug that mangled `null` -> `ull`.
    null_res = evaluate_payload({"schema": json.dumps({"type": "null"}), "completion": "null"})
    assert null_res["schema_compliant"] is True
    assert null_res["raw_schema_compliant"] is True
    assert null_res["is_trivial_empty"] is True

    str_res = evaluate_payload(
        {"schema": json.dumps({"type": "string", "enum": ["json", "sun"]}), "completion": '"json"'}
    )
    assert str_res["schema_compliant"] is True

    arr_res = evaluate_payload(
        {"schema": json.dumps({"type": "array", "items": {"type": "integer"}}), "completion": "[1, 2]"}
    )
    assert arr_res["schema_compliant"] is True

    # Boolean JSON schemas (`true` accepts anything, `false` rejects everything).
    assert evaluate_payload({"schema": "true", "completion": '{"ok": 1}'})["schema_compliant"] is True
    assert evaluate_payload({"schema": "false", "completion": '{"ok": 1}'})["schema_compliant"] is False


def test_strict_rfc8259_rejects_nan_infinity_overflow_and_duplicate_keys() -> None:
    num_schema = json.dumps({"type": "object", "properties": {"x": {"type": "number"}}})

    # Regression for EleutherAI #5063: unquoted NaN / Infinity / -Infinity + 1e400 overflow.
    for bad in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": 1e400}', '{"x": -1e400}'):
        res = evaluate_payload({"schema": num_schema, "completion": bad})
        assert res["json_valid"] is False, f"Should reject {bad}"
        assert res["schema_compliant"] is False
        assert res["failure_reason"] == "non_finite_number"

    # Quoted "NaN" stays valid JSON when schema expects string.
    str_schema = json.dumps({"type": "object", "properties": {"x": {"type": "string"}}})
    quoted = evaluate_payload({"schema": str_schema, "completion": '{"x": "NaN"}'})
    assert quoted["json_valid"] is True
    assert quoted["schema_compliant"] is True

    # Duplicate-key shadowing rejected recursively.
    dup = evaluate_payload({"schema": num_schema, "completion": '{"x": "bad", "x": 1.5}'})
    assert dup["json_valid"] is False
    assert dup["schema_compliant"] is False
    assert dup["failure_reason"] == "duplicate_keys"


def test_draft_mode_declared_vs_draft202012_and_unknown_dialect() -> None:
    # Draft-04 `dependencies` is enforced under draft_mode="declared" but ignored under 2020-12.
    draft4_schema = json.dumps(
        {
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "object",
            "properties": {"credit_card": {"type": "string"}, "billing": {"type": "string"}},
            "dependencies": {"credit_card": ["billing"]},
        }
    )
    missing_dep = '{"credit_card": "4111"}'
    res_2020 = evaluate_payload(
        {"schema": draft4_schema, "completion": missing_dep, "draft_mode": "draft202012"}
    )
    assert res_2020["schema_compliant"] is True
    assert res_2020["validator_draft"] == "Draft202012Validator"

    res_decl = evaluate_payload(
        {"schema": draft4_schema, "completion": missing_dep, "draft_mode": "declared"}
    )
    assert res_decl["schema_compliant"] is False
    assert res_decl["validator_draft"] == "Draft4Validator"

    # Unknown `$schema` URI must fail explicitly in `declared` mode (no silent fallback).
    unknown_schema = json.dumps(
        {"$schema": "https://example.invalid/custom-draft/schema", "type": "object"}
    )
    res_unk = evaluate_payload(
        {"schema": unknown_schema, "completion": "{}", "draft_mode": "declared"}
    )
    assert res_unk["ok"] is False
    assert "Unsupported $schema" in str(res_unk.get("worker_error", ""))


def test_format_checkers_accept_valid_and_reject_invalid_values() -> None:
    # Regression for upstream epfl-dlab + EleutherAI #5008 broken FormatChecker returning None.
    cases = [
        ("ipv4", '"192.168.1.1"', '"999.1.1.1"'),
        ("ipv6", '"2001:db8::1"', '"not-an-ipv6"'),
        ("uuid", '"550e8400-e29b-41d4-a716-446655440000"', '"not-a-uuid"'),
        ("date-time", '"2025-01-15T12:30:00Z"', '"2025-99-99T99:00:00Z"'),
        ("date", '"2025-01-15"', '"2025-13-40"'),
        ("time", '"12:30:00Z"', '"25:99:00Z"'),
        ("uri", '"https://example.com/path?a=1"', '"not a uri"'),
        ("email", '"alice@example.com"', '"no-at-sign"'),
    ]
    for fmt, good_val, bad_val in cases:
        schema = json.dumps({"type": "string", "format": fmt})
        res_good = evaluate_payload({"schema": schema, "completion": good_val})
        assert res_good["schema_compliant"] is True, f"Valid {fmt} rejected: {res_good}"
        res_bad = evaluate_payload({"schema": schema, "completion": bad_val})
        assert res_bad["schema_compliant"] is False, f"Invalid {fmt} accepted: {res_bad}"


def test_deep_nesting_and_huge_int_scored_zero_not_crash() -> None:
    schema = json.dumps(
        {
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {"a": {"$ref": "#/$defs/node"}},
                }
            },
            "$ref": "#/$defs/node",
        }
    )
    deep_json = '{"a":' * 2500 + "{}" + "}" * 2500
    res_deep = evaluate_payload({"schema": schema, "completion": deep_json})
    assert res_deep["ok"] is True
    assert res_deep["schema_compliant"] is False
    assert res_deep["failure_reason"] == "recursion_limit"

    huge_int = "1" + "0" * 5000
    res_int = evaluate_payload({"schema": json.dumps({"type": "integer"}), "completion": huge_int})
    assert res_int["ok"] is True
    assert res_int["schema_compliant"] is False
    assert res_int["failure_reason"] == "invalid_number"


def test_remote_ref_does_not_make_outbound_http_request() -> None:
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"type": "string"}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        schema = json.dumps({"$ref": f"http://127.0.0.1:{port}/evil.json"})
        res = evaluate_payload({"schema": schema, "completion": '"hello"'})
        assert res["ok"] is False
        assert "Unresolvable" in str(res.get("worker_error", ""))
        assert hits == []
    finally:
        server.shutdown()
        server.server_close()


def test_sanitized_worker_env_strips_secrets_and_pythonpath(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret")
    monkeypatch.setenv("PYTHONPATH", "/tmp/evil")
    monkeypatch.setenv("PYTHONHOME", "/tmp/evil-home")
    env = _sanitized_worker_env()
    for banned in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "PYTHONPATH", "PYTHONHOME"):
        assert banned not in env
    assert env["PYTHONNOUSERSITE"] == "1"


@pytest.mark.asyncio
async def test_isolated_subprocess_handles_70kb_duplicate_key_and_overflow_float() -> None:
    # Model-controlled 70 KB keys / overflow floats must score 0 cleanly without exceeding
    # MAX_STDOUT_BYTES or crashing the eval.
    schema = json.dumps({"type": "object"})
    big_key = "k" * 70_000
    dup_payload = f'{{"{big_key}": 1, "{big_key}": 2}}'
    res_dup = await validate_completion_isolated(schema, dup_payload, timeout_s=5.0)
    assert res_dup.schema_compliant is False
    assert res_dup.failure_reason == "duplicate_keys"

    big_float = '{"x": 1' + ("0" * 70_000) + ".0}"
    res_flt = await validate_completion_isolated(schema, big_float, timeout_s=5.0)
    assert res_flt.schema_compliant is False
    assert res_flt.failure_reason == "non_finite_number"


@pytest.mark.asyncio
async def test_isolated_subprocess_redos_control_passes_and_backtracking_killed() -> None:
    redos_schema = json.dumps({"type": "string", "pattern": "^(a+)+$"})

    # Positive control under identical schema and timeout: must complete cleanly and pass.
    res_ctrl = await validate_completion_isolated(redos_schema, json.dumps("a" * 35), timeout_s=3.0)
    assert res_ctrl.schema_compliant is True
    assert res_ctrl.raw_schema_compliant is True

    # Adversarial backtracking input under the same timeout must be killed cleanly.
    evil_input = json.dumps("a" * 35 + "!")
    t0 = time.monotonic()
    res_timeout = await validate_completion_isolated(redos_schema, evil_input, timeout_s=1.5)
    elapsed = time.monotonic() - t0
    assert res_timeout.schema_compliant is False
    assert res_timeout.failure_reason == "validation_timeout"
    assert elapsed < 5.0


@pytest.mark.asyncio
async def test_oversized_completion_rejected_without_spawning_worker() -> None:
    schema = json.dumps({"type": "string"})
    huge = '"' + ("a" * (MAX_COMPLETION_BYTES + 10)) + '"'
    res = await validate_completion_isolated(schema, huge, timeout_s=5.0)
    assert res.schema_compliant is False
    assert res.failure_reason == "oversized_output"


@pytest.mark.asyncio
async def test_invalid_schema_raises_runtime_error_not_silent_zero() -> None:
    bad_schema = json.dumps({"type": "not-a-valid-json-schema-type"})
    with pytest.raises(RuntimeError, match="Invalid schema"):
        await validate_completion_isolated(bad_schema, "{}", timeout_s=5.0)
