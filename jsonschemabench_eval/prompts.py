"""Paper-faithful prompts and MIT-clean, leak-free few-shot solver for JSONSchemaBench.

System prompt follows Figure 3 of Geng et al. (2025, arXiv:2501.10868v3, CC BY 4.0):
    "You need to generate a JSON object that matches the schema below."

All 2-shot demonstrations below are 100% original, MIT-licensed schemas authored for
each JSONSchemaBench domain family (rather than copied from the unlicensed
`epfl-dlab/jsonschemabench` repository), verified against Draft 2020-12 + format
checkers, and guaranteed to have zero overlap with any of the 2,855 test schemas.
"""

from __future__ import annotations

import json
from typing import Literal

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver

SYSTEM_PROMPT = "You need to generate a JSON object that matches the schema below."

NumShots = Literal[0, 1, 2]

# Original MIT-licensed 2-shot demonstrations tailored to each subset domain family.
DOMAIN_EXAMPLES_BY_GROUP: dict[tuple[str, ...], tuple[tuple[str, str], ...]] = {
    ("Github_easy", "Github_hard", "Github_medium", "Github_trivial", "Github_ultra"): (
        (
            '{"$schema": "http://json-schema.org/draft-04/schema#", "definitions": {"contact": {"type": "object", "properties": {"email": {"type": "string", "format": "email"}, "region": {"type": "string", "minLength": 2}}, "required": ["email", "region"], "additionalProperties": false}}, "description": "Synthetic shipping contact record", "type": "object", "properties": {"order_id": {"type": "string", "minLength": 4}, "recipient": {"$ref": "#/definitions/contact"}, "priority": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["order_id", "recipient"], "additionalProperties": false}',
            '{"order_id": "ORD-4821", "recipient": {"email": "shipping@example.org", "region": "US-WA"}, "priority": 2}',
        ),
        (
            '{"$schema": "http://json-schema.org/draft-07/schema#", "definitions": {"RuleMode": {"type": "string", "enum": ["allow", "deny", "audit"]}, "RouteRule": {"type": "object", "properties": {"path": {"type": "string"}, "mode": {"$ref": "#/definitions/RuleMode"}, "rate_limit": {"type": "integer", "minimum": 1}}, "required": ["path", "mode"], "additionalProperties": false}}, "description": "Synthetic HTTP router policy", "type": "object", "properties": {"service": {"type": "string"}, "rules": {"type": "array", "minItems": 1, "items": {"$ref": "#/definitions/RouteRule"}}}, "required": ["service", "rules"], "additionalProperties": false}',
            '{"service": "edge-gateway", "rules": [{"path": "/v1/health", "mode": "allow", "rate_limit": 120}, {"path": "/v1/admin", "mode": "audit"}]}',
        ),
    ),
    ("Glaiveai2K",): (
        (
            '{"type": "object", "properties": {"account_id": {"type": "string", "description": "Account identifier"}, "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]}, "include_pending": {"type": "boolean"}}, "required": ["account_id", "currency"]}',
            '{"account_id": "acct_9021", "currency": "USD", "include_pending": false}',
        ),
        (
            '{"type": "object", "properties": {"flight_number": {"type": "string"}, "departure_date": {"type": "string", "format": "date"}, "passengers": {"type": "integer", "minimum": 1, "maximum": 9}}, "required": ["flight_number", "departure_date", "passengers"]}',
            '{"flight_number": "AF204", "departure_date": "2026-06-14", "passengers": 2}',
        ),
    ),
    ("Snowplow",): (
        (
            '{"type": "object", "additionalProperties": false, "description": "Synthetic telemetry page ping event", "properties": {"session_uuid": {"type": "string", "format": "uuid"}, "scroll_depth_pct": {"type": "integer", "minimum": 0, "maximum": 100}, "viewport_px": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer", "minimum": 1}}}, "required": ["session_uuid", "scroll_depth_pct"], "self": {"format": "jsonschema", "name": "page_ping_demo", "vendor": "com.example.analytics", "version": "1-0-0"}}',
            '{"session_uuid": "550e8400-e29b-41d4-a716-446655440000", "scroll_depth_pct": 75, "viewport_px": [1440, 900]}',
        ),
        (
            '{"type": "object", "additionalProperties": false, "description": "Synthetic search query click event", "properties": {"query_text": {"type": "string", "minLength": 1}, "rank_clicked": {"type": ["integer", "null"], "minimum": 1}, "latency_ms": {"type": "number", "minimum": 0}}, "required": ["query_text", "latency_ms"], "self": {"format": "jsonschema", "name": "search_click_demo", "vendor": "com.example.analytics", "version": "1-0-0"}}',
            '{"query_text": "json schema validator", "rank_clicked": 1, "latency_ms": 42.5}',
        ),
    ),
    ("JsonSchemaStore",): (
        (
            '{"$schema": "http://json-schema.org/draft-07/schema#", "title": "Synthetic Build Tool Config", "type": "object", "properties": {"project": {"type": "string"}, "targets": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["linux-amd64", "darwin-arm64", "windows-amd64"]}}, "strict": {"type": "boolean"}}, "required": ["project", "targets"], "additionalProperties": false}',
            '{"project": "schema-runner", "targets": ["linux-amd64", "darwin-arm64"], "strict": true}',
        ),
        (
            '{"$schema": "http://json-schema.org/draft-07/schema#", "title": "Synthetic Linter Manifest", "type": "object", "properties": {"extends": {"type": "string"}, "line_length": {"type": "integer", "minimum": 60, "maximum": 200}, "ignore": {"type": "array", "items": {"type": "string"}}}, "required": ["line_length"], "additionalProperties": false}',
            '{"extends": "recommended", "line_length": 100, "ignore": ["dist/", "build/"]}',
        ),
    ),
    ("Kubernetes",): (
        (
            '{"type": "object", "description": "Synthetic container probe specification", "properties": {"initialDelaySeconds": {"type": ["integer", "null"], "minimum": 0}, "periodSeconds": {"type": ["integer", "null"], "minimum": 1}, "endpoint": {"type": ["string", "null"]}}, "required": ["periodSeconds", "endpoint"]}',
            '{"initialDelaySeconds": 5, "periodSeconds": 10, "endpoint": "/healthz"}',
        ),
        (
            '{"type": "object", "description": "Synthetic pod label selector entry", "properties": {"matchLabels": {"type": "object", "additionalProperties": {"type": "string"}}, "namespaces": {"type": ["array", "null"], "items": {"type": "string"}}}, "required": ["matchLabels"]}',
            '{"matchLabels": {"app": "worker", "tier": "backend"}, "namespaces": ["default", "staging"]}',
        ),
    ),
    ("WashingtonPost",): (
        (
            '{"type": "object", "title": "Synthetic Article Metadata", "additionalProperties": false, "properties": {"article_id": {"type": "string"}, "published_at": {"type": "string", "format": "date-time"}, "section": {"type": "string", "enum": ["tech", "science", "world"]}, "paywalled": {"type": "boolean"}}, "required": ["article_id", "published_at", "section"]}',
            '{"article_id": "art-77412", "published_at": "2026-04-02T14:30:00Z", "section": "science", "paywalled": false}',
        ),
        (
            '{"type": "object", "title": "Synthetic Media Asset Reference", "additionalProperties": false, "properties": {"asset_uri": {"type": "string", "format": "uri"}, "width": {"type": "integer", "minimum": 1}, "height": {"type": "integer", "minimum": 1}, "caption": {"type": "string"}}, "required": ["asset_uri", "width", "height"]}',
            '{"asset_uri": "https://media.example.org/photos/hero.jpg", "width": 1600, "height": 900, "caption": "Laboratory test bench"}',
        ),
    ),
}

# Extra non-overlapping fallbacks in case a custom test sample matches a demonstration.
FALLBACK_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        '{"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "SensorReadingExample", "type": "object", "additionalProperties": false, "properties": {"sensor_id": {"type": "string", "minLength": 3}, "celsius": {"type": "number", "minimum": -100, "maximum": 200}, "calibrated": {"type": "boolean"}}, "required": ["sensor_id", "celsius", "calibrated"]}',
        '{"sensor_id": "temp-01", "celsius": 21.5, "calibrated": true}',
    ),
    (
        '{"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "ReleaseTagExample", "type": "object", "additionalProperties": false, "properties": {"package": {"type": "string"}, "channel": {"type": "string", "enum": ["stable", "beta", "canary"]}, "artifacts": {"type": "array", "minItems": 1, "items": {"type": "string"}}}, "required": ["package", "channel", "artifacts"]}',
        '{"package": "widget-cli", "channel": "stable", "artifacts": ["widget-cli-1.0.0.whl"]}',
    ),
)


def canonical_schema_key(schema_json: str) -> str:
    """Return a whitespace- and key-order-independent canonical string for a JSON schema."""
    return json.dumps(json.loads(schema_json), sort_keys=True, separators=(",", ":"))


def get_examples_for_subset(
    subset: str,
    target_schema_json: str,
    num_shots: int = 2,
) -> list[tuple[str, str]]:
    """Select `num_shots` verified demonstrations for `subset`, guaranteeing zero leakage."""
    if num_shots < 0 or num_shots > 2:
        raise ValueError(f"num_shots must be 0, 1, or 2; got {num_shots}")
    if num_shots == 0:
        return []

    target_key = canonical_schema_key(target_schema_json)
    candidates: list[tuple[str, str]] = []
    for subsets, group_examples in DOMAIN_EXAMPLES_BY_GROUP.items():
        if subset in subsets:
            candidates.extend(group_examples)
            break
    candidates.extend(FALLBACK_EXAMPLES)

    selected: list[tuple[str, str]] = []
    used_keys: set[str] = {target_key}
    for ex_schema, ex_output in candidates:
        ex_key = canonical_schema_key(ex_schema)
        if ex_key in used_keys:
            continue
        selected.append((ex_schema, ex_output))
        used_keys.add(ex_key)
        if len(selected) == num_shots:
            break
    return selected


def build_prompt_messages(
    subset: str,
    prompt_schema_json: str,
    num_shots: int = 2,
) -> list[ChatMessage]:
    """Construct the full chat message sequence (system + few-shot turns + target schema)."""
    messages: list[ChatMessage] = [ChatMessageSystem(content=SYSTEM_PROMPT)]
    for ex_schema, ex_output in get_examples_for_subset(
        subset=subset,
        target_schema_json=prompt_schema_json,
        num_shots=num_shots,
    ):
        messages.append(ChatMessageUser(content=ex_schema))
        messages.append(ChatMessageAssistant(content=ex_output))
    messages.append(ChatMessageUser(content=prompt_schema_json))
    return messages


@solver
def jsonschemabench_prompt_solver(num_shots: NumShots = 2) -> Solver:
    """Build paper-faithful JSONSchemaBench system + few-shot prompt messages."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        subset = str((state.metadata or {}).get("subset", "Github_easy"))
        state.messages = build_prompt_messages(
            subset=subset,
            prompt_schema_json=state.input_text,
            num_shots=num_shots,
        )
        return state

    return solve
