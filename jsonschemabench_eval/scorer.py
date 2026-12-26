"""Epoch-safe multi-metric Inspect AI scorer for JSONSchemaBench."""

from __future__ import annotations

from inspect_ai.scorer import (
    Score,
    Scorer,
    Target,
    accuracy,
    grouped,
    mean,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState

from jsonschemabench_eval.validator import (
    DEFAULT_VALIDATION_TIMEOUT_S,
    DraftMode,
    validate_completion_isolated,
)


@scorer(
    metrics={
        "schema_compliance": [
            accuracy(),
            stderr(),
            grouped(accuracy(), "subset", all=False),
        ],
        "json_validity": [mean()],
        "raw_schema_compliance": [mean()],
        "raw_json_validity": [mean()],
    }
)
def jsonschemabench_scorer(
    draft_mode: DraftMode = "draft202012",
    validation_timeout_s: float = DEFAULT_VALIDATION_TIMEOUT_S,
) -> Scorer:
    """Score model completions for RFC 8259 JSON validity and JSON Schema compliance.

    Reports four built-in epoch-safe metrics:
      - `schema_compliance`: Primary metric (raw or single full-response fenced JSON
        validated against the target schema under `draft_mode` with format checking),
        with pooled accuracy, pooled stderr, and per-subset accuracy.
      - `json_validity`: Fraction of outputs containing valid strict RFC 8259 JSON
        (raw or single full-response fenced block).
      - `raw_schema_compliance`: Strict schema compliance with zero markdown fencing.
      - `raw_json_validity`: Strict JSON validity with zero markdown fencing.
    """

    async def score(state: TaskState, target: Target) -> Score:
        schema_raw = target.text
        completion = state.output.completion or ""
        stop_reason = str(state.output.stop_reason) if state.output.stop_reason else None

        result = await validate_completion_isolated(
            schema_raw=schema_raw,
            completion=completion,
            draft_mode=draft_mode,
            timeout_s=validation_timeout_s,
        )

        # Record truncated generations cleanly without inflating compliance.
        failure_reason = result.failure_reason
        if not result.schema_compliant and stop_reason == "max_tokens" and failure_reason in (
            "invalid_json",
            "empty_output",
        ):
            failure_reason = "truncated_max_tokens"

        explanation = (
            f"compliant ({result.extraction})"
            if result.schema_compliant
            else f"{failure_reason or 'noncompliant'}: {result.error_detail or ''}".strip(": ")
        )

        return Score(
            value={
                "schema_compliance": 1.0 if result.schema_compliant else 0.0,
                "json_validity": 1.0 if result.json_valid else 0.0,
                "raw_schema_compliance": 1.0 if result.raw_schema_compliant else 0.0,
                "raw_json_validity": 1.0 if result.raw_json_valid else 0.0,
            },
            answer=completion[:500],
            explanation=explanation,
            metadata={
                "subset": (state.metadata or {}).get("subset"),
                "unique_id": (state.metadata or {}).get("unique_id"),
                "extraction": result.extraction,
                "failure_reason": failure_reason,
                "stop_reason": stop_reason,
                "is_trivial_empty": result.is_trivial_empty,
                "draft_mode": draft_mode,
                "validator_draft": result.validator_draft,
            },
        )

    return score
