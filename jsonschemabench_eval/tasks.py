"""Inspect AI task definition for JSONSchemaBench (arXiv:2501.10868)."""

from __future__ import annotations

import math

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

from jsonschemabench_eval.dataset import (
    HF_DATASET_PATH,
    HF_DATASET_REVISION,
    SubsetName,
    load_jsonschemabench_dataset,
)
from jsonschemabench_eval.prompts import (
    NumShots,
    jsonschemabench_prompt_solver,
)
from jsonschemabench_eval.scorer import jsonschemabench_scorer
from jsonschemabench_eval.validator import (
    DEFAULT_VALIDATION_TIMEOUT_S,
    DraftMode,
    verify_validator_runtime,
)

TASK_VERSION = "0.1.0"


@task
def jsonschemabench(
    subset: SubsetName = "github_emh",
    num_shots: NumShots = 2,
    draft_mode: DraftMode = "draft202012",
    exclude_unsatisfiable: bool = True,
    validation_timeout_s: float = DEFAULT_VALIDATION_TIMEOUT_S,
) -> Task:
    """JSONSchemaBench — unconstrained (LM-only) structured-output compliance benchmark.

    Implements the LM-only (unconstrained) coverage evaluation from JSONSchemaBench
    (Geng et al., 2025, arXiv:2501.10868v3) against pinned Hugging Face dataset
    `epfl-dlab/JSONSchemaBench@5bd0f4640badc6f3f02df796421d21cb0ca0b141` (MIT License).

    Scope & comparability:
      - Default `subset="github_emh"` evaluates `Github_easy` (577), `Github_medium`
        (586), and `Github_hard` (368) = **1,531 test schemas** (max 55.6 KB, max
        6,091 full-prompt `o200k_base` tokens; recommended model context `>= 16K`),
        matching EPFL's official LLM leaderboard and EleutherAI `lm-evaluation-harness`.
        All 10 named subsets plus `"context_safe"` (2,296 clean) and `"all"` (2,852
        clean / 2,855 raw) are selectable via `-T subset=...`.
      - Measures **unconstrained LM-only JSON schema compliance**, not constrained-decoding
        grammar compilation efficiency (GCT/TPOT) or provider `response_schema` APIs.
      - Fixes three upstream evaluation bugs found in prior implementations: broken
        `ipv4`/`ipv6`/`uuid` format checkers returning `None` (uses non-GPL
        `jsonschema[format-nongpl]>=4.25.0` Draft 2020-12 `FORMAT_CHECKER` with startup
        assertion), RFC 8259 + I-JSON-style strict parsing (rejecting unquoted
        `NaN`/`Infinity`, `1e400` overflow, non-RFC whitespace, and duplicate object
        keys), and MIT-clean zero-leakage 2-shot demonstrations.
      - Validation executes inside a killable isolated subprocess (`-P _worker.py`)
        with bounded streaming reads and static `jsonschema_specifications.REGISTRY`
        blocking outbound `$ref` resolution.

    Args:
        subset: Dataset subset or preset (`"github_emh"` default, `"context_safe"`,
            `"all"`, or any of the 10 named Hugging Face subsets).
        num_shots: Number of in-context demonstrations (`0`, `1`, or `2`; default `2`).
        draft_mode: Validator draft (`"draft202012"` default per paper Section 5.1, or
            `"declared"` to honor each schema's `$schema` keyword).
        exclude_unsatisfiable: Drop the 3 Z3-proven unsatisfiable `Glaiveai2K` test
            schemas (`guidance-ai/jsonschemabench#16`; default `True`).
        validation_timeout_s: Per-sample hard wall-clock timeout in seconds for the
            isolated schema validator subprocess (default `15.0`).
    """
    if num_shots not in (0, 1, 2):
        raise ValueError(f"num_shots must be 0, 1, or 2; got {num_shots!r}")
    if draft_mode not in ("draft202012", "declared"):
        raise ValueError(f"draft_mode must be 'draft202012' or 'declared'; got {draft_mode!r}")
    if not math.isfinite(validation_timeout_s) or validation_timeout_s <= 0:
        raise ValueError(
            f"validation_timeout_s must be a finite positive number; got {validation_timeout_s!r}"
        )

    verify_validator_runtime()
    dataset = load_jsonschemabench_dataset(
        subset=subset,
        exclude_unsatisfiable=exclude_unsatisfiable,
    )

    return Task(
        dataset=dataset,
        solver=[
            jsonschemabench_prompt_solver(num_shots=num_shots),
            generate(),
        ],
        scorer=jsonschemabench_scorer(
            draft_mode=draft_mode,
            validation_timeout_s=validation_timeout_s,
        ),
        config=GenerateConfig(temperature=0.0),
        version=TASK_VERSION,
        metadata={
            "paper_arxiv": "https://arxiv.org/abs/2501.10868v3",
            "dataset_repo": HF_DATASET_PATH,
            "dataset_revision": HF_DATASET_REVISION,
            "subset": subset,
            "num_shots": num_shots,
            "draft_mode": draft_mode,
            "exclude_unsatisfiable": exclude_unsatisfiable,
        },
    )
