"""Pinned Hugging Face dataset loader for JSONSchemaBench (arXiv:2501.10868)."""

from __future__ import annotations

import json
from collections import Counter
from functools import partial
from typing import Any, Literal

from inspect_ai.dataset import Dataset, MemoryDataset, Sample, hf_dataset

HF_DATASET_PATH = "epfl-dlab/JSONSchemaBench"
HF_DATASET_REVISION = "5bd0f4640badc6f3f02df796421d21cb0ca0b141"

NAMED_SUBSETS: tuple[str, ...] = (
    "Github_trivial",
    "Github_easy",
    "Github_medium",
    "Github_hard",
    "Github_ultra",
    "Glaiveai2K",
    "JsonSchemaStore",
    "Kubernetes",
    "Snowplow",
    "WashingtonPost",
)

# Exact test-split counts at pinned revision 5bd0f4640badc6f3f02df796421d21cb0ca0b141.
EXPECTED_RAW_TEST_COUNTS: dict[str, int] = {
    "Github_trivial": 134,
    "Github_easy": 577,
    "Github_medium": 586,
    "Github_hard": 368,
    "Github_ultra": 50,
    "Glaiveai2K": 513,
    "JsonSchemaStore": 148,
    "Kubernetes": 320,
    "Snowplow": 121,
    "WashingtonPost": 38,
}

# Subset presets. We intentionally never load HF's stale "default" config (2,867 rows),
# which predates EPFL's March 31, 2025 removal of oversized Github_easy/medium/hard rows.
SUBSET_PRESETS: dict[str, tuple[str, ...]] = {
    # Exact parity with EPFL's official LLM leaderboard & EleutherAI lm-eval (1,531 rows).
    "github_emh": ("Github_easy", "Github_medium", "Github_hard"),
    # Multi-domain subsets where every test schema is <= 76 KB (~19K tokens) (2,296 clean rows).
    "context_safe": (
        "Github_trivial",
        "Github_easy",
        "Github_medium",
        "Github_hard",
        "Glaiveai2K",
        "Snowplow",
    ),
    # All 10 named subsets (2,852 clean / 2,855 raw; includes 1.28 MB Kubernetes and 6.79 MB
    # JsonSchemaStore schemas that exceed standard LLM context windows).
    "all": NAMED_SUBSETS,
}

SubsetName = Literal[
    "github_emh",
    "context_safe",
    "all",
    "Github_trivial",
    "Github_easy",
    "Github_medium",
    "Github_hard",
    "Github_ultra",
    "Glaiveai2K",
    "JsonSchemaStore",
    "Kubernetes",
    "Snowplow",
    "WashingtonPost",
]

_ISSUE_16_URL = "https://github.com/guidance-ai/jsonschemabench/issues/16"

# Z3-proven unsatisfiable schemas in Glaiveai2K documented upstream in
# guidance-ai/jsonschemabench#16. Each parent `required` list demands every shape's
# measurement keys while `oneOf` demands exactly one shape branch, leaving zero
# satisfying JSON documents. Of the 13 affected Glaiveai2K schemas across all splits,
# 3 appear in the test split.
KNOWN_BROKEN_SAMPLES: dict[str, str] = {
    "Glaiveai2K/calculate_area_f88fb53c": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_2f92f3ea": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_d402e1cc": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_95058385": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_4493ae68": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_f8e04f89": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_8db9d7ff": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_6fd20e8d": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_e8f1513d": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_43c11cd0": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_3a8a9f78": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_92ac029d": _ISSUE_16_URL,
    "Glaiveai2K/calculate_area_e6818129": _ISSUE_16_URL,
}


def resolve_subsets(subset: str) -> tuple[str, ...]:
    """Resolve a subset preset or individual subset name to an ordered tuple of HF configs."""
    if subset in SUBSET_PRESETS:
        return SUBSET_PRESETS[subset]
    if subset in EXPECTED_RAW_TEST_COUNTS:
        return (subset,)
    valid = ", ".join((*SUBSET_PRESETS.keys(), *NAMED_SUBSETS))
    raise ValueError(f"Unknown subset {subset!r}. Expected one of: {valid}")


def drop_known_broken(
    samples: list[Sample],
    *,
    broken: dict[str, str],
) -> list[Sample]:
    """Filter out Z3-proven unsatisfiable schemas reported upstream.

    Args:
        samples: Samples to filter.
        broken: Mapping of `Sample.id` to upstream issue URL documenting the defect.
    """
    return [sample for sample in samples if str(sample.id) not in broken]


def record_to_sample(record: dict[str, Any], *, subset_name: str = "Github_easy") -> Sample:
    """Convert a Hugging Face JSONSchemaBench record into an Inspect AI `Sample`."""
    raw_schema = str(record["json_schema"])
    unique_id = str(record["unique_id"])
    # Serialize compactly via json.dumps(json.loads(...)) to match upstream
    # epfl-dlab/jsonschemabench/core/messages.py line 38 verbatim.
    parsed_schema = json.loads(raw_schema)
    prompt_schema = json.dumps(parsed_schema)
    declared_draft = (
        parsed_schema.get("$schema")
        if isinstance(parsed_schema, dict) and isinstance(parsed_schema.get("$schema"), str)
        else None
    )
    return Sample(
        input=prompt_schema,
        target=raw_schema,
        id=f"{subset_name}/{unique_id}",
        metadata={
            "subset": subset_name,
            "unique_id": unique_id,
            "declared_draft": declared_draft,
            "raw_schema_chars": len(raw_schema),
            "prompt_schema_chars": len(prompt_schema),
        },
    )


def _assign_unique_ids(samples: list[Sample], subset_name: str) -> list[Sample]:
    """Ensure deterministic collision-free Sample IDs within a subset.

    JsonSchemaStore contains 5 duplicated upstream `unique_id` values (7 surplus rows).
    We preserve `subset/unique_id` for the first occurrence and append `__2`, `__3`, etc.
    for subsequent occurrences in dataset order.
    """
    seen: Counter[str] = Counter()
    deduped: list[Sample] = []
    for row_index, sample in enumerate(samples):
        meta = dict(sample.metadata or {})
        unique_id = str(meta["unique_id"])
        base_id = f"{subset_name}/{unique_id}"
        seen[base_id] += 1
        final_id = base_id if seen[base_id] == 1 else f"{base_id}__{seen[base_id]}"
        meta["row_index"] = row_index
        deduped.append(
            Sample(
                input=sample.input,
                target=sample.target,
                id=final_id,
                metadata=meta,
            )
        )
    return deduped


def load_jsonschemabench_dataset(
    subset: SubsetName = "github_emh",
    *,
    exclude_unsatisfiable: bool = True,
) -> Dataset:
    """Load the pinned JSONSchemaBench test split for one or more subsets.

    Args:
        subset: Preset (`"github_emh"`, `"context_safe"`, `"all"`) or any of the 10
            named Hugging Face subset configs.
        exclude_unsatisfiable: If True (default), drop the Z3-proven unsatisfiable
            `calculate_area_*` schemas from `Glaiveai2K` (guidance-ai/jsonschemabench#16).

    Returns:
        An Inspect AI `MemoryDataset` with deterministic collision-free sample IDs and
        `metadata["subset"]` populated for per-subset grouped metrics.
    """
    subset_names = resolve_subsets(subset)
    all_samples: list[Sample] = []

    for sub in subset_names:
        ds = hf_dataset(
            path=HF_DATASET_PATH,
            name=sub,
            split="test",
            revision=HF_DATASET_REVISION,
            trust=False,
            sample_fields=partial(record_to_sample, subset_name=sub),
        )
        raw_samples = list(ds)
        expected = EXPECTED_RAW_TEST_COUNTS[sub]
        if len(raw_samples) != expected:
            raise RuntimeError(
                f"Unexpected row count for {HF_DATASET_PATH}/{sub}@{HF_DATASET_REVISION}: "
                f"got {len(raw_samples)}, expected {expected}"
            )
        subset_samples = _assign_unique_ids(raw_samples, sub)
        if exclude_unsatisfiable:
            subset_samples = drop_known_broken(subset_samples, broken=KNOWN_BROKEN_SAMPLES)
        all_samples.extend(subset_samples)

    return MemoryDataset(
        samples=all_samples,
        name=f"jsonschemabench:{subset}",
        location=f"hf://{HF_DATASET_PATH}@{HF_DATASET_REVISION}",
    )
