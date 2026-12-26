"""Unit and corpus-gate tests for JSONSchemaBench dataset loading and leakage guards."""

from __future__ import annotations

import json
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from jsonschema_specifications import REGISTRY
from referencing.jsonschema import DRAFT202012

from jsonschemabench_eval._worker import evaluate_payload
from jsonschemabench_eval.dataset import (
    EXPECTED_RAW_TEST_COUNTS,
    HF_DATASET_PATH,
    HF_DATASET_REVISION,
    KNOWN_BROKEN_SAMPLES,
    NAMED_SUBSETS,
    drop_known_broken,
    load_jsonschemabench_dataset,
    record_to_sample,
    resolve_subsets,
)
from jsonschemabench_eval.prompts import (
    DOMAIN_EXAMPLES_BY_GROUP,
    FALLBACK_EXAMPLES,
    build_prompt_messages,
    canonical_schema_key,
    get_examples_for_subset,
)
from jsonschemabench_eval.validator import verify_validator_runtime


def _collect_refs(obj: Any, out: list[str]) -> None:
    if isinstance(obj, dict):
        ref = obj.get("$ref")
        if isinstance(ref, str):
            out.append(ref)
        for val in obj.values():
            _collect_refs(val, out)
    elif isinstance(obj, list):
        for val in obj:
            _collect_refs(val, out)


def test_record_to_sample_and_drop_known_broken() -> None:
    raw = {
        "unique_id": "o54984",
        "json_schema": (
            '{\n  "$schema": "http://json-schema.org/draft-04/schema#",\n'
            '  "type": "array",\n  "items": {"type": "string"}\n}'
        ),
    }
    sample = record_to_sample(raw, subset_name="Github_easy")
    assert sample.id == "Github_easy/o54984"
    assert sample.target == raw["json_schema"]
    assert json.loads(str(sample.input)) == json.loads(raw["json_schema"])
    assert (sample.metadata or {})["subset"] == "Github_easy"
    assert (sample.metadata or {})["declared_draft"] == "http://json-schema.org/draft-04/schema#"

    unsat_sample = record_to_sample(
        {"unique_id": "calculate_area_3a8a9f78", "json_schema": '{"type": "object"}'},
        subset_name="Glaiveai2K",
    )
    filtered = drop_known_broken([sample, unsat_sample], broken=KNOWN_BROKEN_SAMPLES)
    assert [s.id for s in filtered] == ["Github_easy/o54984"]


def test_resolve_subsets_presets_and_validation() -> None:
    assert resolve_subsets("github_emh") == ("Github_easy", "Github_medium", "Github_hard")
    assert len(resolve_subsets("context_safe")) == 6
    assert resolve_subsets("all") == NAMED_SUBSETS
    assert resolve_subsets("Snowplow") == ("Snowplow",)
    with pytest.raises(ValueError, match="Unknown subset"):
        resolve_subsets("default")


def test_all_prompt_demonstrations_self_validate() -> None:
    verify_validator_runtime()
    all_examples = [
        ex for group in DOMAIN_EXAMPLES_BY_GROUP.values() for ex in group
    ] + list(FALLBACK_EXAMPLES)
    assert len(all_examples) == 14
    for schema_str, output_str in all_examples:
        schema = json.loads(schema_str)
        output = json.loads(output_str)
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(
            schema,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
            registry=REGISTRY,
        )
        validator.validate(output)


def test_few_shot_leakage_guard_substitutes_colliding_schema() -> None:
    github_ex0_schema = DOMAIN_EXAMPLES_BY_GROUP[
        ("Github_easy", "Github_hard", "Github_medium", "Github_trivial", "Github_ultra")
    ][0][0]
    chosen = get_examples_for_subset("Github_easy", github_ex0_schema, num_shots=2)
    assert len(chosen) == 2
    target_key = canonical_schema_key(github_ex0_schema)
    for ex_schema, _ in chosen:
        assert canonical_schema_key(ex_schema) != target_key


def test_build_prompt_messages_role_alternation() -> None:
    schema = '{"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}'
    msgs0 = build_prompt_messages("Github_easy", schema, num_shots=0)
    assert [m.role for m in msgs0] == ["system", "user"]
    msgs2 = build_prompt_messages("Github_easy", schema, num_shots=2)
    assert [m.role for m in msgs2] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs2[-1].content == schema


def test_full_github_emh_corpus_compile_refs_and_zero_leakage() -> None:
    ds = load_jsonschemabench_dataset("github_emh")
    assert ds.location == f"hf://{HF_DATASET_PATH}@{HF_DATASET_REVISION}"
    expected_total = (
        EXPECTED_RAW_TEST_COUNTS["Github_easy"]
        + EXPECTED_RAW_TEST_COUNTS["Github_medium"]
        + EXPECTED_RAW_TEST_COUNTS["Github_hard"]
    )
    assert len(ds) == expected_total == 1531
    ids = [str(s.id) for s in ds]
    assert len(ids) == len(set(ids))

    # Full-corpus preflight across all 1,531 default schemas:
    # 1. Zero few-shot leakage.
    # 2. Zero compile / validation errors under both draft202012 and declared modes.
    # 3. Every `$ref` resolves offline via static jsonschema_specifications.REGISTRY.
    for sample in ds:
        subset = str((sample.metadata or {})["subset"])
        sample_key = canonical_schema_key(str(sample.input))
        for ex_schema, _ in get_examples_for_subset(subset, str(sample.input), num_shots=2):
            assert canonical_schema_key(ex_schema) != sample_key

        res_2020 = evaluate_payload(
            {"schema": str(sample.target), "completion": "{}", "draft_mode": "draft202012"}
        )
        assert res_2020["ok"] is True, f"{sample.id} draft202012 failed: {res_2020}"

        res_decl = evaluate_payload(
            {"schema": str(sample.target), "completion": "{}", "draft_mode": "declared"}
        )
        assert res_decl["ok"] is True, f"{sample.id} declared failed: {res_decl}"

        schema_obj = json.loads(str(sample.target))
        refs: list[str] = []
        _collect_refs(schema_obj, refs)
        if refs:
            resolver = REGISTRY.resolver_with_root(DRAFT202012.create_resource(schema_obj))
            for ref in set(refs):
                resolver.lookup(ref)


def test_glaiveai2k_drops_three_unsatisfiable_rows_by_default() -> None:
    ds_clean = load_jsonschemabench_dataset("Glaiveai2K", exclude_unsatisfiable=True)
    ds_raw = load_jsonschemabench_dataset("Glaiveai2K", exclude_unsatisfiable=False)
    assert len(ds_raw) == 513
    assert len(ds_clean) == 510
    clean_ids = {str(s.id) for s in ds_clean}
    assert clean_ids.isdisjoint(KNOWN_BROKEN_SAMPLES.keys())


def test_jsonschemastore_deduplicates_colliding_unique_ids() -> None:
    ds = load_jsonschemabench_dataset("JsonSchemaStore")
    assert len(ds) == 148
    ids = [str(s.id) for s in ds]
    assert len(ids) == len(set(ids))
    assert any(sid.endswith("__2") for sid in ids)
    assert any(sid.endswith("__3") for sid in ids)
