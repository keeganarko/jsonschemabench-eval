"""End-to-end Inspect AI eval() tests including multi-subset grouping, 2-epoch safety, and truncation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate

from jsonschemabench_eval.prompts import jsonschemabench_prompt_solver
from jsonschemabench_eval.scorer import jsonschemabench_scorer
from jsonschemabench_eval.tasks import jsonschemabench


def test_task_rejects_invalid_parameters_before_dataset_load() -> None:
    with pytest.raises(ValueError, match="num_shots"):
        jsonschemabench(num_shots=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="draft_mode"):
        jsonschemabench(draft_mode="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="validation_timeout_s"):
        jsonschemabench(validation_timeout_s=0.0)
    with pytest.raises(ValueError, match="validation_timeout_s"):
        jsonschemabench(validation_timeout_s=float("nan"))


def test_e2e_multi_subset_two_epoch_and_truncated_max_tokens(tmp_path: Path) -> None:
    schema_obj = json.dumps(
        {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
            "additionalProperties": False,
        }
    )
    schema_ipv4 = json.dumps({"type": "string", "format": "ipv4"})

    samples = [
        Sample(
            input=schema_obj,
            target=schema_obj,
            id="Github_easy/s1",
            metadata={"subset": "Github_easy", "unique_id": "s1"},
        ),
        Sample(
            input=schema_ipv4,
            target=schema_ipv4,
            id="Github_medium/s2",
            metadata={"subset": "Github_medium", "unique_id": "s2"},
        ),
    ]

    truncated_out = ModelOutput.from_content("mockllm/model", '{"id": ')
    truncated_out.choices[0].stop_reason = "max_tokens"

    # Epoch 1: s1 raw pass, s2 fenced pass. Epoch 2: s1 truncated fail, s2 raw pass.
    mock = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content("mockllm/model", '{"id": 7}'),
            ModelOutput.from_content("mockllm/model", '```json\n"10.0.0.1"\n```'),
            truncated_out,
            ModelOutput.from_content("mockllm/model", '"192.168.0.1"'),
        ],
    )

    task = Task(
        dataset=MemoryDataset(samples=samples, name="test-mini"),
        solver=[jsonschemabench_prompt_solver(num_shots=2), generate()],
        scorer=jsonschemabench_scorer(),
        version="0.1.0",
    )

    logs = inspect_eval(task, model=mock, epochs=2, log_dir=str(tmp_path))
    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success"
    assert log.results is not None

    # Verify truncated_max_tokens metadata tagging on the truncated sample.
    reasons = [
        list((sp.scores or {}).values())[0].metadata.get("failure_reason")  # type: ignore[union-attr]
        for sp in (log.samples or [])
    ]
    assert "truncated_max_tokens" in reasons

    # Verify both pooled and per-subset metrics are emitted across 2 epochs cleanly.
    score_map = {sc.name: sc.metrics for sc in log.results.scores}
    assert "schema_compliance" in score_map
    assert "json_validity" in score_map
    assert "raw_schema_compliance" in score_map
    assert "raw_json_validity" in score_map

    comp = score_map["schema_compliance"]
    assert comp["accuracy"].value == 0.75
    assert "stderr" in comp
    easy_key = next(k for k in comp if k.endswith("Github_easy"))
    med_key = next(k for k in comp if k.endswith("Github_medium"))
    assert comp[easy_key].value == 0.5
    assert comp[med_key].value == 1.0
    assert score_map["raw_schema_compliance"]["mean"].value == 0.5
    assert score_map["json_validity"]["mean"].value == 0.75
