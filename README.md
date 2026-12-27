# jsonschemabench-eval

**How much of a model’s score comes from the parser?** I ran two models on 1,531 schemas and scored each response twice. The only difference was whether the parser could unwrap a single Markdown code block.

| Model | Raw response must be JSON | One code block also allowed |
| --- | ---: | ---: |
| Gemini 3.5 Flash | 43.9% | 99.2% |
| GPT-4.1 mini | 92.3% | 92.3% |

The models reverse rank. Gemini wrapped 854 responses in code blocks. Use the raw score for an application that parses the response directly, and the second score if the application removes a single wrapper first.

[Check the validation rules](#validation-policy--upstream-bug-fixes) · [Run the evaluation](#quickstart)

## Task and dataset

[Inspect AI](https://inspect.aisi.org.uk/) evaluation for **JSONSchemaBench** ([arXiv:2501.10868v3](https://arxiv.org/abs/2501.10868v3), Geng et al., EPFL / Microsoft Guidance AI), pinned to [`epfl-dlab/JSONSchemaBench@5bd0f464`](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench/tree/5bd0f4640badc6f3f02df796421d21cb0ca0b141) (MIT License).

> **Scope note:** This task (`jsonschemabench_eval`, `v0.1.0`) implements the paper's **LM-only (unconstrained) coverage** setting — evaluating an LLM's native ability to generate JSON conforming to complex real-world JSON schemas from prompt alone. It does **not** benchmark constrained-decoding grammar compilation speed (GCT/TPOT) or provider `response_schema` compilers. By default, `subset="github_emh"` runs `Github_easy` (`577`), `Github_medium` (`586`), and `Github_hard` (`368`) = **1,531 test schemas** (max `55.6 KB`; max `6,091` full-prompt `o200k_base` tokens including 2-shot demonstrations; recommended context `>= 16K` tokens), matching EPFL's official LLM leaderboard and EleutherAI `lm-evaluation-harness`. All 10 named subsets plus `"context_safe"` (`2,296` clean) and `"all"` (`2,852` clean / `2,855` raw) are selectable via `-T subset=...`.

## Quickstart

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra providers
uv run inspect eval jsonschemabench_eval/tasks.py --model openai/gpt-4.1-mini
uv run inspect eval jsonschemabench_eval/tasks.py -T subset=Glaiveai2K --model openai/gpt-4.1-mini
```

## Validation Policy & Upstream Bug Fixes

1. **Non-GPL Draft 2020-12 format checking (`jsonschema[format-nongpl]>=4.25.0`):** Upstream `epfl-dlab/jsonschemabench/core/evaluator.py` and EleutherAI `lm-eval` registered custom `ipv4`, `ipv6`, and `uuid` format checkers without `return True`, causing every valid IPv4, IPv6, and UUID to fail ([EleutherAI#5008](https://github.com/EleutherAI/lm-evaluation-harness/issues/5008)). We use `Draft202012Validator.FORMAT_CHECKER` with `jsonschema[format-nongpl]>=4.25.0` (all 19 standard Draft 2020-12 format checkers, zero GPL dependencies) and assert all 19 checkers are registered at startup. Fixing this upstream checker bug means scores on schemas using `ipv4`/`ipv6`/`uuid` may differ slightly from older published runs. Note: non-standard formats (`int32`, `int64`, `jsonschema`) act as annotations per JSON Schema specification, `email` checks syntax with `@`, `regex` uses Python's `re`, and fractional `multipleOf` uses binary64 floating-point division (`5/1,531` `github_emh` schemas; `7/2,852` across `all`). Legacy Draft-04/07 keywords (`dependencies` on 94 `all` schemas, `additionalItems` on 67) act as annotations under Draft 2020-12; pass `-T draft_mode=declared` to enforce each schema's declared `$schema` draft.
2. **RFC 8259 plus I-JSON-style strict JSON parsing:** Trims only RFC 8259 whitespace (` `, `\t`, `\r`, `\n`; rejects NBSP `\u00a0` and form feed `\f`), rejects unquoted `NaN`/`Infinity`/`-Infinity` ([EleutherAI#5063](https://github.com/EleutherAI/lm-evaluation-harness/issues/5063)), rejects overflow float literals (`1e400`), rejects integers exceeding Python's 4,300-digit string limit, and rejects recursive duplicate object keys (preventing duplicate-key shadowing). Parses raw JSON first, falling back only to a single full-response Markdown code fence parsed by explicit opening/closing delimiter lines (tolerating literal triple backticks inside JSON strings, rejecting surrounding prose and multi-block replies, and avoiding `.strip("json")` corruption of bare `null`). Both primary `schema_compliance` and strict no-fence `raw_schema_compliance` are reported.
3. **Killable isolated validation subprocess:** Each completion is validated inside a one-shot Python subprocess (`[sys.executable, "-P", ".../_worker.py"]` — skipping eager `inspect_ai` imports and cwd `sys.path` injection) with stripped environment variables (zero API keys, no `PYTHONPATH`/`PYTHONHOME`), static bundled `jsonschema_specifications.REGISTRY` blocking outbound `$ref` HTTP requests, a 1 MiB response cap, bounded streaming stdout/stderr reads (`64 KiB` / `8 KiB`), and a hard wall-clock `SIGKILL` timeout (`15.0s` default) against catastrophic regex backtracking (ReDoS).
4. **MIT-clean, zero-leakage prompting:** Uses the paper's exact Figure 3 system prompt (`arXiv:2501.10868v3`, CC BY 4.0) paired with original MIT-licensed domain 2-shot demonstrations verified to have `0` overlap with all `2,855` test schemas (upstream `epfl-dlab/jsonschemabench/core/messages.py` has no license file and overlaps 4 test rows). Note: as in the paper, the system prompt says `"generate a JSON object"` even on the small share of non-object root schemas (`106` array and `36` scalar across `all`).
5. **Known unsatisfiable schemas & duplicate IDs:** Drops the 3 Z3-proven unsatisfiable `calculate_area_*` schemas in `Glaiveai2K/test` by default citing [guidance-ai/jsonschemabench#16](https://github.com/guidance-ai/jsonschemabench/issues/16) (override with `-T exclude_unsatisfiable=false`), avoids Hugging Face's stale `default` config, and disambiguates the 5 duplicated `unique_id`s in `JsonSchemaStore` deterministically (`__2`, `__3`). Note that `github_emh` has no *known* unsatisfiable rows, though absence from issue #16 is not a formal satisfiability proof for all 1,531 schemas.

## Trivial-Answer Compliance Baselines

Because JSONSchemaBench evaluates pure **structural compliance** (not semantic richness), schemas without `required` properties admit trivial values such as `{}`. Every scored sample records `is_trivial_empty` in `Score.metadata` so empty-object compliance is transparent:

| Subset (`test` split) | Rows | `{}` pass | `[]` pass | `null` pass | `""` pass | `0` pass |
|---|---:|---:|---:|---:|---:|---:|
| `Github_easy` | 577 | 31.4% | 12.7% | 6.1% | 5.2% | 5.2% |
| `Github_medium` | 586 | 36.7% | 9.7% | 5.1% | 5.1% | 5.1% |
| `Github_hard` | 368 | 28.0% | 3.5% | 2.4% | 2.4% | 2.4% |
| **`github_emh` (default)** | **1,531** | **32.6%** | **9.3%** | **4.8%** | **4.5%** | **4.5%** |
| `Glaiveai2K` (raw / clean) | 513 / 510 | 1.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| `Snowplow` | 121 | 48.8% | 0.0% | 0.0% | 0.0% | 0.0% |
| `Github_trivial` | 134 | 38.1% | 23.9% | 17.2% | 23.9% | 21.6% |

## Baseline Results (`github_emh`, 1,531 Test Schemas)

Full 1,531-sample Inspect AI runs (`Github_easy` 577 + `Github_medium` 586 + `Github_hard` 368; `temperature=0.0`, `num_shots=2`, `draft_mode="draft202012"`; evaluated on identical task code at commit `d464dbd`, `dirty=False`, `0` sample errors, `0` validation timeouts, `0` `max_tokens` truncations):

| Model | `schema_compliance` | SE | `Github_easy` (577) | `Github_medium` (586) | `Github_hard` (368) | `json_validity` | `raw_schema_compliance` | Trivial empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `google/gemini-3.5-flash` | **99.2%** | 0.2% | **99.7%** | **99.0%** | **98.9%** | **99.9%** | 43.9% | 0.2% (3) |
| `openai/gpt-4.1-mini` | **92.3%** | 0.7% | 97.9% | 93.5% | 81.5% | 99.5% | **92.3%** | 0.8% (12) |

Key observations:
- **Difficulty scaling:** `openai/gpt-4.1-mini` shows a sharp 16.4 pp drop from `Github_easy` (97.9%) to `Github_hard` (81.5%), with 110 schema violations, 7 recursive duplicate-key outputs, and 1 malformed JSON response.
- **Markdown fence sensitivity:** Even with 2-shot unfenced demonstrations, `google/gemini-3.5-flash` wrapped 55.8% of responses (`854/1,531`) in single Markdown code fences; a raw-only parser (`raw_schema_compliance`) would falsely under-score it at 43.9% vs. 99.2% under single-fence extraction.
- **No trivial-object gaming:** Only 0.2%–0.8% of completions were trivial empty values (`{}` / `[]` / `null` / `""` / `0`), far below the 32.6% `{}` compliance ceiling.

## Verification

```bash
uv sync --locked --group dev --extra providers
uv run ruff check
uv run mypy
uv run pytest -v
uvx inspect-evals-lint==0.13.0 --preset single-eval --task jsonschemabench_eval/tasks.py --ignore IEFS005
```

## Citation

```bibtex
@misc{geng2025jsonschemabench,
  title={Generating Structured Outputs from Language Models: Benchmark and Studies},
  author={Saibo Geng and Hudson Cooper and Micha{\l} Moskal and Samuel Jenkins and Julian Berman and Nathan Ranchin and Robert West and Eric Horvitz and Harsha Nori},
  year={2025},
  eprint={2501.10868},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2501.10868}
}
```
