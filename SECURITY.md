# Security Policy

## Threat Model & Isolation

`jsonschemabench-eval` evaluates untrusted LLM text generations against real-world JSON schemas from `epfl-dlab/JSONSchemaBench` (`arXiv:2501.10868v3`).

Model outputs are **never** passed to `eval()`, `exec()`, or a shell. All JSON parsing and schema validation execute inside a dedicated, one-shot isolated Python subprocess (`jsonschemabench_eval/_worker.py`) with:

- **Fixed constant argv (`shell=False`, safe path mode `-P`):** `[sys.executable, "-P", "<pkg>/jsonschemabench_eval/_worker.py"]` invoked via `asyncio.create_subprocess_exec`, preventing current-working-directory `sys.path` shadowing and skipping eager `inspect_ai` imports inside the worker.
- **Sanitized minimal environment:** API keys, `PYTHONPATH`, `PYTHONHOME`, and unrelated host environment variables are stripped before spawning the worker (`PYTHONNOUSERSITE=1`).
- **Hard wall-clock kill (`validation_timeout_s`, default `15.0s`):** Protects the evaluation loop against catastrophic regex backtracking (ReDoS) or deeply nested schema blowups. Timed-out workers are forcefully killed (`SIGKILL`) and reaped cleanly with `asyncio.shield`.
- **Bounded payload and stream reads:** Candidate responses larger than 1 MiB are rejected before spawning a worker; worker diagnostics are truncated at source (`<= 300` chars); parent stdout (`64 KiB`) and stderr (`8 KiB`) reads are incrementally bounded while streaming and kill/reap the worker immediately on overflow.
- **No outbound `$ref` resolution:** Validation uses the static bundled `jsonschema_specifications.REGISTRY` with no remote retrieve hook, ensuring schemas cannot trigger SSRF or outbound HTTP requests.
- **Pinned, non-executable dataset assets:** Hugging Face datasets are loaded from pinned commit SHA `5bd0f4640badc6f3f02df796421d21cb0ca0b141` with `trust=False`.

## Reporting Issues

Please report security concerns via GitHub Issues on `keeganarko/jsonschemabench-eval`.
