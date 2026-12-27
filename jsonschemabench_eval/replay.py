"""Find the original Inspect runs, revalidate each output and summarize a minimal export."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

from jsonschemabench_eval.dataset import HF_DATASET_REVISION
from jsonschemabench_eval.validator import validate_completion_isolated, verify_validator_runtime

# Task IDs from the upload notice on UKGovernmentBEIS/inspect_evals#3068.
RUNS = {
    "TWBgg93S73TtiHspsBnJRK": "openai/gpt-4.1-mini",
    "n7VudmVaFRf39uKgyGnz4C": "google/gemini-3.5-flash",
}
SIZES = {"Github_easy": 577, "Github_medium": 586, "Github_hard": 368}


def locate(roots: list[Path]) -> dict[str, Path]:
    """Use Inspect headers, so renamed files can still be found."""
    found: dict[str, Path] = {}
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        candidates = [root] if root.is_file() else sorted(root.rglob("*.eval"))
        for file in candidates:
            if not file.is_file() or file.suffix != ".eval":
                continue
            try:
                header = read_eval_log(file, header_only=True)
            except Exception as exc:
                print(f"Cannot read {file} ({type(exc).__name__})", file=sys.stderr)
                continue
            key = header.eval.task_id
            if key not in RUNS:
                continue
            if header.eval.model != RUNS[key]:
                raise ValueError(f"Unexpected model for {key}")
            if key in found and not found[key].samefile(file):
                raise ValueError(f"Multiple copies of {key}. Pass the two exact log paths.")
            found[key] = file
    return found


def summarize(data: dict[str, Any]) -> str:
    """Recount paired flags only. Reading an export cannot certify the source logs."""
    if set(data) != {"revision", "runs", "rows"} or data["revision"] != HF_DATASET_REVISION:
        raise ValueError("Unexpected export format or dataset revision")
    if data["runs"] != RUNS or not isinstance(data["rows"], list):
        raise ValueError("Expected exactly the two original runs")
    seen: set[str] = set()
    sizes: Counter[str] = Counter()
    raw: Counter[str] = Counter()
    allowed: Counter[str] = Counter()
    for row in data["rows"]:
        if set(row) != {"id", *RUNS} or not isinstance(row["id"], str):
            raise ValueError("Unexpected row or missing pair")
        sid = row["id"]
        subset, _, identifier = sid.partition("/")
        if not identifier or sid in seen or subset not in SIZES:
            raise ValueError(f"Invalid or duplicate schema ID {sid}")
        seen.add(sid)
        sizes[subset] += 1
        for key in RUNS:
            flags = row[key]
            if (
                not isinstance(flags, list)
                or len(flags) != 2
                or any(type(f) is not bool for f in flags)
            ):
                raise ValueError(f"Expected two boolean scores for {sid}")
            if flags[0] and not flags[1]:
                raise ValueError(f"Raw pass without wrapper-allowed pass for {sid}")
            raw[key] += flags[0]
            allowed[key] += flags[1]
    if dict(sizes) != SIZES:
        raise ValueError(f"Incomplete subset counts {dict(sizes)}")
    total = len(seen)
    lines = ["model | raw | raw or one JSON fence | additional passes"]
    for key, model in RUNS.items():
        lines.append(
            f"{model} | {raw[key]}/{total} ({raw[key] / total:.1%}) | "
            f"{allowed[key]}/{total} ({allowed[key] / total:.1%}) | {allowed[key] - raw[key]}"
        )
    return "\n".join(lines)


async def regrade(files: dict[str, Path]) -> dict[str, Any]:
    """Check paired targets and saved metrics against fresh in-process orchestration of local workers."""
    verify_validator_runtime()
    targets: dict[str, str] = {}
    rows: dict[str, dict[str, Any]] = {}
    for key, model in RUNS.items():
        log = read_eval_log(files[key], resolve_attachments=True)
        if (
            log.status != "success"
            or log.invalidated
            or log.eval.task_id != key
            or log.eval.model != model
        ):
            raise ValueError(f"Invalid or unsuccessful run {key}")
        metadata = log.eval.metadata or {}
        if (
            metadata.get("dataset_revision") != HF_DATASET_REVISION
            or metadata.get("draft_mode") != "draft202012"
        ):
            raise ValueError(f"Unexpected dataset or draft for {model}")
        samples = log.samples or []
        if len(samples) != sum(SIZES.values()):
            raise ValueError(f"Expected {sum(SIZES.values())} samples for {model}")
        for sample in samples:
            sid = str(sample.id)
            if (
                sample.epoch != 1
                or sample.error
                or sample.invalidation
                or not isinstance(sample.target, str)
            ):
                raise ValueError(f"Unusable sample {sid}")
            row = rows.setdefault(sid, {"id": sid})
            digest = hashlib.sha256(sample.target.encode()).hexdigest()
            if key in row or targets.setdefault(sid, digest) != digest:
                raise ValueError(f"Duplicate or changed schema {sid}")
            scores = [
                s.value
                for s in (sample.scores or {}).values()
                if isinstance(s.value, dict)
                and "raw_schema_compliance" in s.value
                and "schema_compliance" in s.value
            ]
            if len(scores) != 1:
                raise ValueError(f"Expected one paired score for {sid}")
            result = await validate_completion_isolated(
                sample.target, sample.output.completion or ""
            )
            flags = [result.raw_schema_compliant, result.schema_compliant]
            saved = [scores[0]["raw_schema_compliance"], scores[0]["schema_compliance"]]
            if result.failure_reason == "validation_timeout" or flags != saved:
                raise ValueError(f"Replay differs for {model} on {sid}")
            row[key] = flags
    return {"revision": HF_DATASET_REVISION, "runs": RUNS, "rows": [rows[s] for s in sorted(rows)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Local folders or .eval files")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--export", type=Path, help="Regrade both logs and create a new JSON file")
    action.add_argument("--summary", type=Path, help="Recount previously exported scores")
    args = parser.parse_args()
    if args.summary:
        print(summarize(json.loads(args.summary.read_text(encoding="utf-8"))))
        return
    files = locate(args.paths or [Path.cwd()])
    for key, model in RUNS.items():
        print(f"{model} ({key}) — {files.get(key, 'missing')}")
    if set(files) != set(RUNS):
        parser.error("Both original logs are required. No scores computed.")
    if args.export:
        data = asyncio.run(regrade(files))
        result = summarize(data)
        with args.export.open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2, ensure_ascii=False)
            out.write("\n")
        print(result)


if __name__ == "__main__":
    main()
