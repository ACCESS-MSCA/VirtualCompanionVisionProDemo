#!/usr/bin/env python3
"""Run saved cases through the real macOS CLI and aggregate metadata-only results."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = ROOT / "Evaluation/Benchmark/cases.json"


def route(sample):
    tools = sample.get("executed_evidence_tools")
    return "unobserved" if tools is None else "+".join(sorted(tools)) or "none"


def summarize(samples):
    if not samples:
        raise ValueError("No samples")
    latencies = sorted(
        sample["timings"]["end_to_end_ms"]
        for sample in samples
        if sample["status"] == "completed" and "end_to_end_ms" in sample.get("timings", {})
    )
    failures = sum(sample["status"] != "completed" for sample in samples)
    return {
        "sample_count": len(samples),
        "latency_sample_count": len(latencies),
        "median_ms": statistics.median(latencies) if latencies else None,
        "p95_ms": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "failure_count": failures,
        "failure_rate": failures / len(samples),
        "route_match_count": sum(sample["route_matches"] for sample in samples),
        "tool_route_counts": dict(sorted(Counter(map(route, samples)).items())),
    }


def run_case(binary, case, image, knowledge, iteration, mode, env, trace_file):
    trace_file.unlink(missing_ok=True)
    command = [str(binary), "--image", str(image), "--knowledge", str(knowledge),
               "--prompt", case["prompt"], "--mood", "off", "--trace-jsonl", str(trace_file)]
    if mode == "offline":
        command += ["--demo", "--demo-route", case["fixture_route"]]
    failure = "process_error"
    try:
        result = subprocess.run(command, env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=120)
        exit_code = result.returncode
    except subprocess.TimeoutExpired:
        exit_code = None
        failure = "process_timeout"
    sample = json.loads(trace_file.read_text()) if trace_file.is_file() else {
        "schema_version": 1, "mode": mode, "revision": env["MOVIO_REVISION"], "status": failure
    }
    if sample["mode"] != mode:
        raise ValueError("CLI trace mode did not match the benchmark mode")
    if exit_code != 0 and sample["status"] == "completed":
        sample["status"] = failure
    expected = sorted(case["expected_tools"])
    sample.update(case_id=case["id"], iteration=iteration, expected_tools=expected,
                  route_matches=sample.get("executed_evidence_tools") == expected,
                  exit_code=exit_code)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True, help="Path to the built movio executable")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--case", action="append", help="Run only these case IDs (repeatable)")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True, help="New metadata JSONL file")
    parser.add_argument("--live", action="store_true", help="Use configured NVIDIA and optional Tavily credentials")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if not args.cli.is_file() or not os.access(args.cli, os.X_OK):
        parser.error("--cli must be an executable file")
    fixture = json.loads(args.cases.read_text())
    cases = fixture["cases"]
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    mode = "live" if args.live else "offline"
    env = os.environ.copy()
    skipped = []
    if args.live:
        if not (env.get("NVIDIA_API_KEY") or env.get("MOVIO_NVIDIA_API_KEY")):
            parser.error("--live requires NVIDIA_API_KEY or MOVIO_NVIDIA_API_KEY")
        if not env.get("MOVIO_TAVILY_API_KEY"):
            skipped = [case["id"] for case in cases if "search_web" in case["expected_tools"]]
            cases = [case for case in cases if case["id"] not in skipped]
    if not cases:
        parser.error("No runnable cases. Web cases in live mode require MOVIO_TAVILY_API_KEY.")
    if "MOVIO_REVISION" not in env:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        env["MOVIO_REVISION"] = revision + ("+dirty" if dirty else "")
    base = args.cases.resolve().parent
    samples = []
    with args.output.open("x", encoding="utf-8") as output, tempfile.TemporaryDirectory() as temp:
        trace_file = Path(temp) / "turn.jsonl"
        for iteration in range(1, args.repetitions + 1):
            for case in cases:
                sample = run_case(args.cli.resolve(), case, base / fixture["image"], base / fixture["knowledge"],
                                  iteration, mode, env, trace_file)
                output.write(json.dumps(sample, sort_keys=True) + "\n")
                output.flush()
                samples.append(sample)
    summaries = {
        case["id"]: {
            "expected_tools": sorted(case["expected_tools"]),
            **summarize([s for s in samples if s["case_id"] == case["id"]]),
        }
        for case in cases
    }
    print(json.dumps({"mode": mode, "revision": env["MOVIO_REVISION"], "skipped_cases": skipped,
                      "overall": summarize(samples), "cases": summaries}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
