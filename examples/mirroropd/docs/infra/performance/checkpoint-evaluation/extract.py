"""Explicitly extract raw profile evidence; plotting never reads traces or logs."""

import argparse
import json
import re
from pathlib import Path

from analyze import trace_metrics


def extract(source, output, *, trace=None, engine_log=None, refresh_case_traces=False):
    record = json.loads(source.read_text())
    if trace is not None:
        record["trace"] = trace_metrics(trace)
    if refresh_case_traces:
        for case in record["cases"].values():
            case["trace"] = trace_metrics(Path(case["trace"]["source"]))
    if engine_log is not None:
        pattern = r"INFO \d+-\d+ (\d+):(\d+):(\d+).*GPU KV cache usage: ([\d.]+)%"
        samples = []
        for match in re.finditer(pattern, engine_log.read_text()):
            h, m, s = map(int, match.group(1, 2, 3))
            samples.append(dict(seconds=h * 3600 + m * 60 + s, percent=float(match.group(4))))
        if not samples:
            raise ValueError("No cache statistics in the explicitly selected log")
        origin = samples[0]["seconds"]
        record["cache_samples"] = [r | dict(seconds=(r["seconds"] - origin) % 86400) for r in samples]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--engine-log", type=Path)
    parser.add_argument("--refresh-case-traces", action="store_true")
    args = parser.parse_args()
    extract(
        args.source,
        args.output,
        trace=args.trace,
        engine_log=args.engine_log,
        refresh_case_traces=args.refresh_case_traces,
    )


if __name__ == "__main__":
    main()
