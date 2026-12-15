"""Isolate decode hotspots at short and long KV contexts on one reserved GPU."""

import argparse
import json
import os
import time
from pathlib import Path

from analyze import trace_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("GPU_GUARD_EXECUTION"):
        raise RuntimeError("Requires a GPU queue reservation")
    args.root.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    from verl.trainer.evaluation.offline import OfflineCheckpointEngine, OfflineGenerationConfig

    repo = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    source = repo / "runs/checkpoint-accuracy-20261128-bsud-quicksilver-glrm-7/unweighted-update480"
    questions = json.loads((source / "questions.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(source / "model", local_files_only=True)
    trace_root = args.root / "engine"
    tick = time.monotonic()
    engine = OfflineCheckpointEngine(
        source / "model",
        tokenizer,
        OfflineGenerationConfig(max_num_seqs=64, max_num_batched_tokens=8192, request_window=128),
        profiler_config=dict(
            profiler="torch",
            torch_profiler_dir=str(trace_root.resolve()),
            torch_profiler_with_stack=False,
            torch_profiler_record_shapes=True,
            delay_iterations=5,
            max_iterations=5,
        ),
    )
    result = dict(
        startup_seconds=time.monotonic() - tick,
        cases={},
        accuracy_samples=False,
        note="Synthetic padding; 48 requests, 256 forced output tokens. Original accuracy inputs untouched.",
    )
    for context in (256, 12288):

        def requests(context=context):
            for i, question in enumerate(questions[:48]):
                ids = question["prompt_ids"]
                ids = ids[:context] + [1000 + i] * max(0, context - len(ids))
                yield (
                    str(i),
                    i,
                    ids,
                    dict(max_tokens=256, min_tokens=256, ignore_eos=True, temperature=1, top_p=0.95, seed=42 + i),
                )

        rounds = []
        for _ in range(2):
            tick = time.monotonic()
            outputs = list(engine.generate(requests()))
            seconds = time.monotonic() - tick
            tokens = sum(len(pred.token_ids) for _, pred in outputs)
            assert len(outputs) == 48 and tokens == 48 * 256
            rounds.append(dict(seconds=seconds, tokens=tokens, tokens_per_second=tokens / seconds))
        before = set(trace_root.glob("*.gz"))
        engine.llm.start_profile()
        list(engine.generate(requests()))
        engine.llm.stop_profile()
        traces = set(trace_root.glob("*.gz")) - before
        assert len(traces) == 1
        case = dict(rounds=rounds, trace=trace_metrics(traces.pop()))
        result["cases"][str(context)] = case
        (args.root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(dict(context=context, **case)), flush=True)


if __name__ == "__main__":
    main()
