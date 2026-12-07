"""Publish a running trainer's complete local metric records through an online SDK run."""

import argparse
import json
import time
from pathlib import Path

from omegaconf import OmegaConf

from verl.utils.tracking import _SwanlabMetricAdapter


def main():
    import swanlab

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--wait-for-start", action="store_true", help="Initialize online tracking only after metrics exist"
    )
    args = parser.parse_args()
    root = args.run.resolve()
    config = OmegaConf.to_container(OmegaConf.load(root / "config.yaml"), resolve=True)
    trainer = config["trainer"]
    if args.wait_for_start:
        while not (root / "metrics.jsonl").exists():
            status_path = root.parent / "campaign-status.json"
            if status_path.exists() and json.loads(status_path.read_text()).get("state") == "failed":
                return
            time.sleep(10)
    receipt = root / "swanlab-online.json"
    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
    run = swanlab.init(
        project=trainer["project_name"],
        name=trainer["experiment_name"],
        mode="online",
        on_online_error="raise",
        id=previous.get("run_id"),
        resume="allow",
        log_dir=str(root / "swanlab-online"),
        config=config,
    )
    state = dict(run_id=run.id, mode="online", started=time.time(), source=str(root / "metrics.jsonl"))
    receipt.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state), flush=True)
    adapter = _SwanlabMetricAdapter(swanlab, trainer.get("swanlab_metrics", {}))
    offset = 0
    while True:
        metrics = root / "metrics.jsonl"
        if metrics.exists():
            with metrics.open() as stream:
                stream.seek(offset)
                while True:
                    line = stream.readline()
                    if not line.endswith("\n"):
                        break
                    record = json.loads(line)
                    adapter.log(record["data"], record["step"])
                    offset = stream.tell()
                    state.update(last_step=record["step"], offset=offset, time=time.time())
            receipt.write_text(json.dumps(state, indent=2) + "\n")
        status_path = root.parent / "campaign-status.json"
        failed = status_path.exists() and json.loads(status_path.read_text()).get("state") == "failed"
        if (root / "training-completed.json").exists() or failed:
            swanlab.finish()
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
