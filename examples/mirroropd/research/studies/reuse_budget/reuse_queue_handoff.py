# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Wait for an existing arm to commit, then release only its stopped coordinator."""

import argparse
import json
import time
from pathlib import Path

import psutil

from .reuse_handoff import matched


def verify(root, arm, expected):
    run = root / arm
    checkpoint = (
        run / "checkpoints" / f"global_step_{int((run / 'checkpoints/latest_checkpointed_iteration.txt').read_text())}"
    )
    if json.loads((checkpoint / "trainer_state.json").read_text())["actor_optimizer_step"] != expected:
        raise RuntimeError("Handoff checkpoint has wrong optimizer progress")
    for kind in ("model", "optim", "extra_state"):
        if len(list((checkpoint / "actor").glob(f"{kind}_world_size*"))) != 8:
            raise RuntimeError(f"Incomplete handoff checkpoint: {kind}")
    for name in ("data.pt", "reuse_control.json"):
        if not (checkpoint / name).is_file():
            raise RuntimeError(f"Missing recovery state: {name}")
    manifest = json.loads((run / f"evaluation-256-64/events/outer-{expected:03d}/manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["metadata"]["coverage"]["valid_rows"] != 320:
        raise RuntimeError("Final heldout coverage incomplete")


def wait(root):
    path = root / "sweep-priority-handoff.json"
    state = json.loads(path.read_text())
    coordinator = matched(state["coordinator"])
    if coordinator is None or coordinator.status() != psutil.STATUS_STOPPED:
        raise RuntimeError("Handoff requires the original stopped coordinator")
    try:
        while True:
            trainer = matched(state["trainer"])
            if trainer is None:
                raise RuntimeError("Trainer vanished without a recoverable exit status")
            if trainer.status() == psutil.STATUS_ZOMBIE:
                fields = Path(f"/proc/{trainer.pid}/stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[49]) != 0:
                    raise RuntimeError(f"Trainer failed with wait status {fields[49]}")
                break
            time.sleep(15)
        verify(root, state["arm"], state["expected_update"])
        (root / state["arm"] / "training-completed.json").write_text(
            json.dumps({"updates": state["expected_update"], "time": time.time()}) + "\n"
        )
        state.update(state="ready", time=time.time())
    except BaseException as exc:
        state.update(state="failed", error=repr(exc), time=time.time())
        raise
    finally:
        path.write_text(json.dumps(state, indent=2) + "\n")
        # The guardian still owns Ray children and performs all-eight reclamation.
        coordinator.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    wait(args.root.resolve())


if __name__ == "__main__":
    main()
