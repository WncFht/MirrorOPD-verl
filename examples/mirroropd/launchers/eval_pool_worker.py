# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""GPU generation worker, daemon heartbeat thread, fast stat-inventory integrity, and CPU scorer."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

from examples.mirroropd.launchers import eval as evaluation
from examples.mirroropd.launchers import runtime
from examples.mirroropd.launchers.eval_pool_coordinator import Target, _pool_generation
from examples.mirroropd.launchers.eval_pool_protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    PoolClient,
    StaleAttemptError,
)
from verl.experimental.rollout_policy.identity import checkpoint_identity
from verl.trainer.evaluation.artifacts import identity
from verl.trainer.evaluation.offline import OfflineCheckpointEngine


class _HeartbeatThread(threading.Thread):
    """Daemon worker heartbeat signaling process liveness (separate from the coordinator progress watchdog)."""

    def __init__(
        self,
        address: tuple[str, int],
        worker_id: str,
        attempt_id: int | None,
        *,
        interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    ) -> None:
        super().__init__(name=f"eval-hb-{worker_id}", daemon=True)
        self._address = address
        self._worker_id = worker_id
        self._attempt_id = attempt_id
        self._interval_s = float(interval_s)
        self._stop_event = threading.Event()
        self._client_lock = threading.Lock()
        self._shared_client: Any = None
        self._init_client: Any = None

    def set_client(self, client: Any | None) -> None:
        to_close = None
        with self._client_lock:
            self._shared_client = client
            if client is not None and self._init_client is not None:
                to_close = self._init_client
                self._init_client = None
        if to_close is not None:
            to_close.close()

    def stop(self) -> None:
        self._stop_event.set()
        with self._client_lock:
            to_close = self._init_client
            self._init_client = None
        if to_close is not None:
            to_close.close()
        self.join(timeout=2.0)

    def run(self) -> None:
        if self._interval_s <= 0:
            return
        payload: dict[str, Any] = {"op": "heartbeat", "worker": self._worker_id}
        if self._attempt_id is not None:
            payload["attempt_id"] = self._attempt_id
        while not self._stop_event.wait(self._interval_s):
            try:
                with self._client_lock:
                    client = self._shared_client
                if client is not None:
                    client.call(payload, retry_on_disconnect=True)
                else:
                    with self._client_lock:
                        if self._stop_event.is_set():
                            return
                        if self._init_client is None:
                            self._init_client = PoolClient(self._address, timeout=30.0)
                        init_client = self._init_client
                    init_client.call(payload, retry_on_disconnect=True)
            except StaleAttemptError:
                return
            except Exception:
                to_close = None
                with self._client_lock:
                    if self._init_client is not None:
                        to_close = self._init_client
                        self._init_client = None
                if to_close is not None:
                    to_close.close()


def _worker_main(
    target_data: dict[str, Any],
    address: tuple[str, int],
    worker_id: str,
    target_index: int,
    gpu: str,
    workers: int,
    attempt_id: int | None = None,
    immutable_manifest: Sequence[Any] | None = None,
    immutable_model: bool = False,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
) -> None:
    target = Target(**target_data)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    heartbeat = _HeartbeatThread(address, worker_id, attempt_id, interval_s=heartbeat_interval_s)
    heartbeat.start()
    engine = None
    try:
        resolved = evaluation.resolve_model_path(target.model)
        if not os.environ.get("VLLM_PLUGINS"):
            plugins = runtime.detect_vllm_plugins(resolved)
            if plugins:
                os.environ["VLLM_PLUGINS"] = plugins
        questions, datasets, protocols, qhash = evaluation.load_suite_questions(target.suite)

        verified_inventory: list[tuple[str, int, int, int]] | None = None
        if immutable_model and immutable_manifest is not None and evaluation.is_immutable_model_dir(resolved):
            manifest_id, manifest_files = immutable_manifest
            model_id, verified_inventory = evaluation.resolve_model_identity(
                resolved,
                immutable_manifest=(manifest_id, manifest_files),
                immutable=True,
            )
        elif evaluation._has_hf_weights(resolved):
            # Verify full SHA-256 ONCE at worker start and pin the stat inventory for microsecond per-lease checks.
            before_inv = evaluation._file_inventory_tuples(resolved)
            model_id = checkpoint_identity(resolved)
            after_inv = evaluation._file_inventory_tuples(resolved)
            if before_inv != after_inv:
                raise ValueError(f"Pool worker model files changed during startup verification: {resolved}")
            if immutable_manifest is not None and model_id != immutable_manifest[0]:
                raise ValueError(f"Pool worker checkpoint content drifted from controller manifest: {resolved}")
            verified_inventory = after_inv
        else:
            model_id = checkpoint_identity(resolved)
            if immutable_manifest is not None and model_id != immutable_manifest[0]:
                raise ValueError(f"Pool worker checkpoint content drifted from controller manifest: {resolved}")

        def _verify_model_integrity() -> None:
            if verified_inventory is not None:
                evaluation.verify_model_manifest(resolved, verified_inventory)
            elif checkpoint_identity(resolved) != model_id:
                raise ValueError(f"Pool worker model content drifted during generation: {resolved}")

        inputs = {"model": model_id, "questions": qhash, "canonical": True, "primary_sample0": []}
        if target.inputs and inputs != target.inputs:
            raise ValueError("Pool worker checkpoint or question inventory changed")
        lookup = {(q["dataset"], q["id"]): q for q in questions}
        tokenizer_cls = __import__("transformers", fromlist=["AutoTokenizer"]).AutoTokenizer
        tokenizer = tokenizer_cls.from_pretrained(resolved, local_files_only=True)
        generation = _pool_generation(protocols)
        runtime_meta = generation.metadata()
        runtime_record = {"time": time.time(), "phase": "generate", **runtime_meta}
        runtime_id = identity(runtime_record)

        engine = OfflineCheckpointEngine(resolved, tokenizer, generation)
        _verify_model_integrity()

        started = time.monotonic()
        tokens = 0
        completed = 0
        key_to_lease: dict[tuple[Any, ...], str] = {}
        lease_remaining: dict[str, int] = {}

        with PoolClient(address) as client:
            heartbeat.set_client(client)
            try:

                def send(payload: dict[str, Any], *, retry_on_disconnect: bool = False) -> Any:
                    if attempt_id is not None:
                        payload = {**payload, "attempt_id": attempt_id}
                    return client.call(payload, retry_on_disconnect=retry_on_disconnect)

                def verify_before_finish() -> None:
                    try:
                        _verify_model_integrity()
                    except Exception as exc:
                        try:
                            send({"op": "abort", "worker": worker_id, "reason": str(exc)})
                        except Exception:
                            pass
                        raise

                def requests():
                    while lease_data := send({"op": "claim", "worker": worker_id, "target": target_index}):
                        lease = lease_data["lease"]
                        batch = [tuple(key) for key in lease_data["slots"]]
                        if not batch:
                            verify_before_finish()
                            send({"op": "finish", "lease": lease}, retry_on_disconnect=True)
                            continue
                        lease_remaining[lease] = len(batch)
                        for key in batch:
                            key_to_lease[key] = lease
                            q = lookup[key[:2]]
                            yield (
                                identity(key),
                                key,
                                q["prompt_ids"],
                                protocols[datasets[key[0]].protocol].sampling(*key),
                            )

                stream = engine.generate(requests())
                try:
                    for key, prediction in stream:
                        q = lookup[key[:2]]
                        protocol = protocols[datasets[q["dataset"]].protocol]
                        ids = list(prediction.token_ids)
                        row = dict(
                            id=evaluation.canonical_row_id(inputs["model"], key),
                            source_id=q["id"],
                            dataset=q["dataset"],
                            domain=q["domain"],
                            sample_index=key[2],
                            seed=protocol.sample_seed(*key),
                            protocol_id=protocol.protocol_id,
                            runtime_id=runtime_id,
                            response_ids=ids,
                            response_tokens=len(ids),
                            finish_reason=prediction.finish_reason,
                            stop_reason=prediction.stop_reason,
                            text=tokenizer.decode(ids, skip_special_tokens=False),
                            terminal_tokens=[tokenizer.eos_token, tokenizer.pad_token],
                        )
                        lease = key_to_lease.pop(key)
                        send({"op": "row", "lease": lease, "row": row}, retry_on_disconnect=True)
                        tokens += len(ids)
                        completed += 1
                        lease_remaining[lease] -= 1
                        if lease_remaining[lease] == 0:
                            lease_remaining.pop(lease)
                            verify_before_finish()
                            send({"op": "finish", "lease": lease}, retry_on_disconnect=True)
                finally:
                    stream.close()
            finally:
                heartbeat.set_client(None)
    finally:
        heartbeat.stop()
        if engine is not None:
            engine.close()

    print(
        "[eval_pool] "
        + json.dumps(
            dict(
                name=target.name,
                step=target.step,
                worker=worker_id,
                attempt_id=attempt_id,
                gpu=gpu,
                runtime_id=runtime_id,
                runtime=runtime_record,
                rows=completed,
                tokens=tokens,
                stream_seconds=time.monotonic() - started,
                startup=getattr(engine, "startup_timing", {}),
                timing=getattr(engine, "timing", {}),
            )
        ),
        flush=True,
    )


def _worker_entry() -> None:
    payload = json.loads(sys.argv[2])
    _worker_main(**payload)


def _score_target(payload: Mapping[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out = evaluation.run_eval(**payload, phase="score", gpus=1)
    if out is not None:
        required = ("complete.json", "metrics.json", "scores.jsonl", "summary.json")
        if not all((out / name).is_file() for name in required):
            raise RuntimeError(f"Scoring did not publish all artifacts at {out}")


def _score_entry() -> None:
    _score_target(json.loads(sys.argv[2]))
