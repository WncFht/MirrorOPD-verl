"""Lossless, content-addressed training rollout records before replay filtering."""

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path


def archive_output(directory, output, *, uid, session_id, output_index, global_step, model, sampling):
    """Commit one unpadded trajectory; retries preserve both identical and changed generations.

    Weight versions are recorded from the actual agent output when available,
    never inferred from the later optimizer update that consumes the sample.
    A storage failure propagates to the session instead of silently losing evidence.
    """
    extra = output.extra_fields
    record = dict(
        schema=1,
        uid=str(uid),
        session_id=int(session_id),
        output_index=int(output_index),
        submission_outer=int(global_step),
        model_path=str(model),
        prompt_ids=list(output.prompt_ids),
        response_ids=list(output.response_ids),
        response_mask=list(output.response_mask),
        response_logprobs=output.response_logprobs,
        configured_sampling=sampling,
        rollout_policy=extra.get("rollout_policy"),
        min_weight_version=extra.get("min_global_steps"),
        max_weight_version=extra.get("max_global_steps"),
        finish_reason=extra.get("finish_reason"),
        stop_reason=extra.get("stop_reason"),
        terminal_tokens=extra.get("terminal_tokens"),
    )
    if len(record["response_ids"]) != len(record["response_mask"]):
        raise ValueError("Rollout response IDs and mask must align")
    if record["response_logprobs"] is not None and len(record["response_logprobs"]) != len(record["response_ids"]):
        raise ValueError("Rollout response IDs and behavior log probabilities must align")
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    identity = hashlib.sha256(payload).hexdigest()
    folder = Path(directory) / "raw" / f"outer-{int(global_step):06d}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{identity}.json.gz"
    if target.exists():
        if gzip.decompress(target.read_bytes()) != payload:
            raise ValueError("Committed rollout archive changed")
        return target
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{identity}.", suffix=".tmp", dir=folder)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(gzip.compress(payload, compresslevel=3, mtime=0))
            stream.flush()
            os.fsync(stream.fileno())
        # A content-addressed hard-link publishes atomically without replacing prior records.
        try:
            os.link(temporary, target)
        except FileExistsError:
            if gzip.decompress(target.read_bytes()) != payload:
                raise ValueError("Concurrent rollout archive identity collision") from None
    finally:
        temporary.unlink(missing_ok=True)
    return target
