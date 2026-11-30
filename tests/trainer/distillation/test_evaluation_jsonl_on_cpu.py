# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Crash recovery preserves complete final records and safe append boundaries."""

import pytest

from verl.trainer.evaluation.jsonl import records


@pytest.mark.parametrize("tail", [b'{"id":2}', b'{"id":"\xe4\xb8\xad"}'])
def test_complete_unterminated_record_gets_a_delimiter(tmp_path, tail):
    path = tmp_path / "responses.jsonl"
    path.write_bytes(b'{"id":1}\n' + tail)
    expected = records(path)
    assert records(path, repair=True) == expected
    with path.open("ab") as stream:
        stream.write(b'{"id":3}\n')
    assert records(path) == [*expected, {"id": 3}]
    assert not (tmp_path / "append-repair.json").exists()
