# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""One launch-scoped identity for control RPC and PyTorch shared-storage RPC.

Torchrun execs independent interpreters. Authenticating a Client connection does
not authenticate the separate resource_sharer connection used to rebuild Tensor
file descriptors. Initialize both sides before creating any shared storages.
"""

import multiprocessing
import os

_ENV = "OPD_BENCH_RPC_AUTHKEY"


def initialize_transport(*, create=False):
    if create:
        os.environ[_ENV] = os.urandom(32).hex()
    if _ENV not in os.environ:
        raise RuntimeError("GPU laboratory transport must join the driver's launch identity")
    key = bytes.fromhex(os.environ[_ENV])
    if len(key) != 32:
        raise ValueError("GPU laboratory transport requires a 32-byte launch identity")
    multiprocessing.current_process().authkey = key


def authkey():
    return multiprocessing.current_process().authkey
