# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Start the two adapters in order in the server and its spawned workers."""

import os
import sys


def _start():
    # FlyDSL and CuTeDSL register conflicting MLIR types in the HCU image.
    sys.modules.setdefault("cutlass", None)
    import bootstrap

    bootstrap.install()
    from adapter.atom_adapter import sglang_qwen4

    sglang_qwen4.install()


# Skip build helpers and multiprocessing's resource tracker.
if sys.argv[0] == "-m" or any("multiprocessing.spawn" in a for a in sys.orig_argv):
    try:
        _start()
    except Exception as exc:
        # Python normally swallows sitecustomize errors and may silently run
        # SGLang's built-in model after a failed ATOM import.
        import traceback

        traceback.print_exc()
        raise SystemExit("HCU ATOM plugin initialization failed") from exc
