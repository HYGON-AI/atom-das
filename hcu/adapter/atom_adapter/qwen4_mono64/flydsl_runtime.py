# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Cooperative runtime for FlyDSL gfx938 device objects, DTK 26.10."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch

from . import CANDIDATE_KEYS, QSA_BYTES

P = ct.c_void_p
# DTK hip_runtime_defines.h and driver_types.h. Fail closed if the runtime
# cannot report cooperative support or residency for the loaded function.
COOPERATIVE_LAUNCH = 43
MAX_THREADS, SHARED_BYTES, LOCAL_BYTES, NUM_REGS = 0, 1, 3, 4


def check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed with status {rc}")


def pack_weights(weights, state, draft=False):
    """Map static BF16 weights to [wave, K step, lane, 8 BF16].

    Keep raw weights for prefill and fallback. Runs once per layer
    during eager warmup, never inside the captured verification graph.
    """

    def rows(w):
        # Pad the 257th router logit to a complete wave. Keep all 272
        # rows allocated. The kernel masks the last 15 output stores.
        pad = -w.size(0) % 16
        if pad:
            w = torch.nn.functional.pad(w, (0, 0, 0, pad))
        return w.view(-1, 16, 16, 4, 4, 8).permute(0, 2, 3, 4, 1, 5).contiguous()

    result = {}
    for i in (1, 4):
        # Down mixes the four residual streams within the wave. Up has
        # stream-major source rows and gathers four adjacent columns.
        result[i] = (
            weights[i]
            .view(65, 4, 4, 8, 8, 4, 8)
            .permute(0, 3, 4, 5, 2, 1, 6)
            .contiguous()
        )
        result[i + 1] = (
            weights[i + 1]
            .view(4, 512, 4, 8, 4, 8)
            .permute(1, 3, 4, 0, 2, 5)
            .contiguous()
        )
    if not draft:
        result[8] = (
            weights[8].view(128, 16, 8, 16, 4, 8).permute(0, 2, 3, 4, 1, 5).contiguous()
        )
    result[9] = rows(weights[9])
    return result, rows(state[0])


@cache
def load(directory, qsa, device, batched=False, draft=False):
    if (batched and directory is not None) or (draft and not (batched and qsa)):
        raise ValueError("batched Mono64 requires JIT and draft requires QSA")
    props = torch.cuda.get_device_properties(device)
    if (
        props.gcnArchName.split(":")[0] != "gfx938"
        or props.multi_processor_count != 64
        or props.warp_size != 64
    ):
        raise RuntimeError("Mono64 FlyDSL requires a 64-CU gfx938 with wave64")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("load Mono64 FlyDSL modules before graph capture")
    hip = ct.CDLL("libamdhip64.so")
    n = ct.c_int()
    check(
        hip.hipDeviceGetAttribute(ct.byref(n), COOPERATIVE_LAUNCH, device),
        "cooperative capability",
    )
    if not n.value:
        raise RuntimeError("cooperative launch unavailable")
    kind = "qsa" if qsa else "gdn"
    if batched:
        kind = "draft" if draft else kind + "_batch"
    module, fn = P(), P()
    if directory is None:
        from .flydsl_layer import generate

        image = generate(qsa, batched, draft)
        check(
            hip.hipModuleLoadData(ct.byref(module), ct.c_char_p(image)),
            "hipModuleLoadData",
        )
    else:
        path = Path(directory) / f"{kind}.co"
        check(hip.hipModuleLoad(ct.byref(module), bytes(path)), "hipModuleLoad")
    check(
        hip.hipModuleGetFunction(
            ct.byref(fn), module, ("mono64_" + kind + "_packed").encode()
        ),
        "hipModuleGetFunction",
    )

    def attr(key):
        check(hip.hipFuncGetAttribute(ct.byref(n), key, fn), "hipFuncGetAttribute")
        return n.value

    limit = attr(MAX_THREADS)
    qsa_workspace = QSA_BYTES + (8 * CANDIDATE_KEYS if directory is None else 0)
    meta = dict(
        backend="FlyDSL",
        lds=attr(SHARED_BYTES),
        private=attr(LOCAL_BYTES),
        registers=attr(NUM_REGS),
        workspace=qsa_workspace if qsa else 429040,
    )
    check(
        hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            ct.byref(n), fn, 1024, 0
        ),
        "occupancy",
    )
    meta["blocks_per_cu"] = n.value
    if limit < 1024 or n.value < 1 or meta["lds"] > 65536 or meta["private"]:
        raise RuntimeError(f"unsafe cooperative grid {meta}, max threads {limit}")
    launch = hip.hipModuleLaunchCooperativeKernel
    launch.argtypes = [P] + [ct.c_uint] * 7 + [P, ct.POINTER(P)]

    # Keep the module loaded for every graph that captured its function.
    def bind(weights, state, io, rows=4, stride=0):
        # Keep arguments used together in 64-byte groups. The gfx938 compiler
        # otherwise keeps too many scalar loads live across QSA and spills.
        x, out, work = io
        extra = (rows, stride) if batched else ()
        argc = 43 + len(extra)
        data = (ct.c_uint64 * argc)(
            *weights[:3],
            *weights[6:8],
            state[0],
            x,
            work,
            *weights[3:6],
            *weights[8:],
            out,
            *state[1:],
            *([0] * (26 - len(state))),
            *extra,
        )
        argv = (P * argc)(*(ct.addressof(data) + 8 * i for i in range(argc)))

        def run(stream):
            _ = module, data
            check(
                launch(fn, 64, 1, 1, 1024, 1, 1, 0, stream, argv),
                "hipModuleLaunchCooperativeKernel",
            )

        return run

    return meta, bind
