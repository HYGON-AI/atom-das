# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Host interface to the fixed-shape cooperative HIP kernel."""

import ctypes as ct
import torch

from . import SHORT_PAGES, max_qsa_pages

B, INT8, F, U = torch.bfloat16, torch.int8, torch.float32, torch.int32
HC = [(B, 8192), (B, 260, 8192), (B, 8192, 256)]
WEIGHTS = HC * 2 + [
    (INT8, 12288, 2048),
    (F, 12288),
    (B, 2048, 4096),
    (B, 257, 2048),
    (INT8, 257, 1024, 2048),
    (F, 257, 1024),
    (INT8, 257, 2048, 512),
    (F, 257, 2048),
]
DELTA = [(B, 64, 2048), (B, 8192, 4), (B, 32), (B, 32), (B, 128)]


def pointers(tensors, spec, extra=()):
    """Pack argument structs by value. Only tensor addresses and 64-bit fields cross the ABI."""
    if len(tensors) != len(spec):
        raise ValueError("wrong number of kernel arguments")
    for t, (dtype, *shape) in zip(tensors, spec):
        if (
            not t.is_cuda
            or t.device.index != torch.cuda.current_device()
            or t.dtype != dtype
            or tuple(t.shape) != tuple(shape)
            or not t.is_contiguous()
            or t.data_ptr() % t.element_size()
        ):
            raise ValueError(
                f"expected {dtype} {shape}, got {t.dtype} {tuple(t.shape)} {t.stride()} {t.device}"
            )
    return (ct.c_uint64 * (len(spec) + len(extra)))(
        *[t.data_ptr() for t in tensors], *extra
    )


class Kernel:
    """One kernel per layer. Keep the source weights immutable for its lifetime."""

    def __init__(self, library, qsa=False):
        self.qsa = qsa
        self.max_pages = max_qsa_pages(library)
        self.device = torch.cuda.current_device()
        self.fly = None
        if library == "flydsl" or str(library).startswith("flydsl:"):
            from .flydsl_runtime import load, pack_weights

            self.pack_weights = pack_weights
            self.packed = None
            directory = None if library == "flydsl" else str(library)[7:]
            self.resources, self.fly = load(directory, qsa, self.device)
            return
        self.lib = ct.CDLL(library)
        self.launch = self.lib.qsa_launch if qsa else self.lib.launch
        query = self.lib.qsa_resources if qsa else self.lib.resources
        self.launch.argtypes = [ct.c_void_p] * 4
        query.argtypes = [ct.POINTER(ct.c_int)]
        attrs = (ct.c_int * 5)()
        err = query(attrs)
        if err:
            raise RuntimeError(f"cooperative launch unavailable, status {err}")
        self.resources = dict(
            zip(("blocks_per_cu", "lds", "registers", "private", "workspace"), attrs)
        )

    def bind(self, weights, d, cache, x, out, work):
        n = cache[0].size(0)
        if not n or self.device != torch.cuda.current_device():
            raise ValueError("invalid slot count or device")
        if self.qsa:
            a = pointers(
                weights, WEIGHTS[:6] + [(INT8, 9216, 2048), (F, 9216)] + WEIGHTS[8:]
            )
            b = qsa_pointers(d, cache, self.max_pages)
        else:
            spec = [
                (B, n, 6, 8192),
                (F, n, 32, 128, 128),
                (B, n, 32, 16, 128),
                (B, n, 32, 16, 128),
                (F, n, 32, 16),
                (U, 1),
                (U, 1),
                (U, n),
            ]
            a = pointers(weights, WEIGHTS)
            b = pointers([*d, *cache], DELTA + spec, (n,))
        c = pointers(
            (x, out, work),
            [(B, 4, 8192), (B, 4, 8192), (torch.uint8, self.resources["workspace"])],
        )
        if (
            work.data_ptr() % 16
            or any(
                torch._C._overlaps(out, t) or torch._C._overlaps(work, t)
                for t in [x, *weights, *d, *cache]
                if t is not None
            )
            or torch._C._overlaps(work, out)
        ):
            raise ValueError("use aligned scratch and separate outputs")
        # Hold references until the asynchronous call is enqueued. As with
        # torch ops, callers own stream ordering for cross-stream inputs.
        if self.fly:
            if self.packed is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm up Mono64 before graph capture")
                self.packed = self.pack_weights(weights, d)
                self.sources = tuple(weights[i] for i in self.packed[0]) + (d[0],)
            packed, aux = self.packed
            original = tuple(a[i] for i in packed) + (b[0],)
            if original != tuple(t.data_ptr() for t in self.sources):
                raise ValueError("create a new Mono64 kernel for new layer weights")
            for i, tensor in packed.items():
                a[i] = tensor.data_ptr()
            b[0] = aux.data_ptr()
        refs = (self, weights, d, cache, x, out, work)

        fly = self.fly(a, b, c) if self.fly else None

        def run():
            stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            if fly:
                fly(stream)
                return refs[-2]
            err = self.launch(a, b, c, stream)
            if err:
                raise RuntimeError(f"hipLaunchCooperativeKernel failed {err}")
            return refs[-2]

        return run


def qsa_pointers(d, cache, max_pages=SHORT_PAGES):
    raw, keys, axes, k, v, ks, vs, table, slots, cslots, logical, pos = cache
    pages = raw.size(0)
    size = table.numel()
    cos, sin = d[-2:]
    L = torch.int64
    E = torch.float8_e4m3fn
    if (
        not 1 <= size <= max_pages
        or not 1 <= pages <= 200000
        or cos.dtype not in (B, F)
        or pos.dtype not in (U, L)
        or pos.ndim != 2
        or pos.shape != (3, 4)
        or not pos.is_cuda
        or pos.device.index != torch.cuda.current_device()
    ):
        raise ValueError("unsupported QSA layout")
    # The mRoPE input can be a noncontiguous view into a graph buffer.
    rows = cos.numel() // 32
    if not rows:
        raise ValueError("empty RoPE cache")
    spec = [
        (B, 640, 2048),
        (B, 256),
        (B, 256),
        (B, 128),
        (B, 128),
        (cos.dtype, rows, 32),
        (cos.dtype, rows, 32),
        (B, pages, 16, 1, 128),
        (B, pages, 4, 1, 128),
        (L, pages, 16, 1, 3),
        (E, pages, 16, 2, 256),
        (E, pages, 16, 2, 256),
        (F, pages, 16, 2),
        (F, pages, 16, 2),
        (U, 1, size),
        (L, 4),
        (L, 4),
        (L, 4),
    ]
    tensors = [*d, *cache[:-1]]
    if axes is None:
        # Text-only servers derive the first pool position from logical IDs.
        tensors[9] = logical
        spec[9] = (L, 4)
    args = pointers(
        tensors,
        spec,
        (
            pos.data_ptr(),
            pages,
            size,
            rows,
            *pos.stride(),
            pos.dtype == L,
            cos.dtype == F,
        ),
    )
    if axes is None:
        args[9] = 0
    return args
