# SPDX-License-Identifier: Apache-2.0
# Adapted for ATOM-local dispatch from aiter-das tuned_gemm.py.
# Modified by Hygon Information Technology Co., Ltd. for Hygon GPU support.
"""
* Copyright © Advanced Micro Devices, Inc. All rights reserved.

* Copyright (c) 2024, The vLLM team.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*      http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
"""

import csv
import ctypes
import functools
import logging
import os
from pathlib import Path

import torch
from aiter import getHipblasltKernelName, hipb_create_extension, logger, rocb_create_extension
from aiter.tuned_gemm import TunedGemm as NativeTunedGemm


@functools.lru_cache(maxsize=1)
def _bf16_rows():
    # Independent of the FP8 solutions in the general table. All entries
    # use BF16 output, contiguous activation and [N,K] weight, no bias.
    table = Path(__file__).with_name("tuned_gemm_bf16_gfx938.csv")
    if torch.version.hip != "7.2.26365" or not table.is_file():
        return {}
    with table.open(newline="") as stream:
        return {
            (int(row["M"]), int(row["N"]), int(row["K"])): (
                row["libtype"], int(row["solidx"]), row["kernelName"]
            )
            for row in csv.DictReader(stream)
        }


@functools.lru_cache(maxsize=1)
def _matching_rocblas():
    # rocBLAS does not expose solution names through gradlib. Check the
    # loaded build, not the version of another installation on disk.
    try:
        lib = ctypes.CDLL("librocblas.so.5", mode=os.RTLD_NOLOAD)
        buf = ctypes.create_string_buffer(256)
        return (
            lib.rocblas_get_version_string(buf, ctypes.c_size_t(len(buf))) == 0
            and buf.value == b"5.2.0.d58ace979-dirty"
        )
    except (AttributeError, OSError):
        return False


class TunedGemm(NativeTunedGemm):
    """Use the measured BF16 shapes only for the ATOM W8A8 model."""

    def __init__(self, *, use_bf16=True):
        super().__init__()
        self._default_table = self.tune_path
        self._bf16 = (
            _bf16_rows()
            if use_bf16 and self.arch == "gfx938" and not self.save_gemm
            and os.getenv("AITER_GFX938_BF16_GEMM", "1") == "1"
            else {}
        )
        self._direct_prefill = bool(self._bf16) and os.getenv(
            "AITER_GFX938_EAGER_PREFILL", "1"
        ) == "1"

    def load_best_sols(self):
        try:
            super().load_best_sols()
        except AssertionError as exc:
            if "gradlib tune gemm not match" not in str(exc):
                raise
            logging.getLogger("atom").warning(
                "aiter tuned GEMM table does not match this environment, "
                "using untuned GEMM for unmatched shapes"
            )
            self.bestsols = self.bestsols.iloc[0:0]

    def scale_mm(self, *args, **kwargs):
        self._ensure_extensions(scaled=True)
        return super().scale_mm(*args, **kwargs)

    def _ensure_extensions(self, *, scaled=False):
        if not self.extensions_created:
            # A scale_mm first call used to initialize only hipBLASLt.
            # A subsequent BF16 table hit can also require rocBLAS.
            if not scaled or self._bf16:
                rocb_create_extension()
            hipb_create_extension()
            self.load_best_sols()
            self.create_ds()
            self.extensions_created = True

    @functools.lru_cache(maxsize=512)
    def _bf16_solution(self, m, n, k):
        row = self._bf16.get((m, n, k))
        if row is None:
            return None
        lib, idx, name = row
        if lib in ("hipblaslt", "rocblas"):
            self._ensure_extensions()
            if lib == "rocblas" and not _matching_rocblas():
                return None
            if lib == "hipblaslt":
                try:
                    if not name or getHipblasltKernelName(idx) != name:
                        return None
                except RuntimeError:
                    return None
        logger.info("gfx938 BF16 GEMM m=%d n=%d k=%d %s solution=%d", m, n, k, lib, idx)
        return self.solMap.index(lib), idx

    @functools.lru_cache(maxsize=32)
    def _prefill_rocblas(self, m, n, k, backend, idx):
        # The 260-column hipBLASLt winners spend more time in descriptor
        # setup and algorithm lookup than they save outside graph replay.
        if backend == 1 and (n, k) == (260, 8192) and m in (496, 512):
            if not _matching_rocblas():
                return None
            idx = 23730
        elif backend != 2:
            return None
        # _bf16_solution already checked the library build and initialized
        # the handle. Cache the same native entry point for eager inference.
        from aiter.jit.core import get_module

        logger.info("gfx938 eager BF16 m=%d n=%d k=%d rocblas solution=%d", m, n, k, idx)
        return get_module("module_rocsolgemm").rocb_mm, idx

    def mm(
        self,
        inp,
        weights,
        bias=None,
        otype=None,
        scale_a=None,
        scale_b=None,
        scale_c=None,
        *,
        out=None,
    ):
        """Return the selected GEMM result or copy it into caller storage.

        The output can be strided. Backends retain their original dispatch
        and accumulation order, including on the skinny and batched paths.
        """
        result = self._mm(inp, weights, bias, otype, scale_a, scale_b, scale_c)
        if out is None:
            return result
        if out.shape != result.shape or out.dtype != result.dtype or out.device != result.device:
            raise ValueError("out must match the GEMM result shape, dtype and device")
        return out.copy_(result)

    def _mm(
        self,
        inp,
        weights,
        bias=None,
        otype=None,
        scale_a=None,
        scale_b=None,
        scale_c=None,
    ):
        if (
            not self._bf16 or self.tune_path != self._default_table
            or bias is not None or any(x is not None for x in (scale_a, scale_b, scale_c))
            or inp.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16
            or otype not in (None, torch.bfloat16)
            or not inp.is_contiguous() or not weights.is_contiguous()
            or inp.ndim < 2 or weights.ndim != 2 or inp.shape[-1] != weights.shape[1]
            or not inp.is_cuda or inp.device != weights.device or not inp.numel()
        ):
            return super().mm(inp, weights, bias, otype, scale_a, scale_b, scale_c)
        batched = inp.ndim > 2
        inp_view = inp.view(-1, inp.size(-1)) if batched else inp
        m, k = inp_view.shape
        n = weights.shape[0]
        # Each Qwen4 vocabulary projection reads 970 MiB of BF16 weights.
        # Skinny GEMV streams it once per row. On this build torch also
        # uses GEMV for M <= 2, so pad those inputs to a four-row GEMM.
        if m <= 4 and (n, k) == (248320, 2048):
            x = inp_view
            if m <= 2:
                x = torch.nn.functional.pad(x, (0, 0, 0, 4 - m))
            logits = torch.nn.functional.linear(x, weights)[:m]
            return logits.view(*inp.shape[:-1], n) if batched else logits

        tuned = self._bf16_solution(m, n, k)
        if tuned is None:
            return super().mm(inp, weights, bias, otype, scale_a, scale_b, scale_c)
        if (
            self._direct_prefill
            and tuned[0] in (1, 2)
            and m in (16, 496, 512)
            and not torch.is_grad_enabled()
            and type(inp_view) is torch.Tensor
            and type(weights) in (torch.Tensor, torch.nn.Parameter)
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        ):
            route = self._prefill_rocblas(m, n, k, *tuned)
            if route is not None:
                op, idx = route
                result = op(inp_view, weights.t(), idx)
                return result.view(*inp.shape[:-1], n) if batched else result

        soltype, solidx = tuned
        solfunc = (self.apply_torch_mm, self.apply_hipb_mm,
                   self.apply_rocb_mm, self.apply_skinny)[soltype]
        out = solfunc(inp_view, weights, solidx, bias, otype, scale_a, scale_b, scale_c)
        return out.view(*inp.shape[:-1], n) if batched else out


@functools.lru_cache(maxsize=1)
def _local_gemm():
    from aiter.tuned_gemm import tgemm

    local = TunedGemm(use_bf16=os.getenv("ATOM_HCU_QWEN4_W8A8") == "1")
    local.tune_path = tgemm.tune_path
    return local


def bind(module):
    from aiter.tuned_gemm import tgemm

    if module.tgemm is tgemm:
        module.tgemm = _local_gemm()
        if module.tgemm._bf16:
            return f"{module.__name__}: ATOM-local gfx938 BF16 GEMM"
        return f"{module.__name__}: ATOM-local GEMM output and table compatibility"
