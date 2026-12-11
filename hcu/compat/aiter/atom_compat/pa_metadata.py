# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paged-attention work-plan metadata (``get_pa_metadata_info_v1`` / ``_v1``).

ATOM's MHA builder allocates six int32 work buffers at construction time::

    (work_meta_data, work_indptr, work_info_set,
     reduce_indptr, reduce_final_map, reduce_partial_map)

and fills them each step through ``aiter.get_pa_metadata_v1``. Only the
*persistent* paged-attention kernels read them (``aiter.pa_persistent_fwd`` /
``aiter.pa_decode_bf16_asm``), which aiter-das does not ship.

Two call sites, two different answers:

* ``get_pa_metadata_info_v1`` is not gated on the kernel choice -- the builder
  calls it unconditionally -- so it has to *return*. The sizes it returns are
  zero: the unified-attention path that hcu runs ignores these buffers, and
  announcing non-zero sizes would imply a layout we have not implemented.
* ``get_pa_metadata_v1`` is only reached when a persistent kernel is selected
  (``ATOM_USE_UNIFIED_ATTN=1`` plus a 256-token KV block), so it refuses with
  the call site named.

Anyone porting the persistent kernels should replace both with the real
schedule instead of widening the buffer sizes.
"""

from __future__ import annotations

import torch

__all__ = ["get_pa_metadata_info_v1", "get_pa_metadata_v1"]

# (buffer name, dtype) in the order ATOM unpacks them.
_BUFFERS = (
    ("work_meta_data", torch.int32),
    ("work_indptr", torch.int32),
    ("work_info_set", torch.int32),
    ("reduce_indptr", torch.int32),
    ("reduce_final_map", torch.int32),
    ("reduce_partial_map", torch.int32),
)


def get_pa_metadata_info_v1(max_bs: int, num_kv_heads: int):
    """Allocation sizes for the persistent-PA work buffers.

    Returns ``((size, dtype), ...)`` for the six buffers. Sizes are zero because
    the only backend that reads them (persistent PA) is not shipped; the unified
    path never touches them. ``max_bs``/``num_kv_heads`` are accepted so the
    signature matches ATOM's call site.
    """
    del max_bs, num_kv_heads
    return tuple((0, dtype) for _, dtype in _BUFFERS)


def get_pa_metadata_v1(*args, **kwargs):
    raise NotImplementedError(
        "aiter.get_pa_metadata_v1 is not ported to HCU: it builds the work plan "
        "consumed by the persistent paged-attention kernels "
        "(pa_persistent_fwd / pa_decode_bf16_asm), which aiter-das does not "
        "ship. Run with ATOM_USE_UNIFIED_ATTN=1 and a KV block size below 256 "
        "so decode goes through unified_attention, or port the persistent "
        "kernels here."
    )
