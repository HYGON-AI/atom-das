# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""`aiter.dist.parallel_state` additions."""

from __future__ import annotations


def get_prefill_context_model_parallel_rank() -> int:
    from aiter.dist import parallel_state

    return getattr(getattr(parallel_state, "_PCP", None), "rank_in_group", 0)


def get_prefill_context_model_parallel_world_size() -> int:
    from aiter.dist import parallel_state

    return getattr(getattr(parallel_state, "_PCP", None), "world_size", 1)


def get_pcp_group():
    """The PCP process group.

    Never called: ATOM only reaches for it when ``pcp_is_enabled()``, which is
    ``world_size > 1``. Kept so the import in ``atom/distributed/pcp_utils.py``
    resolves, and loud if something does reach it.
    """
    raise NotImplementedError(
        "prefill context parallelism (PCP) is not supported on this target; "
        "get_pcp_group() should never be reached with pcp world size 1"
    )


PARALLEL_STATE = {
    "get_prefill_context_model_parallel_rank": get_prefill_context_model_parallel_rank,
    "get_prefill_context_model_parallel_world_size": get_prefill_context_model_parallel_world_size,
    "get_pcp_group": get_pcp_group,
}
