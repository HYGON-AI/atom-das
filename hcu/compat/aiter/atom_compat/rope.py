# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Stand-in for ``aiter.rotary_embedding``, which aiter-das does not ship.

ATOM imports ``from aiter.rotary_embedding import get_rope`` in the model files,
but it also carries an equivalent implementation of its own
(``atom/model_ops/rotary_embedding.py:156``); ``qwen3_moe.py`` even keeps the
local import commented out next to the aiter one. Re-exporting ATOM's own
implementation keeps the call sites untouched and avoids writing a third copy.

**Why a thin re-export is not enough:** ATOM's copy is ``@lru_cache(1)`` and
asserts ``rope_scaling is None``. Both assumptions break against transformers
5.x, which exposes ``config.rope_parameters`` as a *dict*
(``{'rope_theta': ..., 'rope_type': 'default'}``) and which ATOM passes
straight through as ``rope_scaling``:

* ``lru_cache`` hashes its keyword arguments, and a dict is unhashable
  (``TypeError: unhashable type: 'dict'``);
* even without the cache, the assert fires on any dict.

So ``get_rope`` here builds ``RotaryEmbedding`` itself: it unwraps the
transformers-era dict, accepts ``rope_type="default"`` (the Qwen3-0.6B case),
and refuses scaling variants we have not ported instead of silently computing
unscaled angles.
"""

from __future__ import annotations

import torch

__all__ = ["get_rope", "RotaryEmbedding"]

# rope_type values that mean "plain RoPE, no scaling factor".
_PLAIN_ROPE_TYPES = {None, "", "default"}


def _rope_type(rope_scaling) -> str | None:
    if rope_scaling is None:
        return None
    if isinstance(rope_scaling, str):
        return rope_scaling
    if isinstance(rope_scaling, dict):
        return rope_scaling.get("rope_type", rope_scaling.get("type"))
    # Older transformers passed a (type, factor) tuple.
    if isinstance(rope_scaling, (tuple, list)) and rope_scaling:
        return rope_scaling[0]
    return None


def _partial_rope_class():
    """ATOM's ``RotaryEmbedding`` without the "rotary_dim == head_size" guard.

    Qwen4 rotates the leading ``head_dim * partial_rotary_factor`` channels of a
    wider head (64 of 256) and the cache layout is unchanged: the mRoPE kernel
    indexes ``cos_ptr + position * (rotary_dim // 2) + freq``, which is exactly
    the flat view of ATOM's ``[max_position, 1, 1, rotary_dim // 2]`` buffer.

    So the only thing standing in the way is the assertion at the end of
    ``__init__``. This subclass repeats that constructor without it and reuses
    the parent's cache computation verbatim -- one behaviour, one implementation.
    """
    import torch.nn as nn

    from atom.model_ops.rotary_embedding import RotaryEmbedding

    class PartialRotaryEmbedding(RotaryEmbedding):
        def __init__(self, head_size, rotary_dim, max_position_embeddings, base,
                     is_neox_style=True, dtype=None):
            nn.Module.__init__(self)
            if dtype is None:
                dtype = torch.get_default_dtype()
            self.head_size = head_size
            self.rotary_dim = rotary_dim
            self.max_position_embeddings = max_position_embeddings
            self.base = base
            self.is_neox_style = is_neox_style
            self.dtype = dtype
            cos, sin = self._compute_cos_sin_cache()
            self.register_buffer("cos_cache", cos.to(dtype), persistent=False)
            self.register_buffer("sin_cache", sin.to(dtype), persistent=False)

    return PartialRotaryEmbedding


def get_rope(
    head_size: int,
    rotary_dim: int | None = None,
    max_position: int | None = None,
    base: float | None = None,
    rope_scaling=None,
    is_neox_style: bool = True,
    dtype: torch.dtype | None = None,
    **kwargs,
):
    from atom.model_ops.rotary_embedding import RotaryEmbedding

    rope_type = _rope_type(rope_scaling)
    if rope_type not in _PLAIN_ROPE_TYPES:
        raise NotImplementedError(
            f"aiter.rotary_embedding.get_rope: rope_type={rope_type!r} is not "
            "ported to HCU yet (hcu handles plain and mRoPE). Add a "
            "real adapter here before loading a model that uses scaled RoPE."
        )

    if kwargs:
        raise TypeError(
            f"aiter.rotary_embedding.get_rope: unsupported keyword(s) {sorted(kwargs)}"
        )

    rotary_dim = head_size if rotary_dim is None else rotary_dim
    mrope_section = (
        rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None
    )
    partial = rotary_dim != head_size

    if partial or mrope_section:
        emb = _partial_rope_class()(
            head_size,
            rotary_dim,
            max_position,
            base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )
    else:
        emb = RotaryEmbedding(
            head_size,
            rotary_dim,
            max_position,
            base,
            is_neox_style=is_neox_style,
            dtype=dtype,
        )

    if mrope_section:
        emb.mrope_section = list(mrope_section)
        emb.mrope_interleaved = bool(
            rope_scaling.get("mrope_interleaved")
            if isinstance(rope_scaling, dict)
            else False
        )
    return emb


def __getattr__(name: str):
    # Everything else (RotaryEmbedding, caches, helpers) is forwarded lazily so
    # this shim never imports ATOM at bootstrap time.
    try:
        from atom.model_ops import rotary_embedding as _impl
    except ImportError as exc:
        # `atom` is not importable yet (bootstrap runs at interpreter start).
        # Report a missing attribute, not an import failure: callers probing
        # this module must not blow up because of OUR dependency order.
        raise AttributeError(
            f"aiter.rotary_embedding: cannot resolve {name!r} before atom is importable ({exc})"
        ) from None

    try:
        return getattr(_impl, name)
    except AttributeError as exc:
        raise AttributeError(f"aiter.rotary_embedding: {name!r} is not provided") from exc
