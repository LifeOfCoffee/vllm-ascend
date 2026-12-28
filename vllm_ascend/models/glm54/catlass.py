# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend paged attention for GLM-5.4 HiSparse FP8 decode."""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view, map_c8_physical_indices
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK

_PAGE = 128
_HEADS = 64


@lru_cache(maxsize=2)
def load_op(name: str) -> Callable | None:
    """Resolve the optional wheel before selecting the refill path or capturing a graph."""
    try:
        from flashinfer import glm_v5

        # FlashInfer also exposes the Python entry without its optional DSL.
        # Resolve both before a launch can advance HiSparse residency.
        import_module("catlass.tla")
        return getattr(glm_v5, name)
    except (ImportError, AttributeError) as error:
        logger.warning_once(
            "FlashInfer Ascend glm_v5.%s unavailable (%s). Using native HiSparse attention.", name, error
        )
        return None


def _supported_query(q, rope):
    return (
        q.device.type == "npu"
        and q.ndim == 3
        and 0 < q.shape[0] <= 8192
        and q.shape[1] in (8, _HEADS)
        and q.shape[2] == 512
        and q.dtype == torch.bfloat16
        and rope is not None
        and rope.shape == (*q.shape[:2], 64)
        and rope.device == q.device
        and rope.dtype == q.dtype
    )


def _pack_query(q, rope):
    query = torch.cat((q, rope), dim=-1)
    # TODO: Drop TP8 head padding once the FP8 wheel accepts local head counts.
    # Heads are independent and the projection only consumes the local slice.
    if q.shape[1] != _HEADS:
        query = F.pad(query, (0, 0, 0, _HEADS - q.shape[1]))
    return query


def _history_pages(q, cache, slots, mapped):
    if (
        cache.device != q.device
        or cache.dtype != torch.float8_e4m3fn
        or cache.ndim != 3
        or cache.shape[-1] != C8_ROW_BYTES
        or slots.device != q.device
        or slots.dtype != torch.int32
        or slots.shape != (q.shape[0], GLM54_INDEX_TOPK)
    ):
        return None
    flat, block, stride, capacity = c8_storage_view(cache)
    if flat.shape[0] % _PAGE:
        return None
    if not mapped:
        slots = map_c8_physical_indices(slots, block, stride, capacity)

    # TODO: Remove this translation when FlashInfer accepts physical row IDs.
    # Each Top-K column owns one virtual page. A negative *index* terminates
    # traversal, so use a negative *page* to skip holes and retain duplicates.
    pages = slots // _PAGE
    bases = torch.arange(0, GLM54_INDEX_TOPK * _PAGE, _PAGE, device=q.device, dtype=torch.int32)
    indices = bases + slots.remainder(_PAGE)
    return flat.view(-1, _PAGE, 1, C8_ROW_BYTES), pages.contiguous(), indices.contiguous()


def try_qsfa(op, q, rope, cache, slots, mapped, scale):
    """Run only after residency resolution and refill have completed."""
    if not _supported_query(q, rope):
        return None
    history = _history_pages(q, cache, slots, mapped)
    if history is None:
        return None
    kv, pages, indices = history
    # The resolver already applied causality and masked graph padding. Each
    # query is a separate one-token request in the synthetic address space.
    lengths = indices.new_full((q.shape[0],), GLM54_INDEX_TOPK * _PAGE)
    out, _ = op(
        _pack_query(q, rope),
        kv,
        indices,
        pages,
        lengths,
        softmax_scale=scale,
        sparse_mode=0,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].contiguous()


def _window_pages(metadata, table, tokens):
    starts, lengths = metadata.query_start_loc, metadata.seq_lens
    requests = metadata.req_id_per_token[:tokens]
    rows = torch.arange(tokens, device=table.device, dtype=torch.int32)
    # Padded graph rows may point past the last request. Keep all indexing
    # in bounds before zeroing those rows, including an entirely idle batch.
    safe = requests.clamp(0, lengths.numel() - 1)
    key_lengths = lengths[safe]
    positions = (key_lengths - starts[safe + 1] + rows).int()
    live = (rows < starts[-1]) & (requests == safe) & (key_lengths > 0) & (positions >= 0)

    # A 128-token causal window spans at most two pages. The caller has
    # already scaled the window table for interleaved physical pages.
    page = positions // _PAGE
    logical = torch.stack((page - 1, page), dim=1)
    physical = table[safe[:, None], logical.clamp(0, table.shape[1] - 1)]
    physical.masked_fill_((logical < 0) | (logical >= table.shape[1]) | ~live[:, None], -1)
    ends = (positions.remainder(_PAGE) + _PAGE + 1).masked_fill_(~live, 0)
    return physical, ends, live


def try_qsmla_csa(op, q, rope, selection, metadata, window_kv, table, window, scale):
    """Attend jointly to the retained Loop1 rows and the current Loop2 window."""
    tokens = q.shape[0]
    if (
        selection is None
        or metadata.num_prefills
        or metadata.num_decode_tokens != tokens
        or metadata.pcp_partitioned
        or window != _PAGE
        or not _supported_query(q, rope)
        or window_kv.shape[1:] != (_PAGE, 1, C8_ROW_BYTES)
        or not 0 < window_kv.shape[0] < 2**25
        or window_kv.dtype != torch.float8_e4m3fn
        or window_kv.device != q.device
        or not window_kv.is_contiguous()
        or table.dtype != torch.int32
        or table.device != q.device
        or table.ndim != 2
        or not table.numel()
        or not 0 < metadata.seq_lens.numel() <= table.shape[0]
    ):
        return None
    history = _history_pages(q, *selection)
    if history is None:
        return None
    kv, pages, indices = history
    window_pages, ends, live = _window_pages(metadata, table, tokens)
    lengths = live.int() * (GLM54_INDEX_TOPK * _PAGE)
    out, _ = op(
        _pack_query(q, rope),
        window_kv,
        kv,
        window_pages,
        pages,
        indices,
        ends,
        lengths,
        softmax_scale=scale,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].masked_fill(~live[:, None, None], 0)
