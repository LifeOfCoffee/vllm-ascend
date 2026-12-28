# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FlashInfer Ascend paged attention for GLM-5.4 HiSparse FP8 attention."""

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from weakref import ReferenceType, ref

import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view, map_c8_physical_indices
from vllm_ascend.hisparse.cache_ops import HOST_PLAN_BITMAP_WORDS
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK
from vllm_ascend.ops.triton.hisparse import pack_c8_gather_plan

_PAGE = 128
_HEADS = 64
_MAX_HOST_PAGES = 16385


@lru_cache(maxsize=3)
def load_op(name: str) -> Callable | None:
    """Resolve the optional wheel before selecting the refill path or capturing a graph."""
    try:
        from flashinfer import glm_v5

        # FlashInfer also exposes the Python entry without its optional DSL.
        # Resolve both before a launch can advance HiSparse residency.
        import_module("catlass.tla")
        if name == "mixed_qsfa_gather":
            # The generic dispatcher marks this op NOT_CAPTURABLE. Use the same
            # exported launch as capture_full_miss_graph, without nesting graphs.
            if import_module("flashinfer.config").jit_disabled():
                return None
            kernels = import_module("flashinfer.catlass_dsl.models.glm_v5.mixed_qsfa_gather.kernels")
            return kernels.run_full_miss_fused
        return getattr(glm_v5, name)
    except (ImportError, AttributeError, OSError) as error:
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


class QSFAGather:
    """Fuse the C8 leader's mapped Host reads, Hot writes and first-pass attention."""

    def __init__(self, op: Callable):
        self.op = op
        self._host: ReferenceType[torch.Tensor] | None = None
        self._warmed: set[int] = set()
        self._keepalive: list = []

    def __call__(self, q, rope, cache, slots, plan, host, scale):
        if not _supported_query(q, rope):
            return None
        rows = q.shape[0]
        # The bound Host view carries the registered NPU address, including its layer offset.
        if (
            host.device != q.device
            or host.dtype != torch.float8_e4m3fn
            or host.shape[1:] != (1, C8_ROW_BYTES)
            or not host.is_contiguous()
            or not 0 < host.shape[0] <= _MAX_HOST_PAGES * _PAGE
            or host.shape[0] % _PAGE
            or cache.device != q.device
            or cache.dtype != host.dtype
            or cache.ndim != 3
            or cache.shape[-1] != C8_ROW_BYTES
            or slots.shape != (rows, GLM54_INDEX_TOPK)
            or plan.shape != (rows, GLM54_INDEX_TOPK + HOST_PLAN_BITMAP_WORDS)
            or slots.device != q.device
        ):
            return None
        # The resolver already mapped the slots across interleaved pages. Preserve
        # the physical gaps and alias the actual allocation for in-place refill.
        flat, _, _, _ = c8_storage_view(cache)
        if flat.shape[0] % _PAGE:
            return None
        hot = flat.view(torch.uint8).view(-1, _PAGE, 1, C8_ROW_BYTES)

        capturing = torch.npu.is_current_stream_capturing()
        if self._host is None or self._host() is not host:
            # Rebinding invalidates the old graphs. Never reuse their warmup state or buffers.
            self._host = ref(host)
            self._warmed.clear()
            self._keepalive.clear()
        if capturing and rows not in self._warmed:
            return None

        source, target, counts = pack_c8_gather_plan(plan, slots)
        # Use the wheel's graph launch directly inside the caller's ACLGraph.
        # Keep padded queries, scratch, outputs and executors alive across DSL cache eviction.
        out = self.op(
            torch.cat((q, rope), dim=-1),
            host.data_ptr(),
            host.shape[0],
            hot,
            source,
            target,
            miss_counts=counts,
            softmax_scale=scale,
            sparse_mode=0,
            decode_batch=True,
            keepalive=self._keepalive if capturing else None,
        )
        if not capturing:
            self._warmed.add(rows)
        # The DSL caches its output by input addresses. Give each caller independent storage.
        return out.clone(memory_format=torch.contiguous_format)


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


def _prefill_layout(metadata):
    # The staged/resident table already excludes the decode requests.
    first = metadata.num_decodes
    offsets = metadata.query_start_loc[first:] - metadata.num_decode_tokens
    return offsets.int().contiguous(), metadata.seq_lens[first:].int().contiguous()


def _supported_prefill(q, kv, table, logical, lengths):
    return (
        kv.shape[1:] == (_PAGE, 1, C8_ROW_BYTES)
        and kv.dtype == torch.float8_e4m3fn
        and kv.is_contiguous()
        and kv.device == table.device == logical.device == q.device
        and logical.shape == (q.shape[0], GLM54_INDEX_TOPK)
        and table.ndim == 2
        and table.shape[0] == lengths.numel()
        and table.numel() > 0
    )


def try_qsfa_prefill(op, q, rope, kv, table, logical, metadata, scale):
    if not _supported_query(q, rope):
        return None
    offsets, lengths = _prefill_layout(metadata)
    if not _supported_prefill(q, kv, table, logical, lengths):
        return None
    out, _ = op(
        _pack_query(q, rope),
        kv,
        logical.int().contiguous(),
        table.int().contiguous(),
        lengths,
        cu_seqlens_q=offsets,
        softmax_scale=scale,
        sparse_mode=3,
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


def _qsmla_prefill(impl, q, rope, logical, metadata, window_kv, table):
    # A staging buffer may have been reused by another layer since Loop1.
    # Acquire this layer's view again, without changing the decode residency.
    history = impl._c8_resident_prefill_view(metadata)
    if history is None:
        history = impl._stage_prefill_pages(metadata)[:2]
    cache, pages = history
    offsets, lengths = _prefill_layout(metadata)
    if not _supported_prefill(q, cache.unsqueeze(2), pages, logical, lengths):
        return None
    # Both banks are indexed in the request's original token coordinates.
    # CSA applies right-aligned causality before reading the 128-token window.
    out, _ = impl._qsmla_csa_op(
        _pack_query(q, rope),
        window_kv,
        cache.unsqueeze(2),
        table[metadata.num_decodes : metadata.num_decodes + lengths.numel()].int().contiguous(),
        pages.int().contiguous(),
        logical.int().contiguous(),
        lengths,
        lengths,
        cu_seqlens_q=offsets,
        softmax_scale=impl.scale,
        backend="catlass_dsl",
    )
    return out[:, : q.shape[1]].contiguous()


def try_qsmla_csa(impl, q, rope, logical, metadata, window_kv, table, window):
    """Attend jointly to the retained Loop1 rows and the current Loop2 window."""
    tokens = q.shape[0]
    if (
        metadata.pcp_partitioned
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
    decode = metadata.num_decode_tokens
    if not 0 <= decode <= tokens or bool(metadata.num_prefills) != (decode < tokens):
        return None
    # Check both paths before launching either part of a mixed batch.
    if decode:
        if impl._loop_decode_kv is None:
            return None
        history = _history_pages(q[:decode], *impl._loop_decode_kv)
        if history is None:
            return None
    if metadata.num_prefills:
        prefill = _qsmla_prefill(impl, q[decode:], rope[decode:], logical[decode:], metadata, window_kv, table)
        if prefill is None or not decode:
            return prefill
    kv, pages, indices = history
    window_pages, ends, live = _window_pages(metadata, table, decode)
    lengths = live.int() * (GLM54_INDEX_TOPK * _PAGE)
    out, _ = impl._qsmla_csa_op(
        _pack_query(q[:decode], rope[:decode]),
        window_kv,
        kv,
        window_pages,
        pages,
        indices,
        ends,
        lengths,
        softmax_scale=impl.scale,
        backend="catlass_dsl",
    )
    first = out[:, : q.shape[1]].masked_fill(~live[:, None, None], 0)
    return torch.cat((first, prefill)) if metadata.num_prefills else first
