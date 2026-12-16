# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for collectives, ring_commit, and mxfp4_indexer opt-in fast paths."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives, mxfp4_indexer, ring_commit
from hyperflare_recipes.fixtures import mxfp4_indexer as mxfp4_indexer_fixtures


def test_create_dma_all_reduce_runtime_capability_gating_and_defaults(monkeypatch) -> None:
    """use_memop_sync and sym_ag_fast_mode preserve defaults and gate on DmaAllReduce signature."""
    from b12x.comm import pcie

    calls: list[dict[str, object]] = []

    class _LegacyDma:
        def __init__(self, *, exchange_group, device, max_bytes, ipc=None):
            calls.append(
                dict(
                    kind="legacy",
                    exchange_group=exchange_group,
                    device=device,
                    max_bytes=max_bytes,
                    ipc=ipc,
                )
            )

    monkeypatch.setattr(pcie, "DmaAllReduce", _LegacyDma)
    collectives.create_dma_all_reduce_runtime("pg", "cuda:0", max_tokens=16, hidden_size=512)
    assert calls[-1] == dict(kind="legacy", exchange_group="pg", device="cuda:0", max_bytes=16 * 512 * 2, ipc=None)

    # Capability-gated sym_ag_fast_mode is omitted on legacy builds.
    collectives.create_dma_all_reduce_runtime(
        "pg", "cuda:0", max_tokens=16, hidden_size=512, sym_ag_fast_mode=1
    )
    assert calls[-1] == dict(kind="legacy", exchange_group="pg", device="cuda:0", max_bytes=16 * 512 * 2, ipc=None)

    # Explicit use_memop_sync=True fails closed on legacy builds.
    with pytest.raises(TypeError, match="use_memop_sync"):
        collectives.create_dma_all_reduce_runtime(
            "pg", "cuda:0", max_tokens=16, hidden_size=512, use_memop_sync=True
        )

    class _ModernDma:
        def __init__(
            self,
            *,
            exchange_group,
            device,
            max_bytes,
            ipc=None,
            use_memop_sync: bool = True,
            sym_ag_fast_mode: int = 0,
        ):
            calls.append(
                dict(
                    kind="modern",
                    exchange_group=exchange_group,
                    device=device,
                    max_bytes=max_bytes,
                    ipc=ipc,
                    use_memop_sync=use_memop_sync,
                    sym_ag_fast_mode=sym_ag_fast_mode,
                )
            )

    monkeypatch.setattr(pcie, "DmaAllReduce", _ModernDma)
    # Default call pins use_memop_sync=False and leaves sym_ag_fast_mode untouched.
    collectives.create_dma_all_reduce_runtime("pg", "cuda:0", max_tokens=8, hidden_size=256)
    assert calls[-1]["use_memop_sync"] is False
    assert calls[-1]["sym_ag_fast_mode"] == 0

    # Opt-in call forwards both fields; prefill wrapper forwards them too.
    collectives.create_prefill_dma_all_reduce_runtime(
        "pg", "cuda:0", max_tokens=8, hidden_size=256, use_memop_sync=True, sym_ag_fast_mode=2
    )
    assert calls[-1]["use_memop_sync"] is True
    assert calls[-1]["sym_ag_fast_mode"] == 2
    assert (
        collectives.create_prefill_dma_all_reduce_runtime(
            "pg",
            "cuda:0",
            max_tokens=8,
            hidden_size=256,
            async_transfer_enabled=True,
            use_memop_sync=True,
            sym_ag_fast_mode=2,
        )
        is None
    )

    class _VarKwDma:
        def __init__(self, **kwargs):
            calls.append(dict(kind="varkw", **kwargs))

    monkeypatch.setattr(pcie, "DmaAllReduce", _VarKwDma)
    collectives.create_dma_all_reduce_runtime(
        "pg", "cuda:0", max_tokens=4, hidden_size=128, use_memop_sync=True, sym_ag_fast_mode=1
    )
    assert calls[-1]["use_memop_sync"] is True
    assert calls[-1]["sym_ag_fast_mode"] == 1

    # Type validation.
    with pytest.raises(ValueError, match="use_memop_sync"):
        collectives.create_dma_all_reduce_runtime(
            "pg", "cuda:0", max_tokens=4, hidden_size=128, use_memop_sync=1  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="sym_ag_fast_mode"):
        collectives.create_dma_all_reduce_runtime(
            "pg", "cuda:0", max_tokens=4, hidden_size=128, sym_ag_fast_mode=True
        )
    with pytest.raises(ValueError, match="sym_ag_fast_mode"):
        collectives.create_dma_all_reduce_runtime(
            "pg", "cuda:0", max_tokens=4, hidden_size=128, sym_ag_fast_mode=-1
        )


def test_ring_commit_compact_staging_layout_and_kernel_offset(monkeypatch) -> None:
    """PreparedRingCommit defaults to window+capacity staging and shrinks when compact_staging=True."""

    class _FakeCudaTensor:
        def __init__(self, shape, dtype, stride=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = torch.device("cuda", 0)
            self.ndim = len(self.shape)
            if stride is None:
                s = []
                acc = 1
                for dim in reversed(self.shape):
                    s.append(acc)
                    acc *= dim
                self._stride = tuple(reversed(s))
            else:
                self._stride = tuple(stride)

        def stride(self, dim):
            return self._stride[dim]

        def numel(self):
            total = 1
            for dim in self.shape:
                total *= dim
            return total

        def zero_(self):
            return self

    allocated: list[tuple[tuple[int, ...], torch.dtype]] = []
    launched: list[tuple[tuple[int, ...], tuple[object, ...]]] = []

    def _fake_bind_scratch(specs, *, device, workspace=None):
        shape, dtype = specs["staging"]
        allocated.append((shape, dtype))
        return {"staging": _FakeCudaTensor(shape, dtype)}

    class _FakeWrappedKernel:
        def __getitem__(self, grid):
            def _launch(*args):
                launched.append((grid, args))

            return _launch

    import ignition.preparation.scratch as scratch_mod

    monkeypatch.setattr(scratch_mod, "bind_scratch", _fake_bind_scratch)
    monkeypatch.setattr(ring_commit, "persistent_copy", lambda tensor: tensor)
    monkeypatch.setattr(ring_commit, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(
        ring_commit.torch,
        "tensor",
        lambda data, dtype=None, device=None: _FakeCudaTensor((len(data),), dtype or torch.int64),
    )
    monkeypatch.setattr(ring_commit.torch.library, "wrap_triton", lambda fn: _FakeWrappedKernel())

    window_tokens, token_capacity, record_bytes = 128, 8, 528
    offsets = (0, window_tokens * record_bytes)
    backing = _FakeCudaTensor((4, 2 * window_tokens * record_bytes), torch.uint8)
    rows = _FakeCudaTensor((3,), torch.int64)
    starts = _FakeCudaTensor((3,), torch.int64)
    counts = _FakeCudaTensor((3,), torch.int32)

    default_op = ring_commit.PreparedRingCommit(
        backing,
        offsets,
        rows,
        starts,
        token_capacity=token_capacity,
        window_tokens=window_tokens,
        record_bytes=record_bytes,
    )
    assert default_op.compact_staging is False
    assert default_op.staging_offset == window_tokens
    assert default_op.staging_shape == (2, 3, (window_tokens + token_capacity) * record_bytes)
    default_op(counts, staging=default_op.staging, rows=rows, starts=starts)
    assert launched[-1][0] == (token_capacity, 3, 2)
    assert launched[-1][1][-1] == window_tokens

    compact_op = ring_commit.PreparedRingCommit(
        backing,
        offsets,
        rows,
        starts,
        token_capacity=token_capacity,
        window_tokens=window_tokens,
        record_bytes=record_bytes,
        compact_staging=True,
    )
    assert compact_op.compact_staging is True
    assert compact_op.staging_offset == 0
    assert compact_op.staging_shape == (2, 3, token_capacity * record_bytes)
    compact_op(counts, staging=compact_op.staging, rows=rows, starts=starts)
    assert launched[-1][0] == (token_capacity, 3, 2)
    assert launched[-1][1][-1] == 0

    with pytest.raises(ValueError, match="compact_staging"):
        ring_commit.PreparedRingCommit(
            backing,
            offsets,
            rows,
            starts,
            token_capacity=token_capacity,
            window_tokens=window_tokens,
            record_bytes=record_bytes,
            compact_staging=1,  # type: ignore[arg-type]
        )

    assert "STAGING_OFFSET" in inspect.signature(ring_commit._commit.fn).parameters


def test_mxfp4_indexer_max_kv_len_capability_gating_and_fixture_cache_key(monkeypatch) -> None:
    """_dsa_caps_supports_max_kv_len gates Caps(max_kv_len=...) and fixture cache keys include it."""

    @dataclass
    class _LegacyCaps:
        device: object
        num_q_heads: int
        max_q_rows: int
        max_page_table_width: int
        topk: int
        page_size: int
        cache_format: str
        mode: str
        max_candidates: int = 0
        candidate_topk_blocks: int = 0

    @dataclass
    class _ModernCaps(_LegacyCaps):
        max_kv_len: int = 0

    recorded_caps: list[object] = []

    def _fake_plan(caps, *, invocation):
        recorded_caps.append(caps)
        return SimpleNamespace(request=lambda **kw: ("req", kw), handle=1, scratch_specs=lambda: ())

    monkeypatch.setattr(mxfp4_indexer.dsa, "invocation_from_tensors", lambda caps, **kw: ("inv", caps))
    monkeypatch.setattr(mxfp4_indexer.dsa, "plan", _fake_plan)
    monkeypatch.setattr(mxfp4_indexer, "declare", lambda session, reqs: None)
    monkeypatch.setattr(mxfp4_indexer, "register_finalizer", lambda session, fn, **kw: None)

    query = torch.zeros((4, 32, 128), dtype=torch.bfloat16)
    weights = torch.zeros((4, 32), dtype=torch.float32)
    cache = torch.zeros((16, 64 * 68), dtype=torch.uint8)
    pages = torch.zeros((4, 8), dtype=torch.int32)
    lengths = torch.zeros((4,), dtype=torch.int32)
    active = torch.zeros((1,), dtype=torch.int32)
    output = torch.zeros((4, 512), dtype=torch.int32)

    # Legacy Caps: _dsa_caps_supports_max_kv_len() is False and max_kv_len is omitted.
    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", _LegacyCaps)
    assert mxfp4_indexer._dsa_caps_supports_max_kv_len() is False
    mxfp4_indexer.PreparedMXFP4Indexer(
        query,
        weights,
        cache,
        pages,
        lengths,
        active,
        output,
        page_size=64,
        session=SimpleNamespace(),
        name="idx_legacy",
        workspace=SimpleNamespace(),
        max_kv_len=2048,
    )
    assert not hasattr(recorded_caps[-1], "max_kv_len")

    # Modern Caps: default max_kv_len=0 omits it (leaves Caps default 0); positive passes it.
    monkeypatch.setattr(mxfp4_indexer.dsa, "Caps", _ModernCaps)
    assert mxfp4_indexer._dsa_caps_supports_max_kv_len() is True
    mxfp4_indexer.PreparedMXFP4Indexer(
        query,
        weights,
        cache,
        pages,
        lengths,
        active,
        output,
        page_size=64,
        session=SimpleNamespace(),
        name="idx_default",
        workspace=SimpleNamespace(),
    )
    assert recorded_caps[-1].max_kv_len == 0

    mxfp4_indexer.PreparedMXFP4Indexer(
        query,
        weights,
        cache,
        pages,
        lengths,
        active,
        output,
        page_size=64,
        session=SimpleNamespace(),
        name="idx_bounded",
        workspace=SimpleNamespace(),
        max_kv_len=4096,
    )
    assert recorded_caps[-1].max_kv_len == 4096

    with pytest.raises(ValueError, match="max_kv_len"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query,
            weights,
            cache,
            pages,
            lengths,
            active,
            output,
            page_size=64,
            session=SimpleNamespace(),
            name="idx_bad_bool",
            workspace=SimpleNamespace(),
            max_kv_len=True,
        )
    with pytest.raises(ValueError, match="max_kv_len"):
        mxfp4_indexer.PreparedMXFP4Indexer(
            query,
            weights,
            cache,
            pages,
            lengths,
            active,
            output,
            page_size=64,
            session=SimpleNamespace(),
            name="idx_bad_neg",
            workspace=SimpleNamespace(),
            max_kv_len=-1,
        )

    # Fixture acquire_inputs distinguishes cache entries by max_kv_len (and handles missing field).
    seen_keys: list[object] = []

    def _fake_benchmark_resource(session, key, factory):
        seen_keys.append(key)
        return key

    monkeypatch.setattr(mxfp4_indexer_fixtures, "benchmark_resource", _fake_benchmark_resource)
    args = {"q_mxfp4": torch.zeros((4, 32, 64), dtype=torch.uint8), "index_k_cache": cache}
    k_legacy = mxfp4_indexer_fixtures.acquire_inputs(
        SimpleNamespace(caps=SimpleNamespace(max_page_table_width=8, page_size=64)), args, None
    )
    k_zero = mxfp4_indexer_fixtures.acquire_inputs(
        SimpleNamespace(caps=SimpleNamespace(max_page_table_width=8, page_size=64, max_kv_len=0)),
        args,
        None,
    )
    k_bounded = mxfp4_indexer_fixtures.acquire_inputs(
        SimpleNamespace(caps=SimpleNamespace(max_page_table_width=8, page_size=64, max_kv_len=4096)),
        args,
        None,
    )
    assert k_legacy == k_zero
    assert k_bounded != k_zero
    assert k_bounded[1][:3] == (8, 64, 4096)
