# SPDX-License-Identifier: Apache-2.0
"""Regression and contract tests for ReadOnlyFnFusedM18 wiring and mHC wait_pdl safety."""

from __future__ import annotations

import ast
import contextlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import mhc_overlap
from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC, supports_readonly_fn_fused_m18


def test_decoder_never_calls_start_sinkhorn_with_wait_pdl_false() -> None:
    """DeepSeek-V4.1 decoder must never pass wait_pdl=False to start_sinkhorn.

    SplitLaggedMHC.start_sinkhorn allocates partials/pre/post/comb via torch.empty
    (Ignition ScratchPool during capture), which legally aliases dead input/output
    slots of immediate PDL predecessors (q_b DenseGemm, snapshot_append, prior mHC).
    Passing wait_pdl=False omits griddepcontrol_wait() and creates a WAR hazard.
    """
    import hyperflare_recipes.recipes.deepseek41.decoder as decoder_mod

    tree = ast.parse(Path(inspect.getsourcefile(decoder_mod)).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "start_sinkhorn":
                for kw in node.keywords:
                    if kw.arg == "wait_pdl":
                        assert not (
                            isinstance(kw.value, ast.Constant) and kw.value.value is False
                        ), f"decoder.py:{node.lineno} passes wait_pdl=False to start_sinkhorn"


def test_mhc_overlap_never_passes_wait_pdl_false() -> None:
    """mhc_overlap.py must never pass wait_pdl=False to any compiler or custom op."""
    tree = ast.parse(Path(inspect.getsourcefile(mhc_overlap)).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "wait_pdl":
                    assert not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is False
                    ), f"mhc_overlap.py:{node.lineno} passes wait_pdl=False"


def test_split_lagged_mhc_rejects_wait_pdl_false() -> None:
    """SplitLaggedMHC.start_sinkhorn must reject wait_pdl=False because outputs are ScratchPool-backed."""
    dummy = object.__new__(SplitLaggedMHC)
    with pytest.raises(ValueError, match="wait_pdl=False"):
        dummy.start_sinkhorn(None, None, wait_pdl=False)  # type: ignore[arg-type]


def test_supports_readonly_fn_fused_m18_capability_probe(monkeypatch) -> None:
    """supports_readonly_fn_fused_m18 probes flag or grid helper and fails closed when absent."""
    from b12x.norm import mhc as b12x_mhc

    monkeypatch.setattr(b12x_mhc, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", False, raising=False)
    monkeypatch.setattr(b12x_mhc, "readonly_fn_fused_m18_grid_ctas", None, raising=False)
    assert supports_readonly_fn_fused_m18() is False

    monkeypatch.setattr(b12x_mhc, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", True, raising=False)
    assert supports_readonly_fn_fused_m18() is True

    monkeypatch.setattr(b12x_mhc, "MHC_SPLIT_LAGGED_SUPPORTS_FUSED_M18", False, raising=False)
    monkeypatch.setattr(b12x_mhc, "readonly_fn_fused_m18_grid_ctas", lambda *_a: 16, raising=False)
    assert supports_readonly_fn_fused_m18() is True


def test_split_lagged_mhc_arrive_counter_gating_and_runner_fallback(monkeypatch) -> None:
    """SplitLaggedMHC allocates persistent arrive_counter iff supported & tokens <= limit, and gates forwarding."""
    from b12x.norm import mhc as b12x_mhc

    recorded_persistent: list[torch.Tensor] = []
    monkeypatch.setattr(b12x_mhc, "supports_split_lagged", lambda *_a, **_kw: True)
    monkeypatch.setattr(b12x_mhc, "split_lagged_partials_shape", lambda t, h: (t, 2, 25))
    monkeypatch.setattr(b12x_mhc, "SPLIT_LAGGED_FUSED_MAX_TOKENS", 8, raising=False)
    monkeypatch.setattr(mhc_overlap, "persistent_copy", lambda t: (recorded_persistent.append(t) or t))
    monkeypatch.setattr(mhc_overlap, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(mhc_overlap, "register_finalizer", lambda session, fn: None)

    class _FakeArena(mhc_overlap.ScratchArena):
        def __init__(self):
            self.overlap = True

        @property
        def auxiliary_stream(self):
            return SimpleNamespace(cuda_stream=77)

    hidden = 64
    weights = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32),
        scale=torch.zeros((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        norm=torch.zeros((hidden,), dtype=torch.bfloat16),
    )

    def _build(tokens: int, fused_supported: bool) -> SplitLaggedMHC:
        monkeypatch.setattr(mhc_overlap, "supports_readonly_fn_fused_m18", lambda: fused_supported)
        residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
        return SplitLaggedMHC(
            (residual,),
            weights,
            session=SimpleNamespace(),
            workspace=_FakeArena(),
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
        )

    # Unsupported build -> no arrive_counter allocated.
    mhc_legacy = _build(tokens=4, fused_supported=False)
    assert mhc_legacy.arrive_counter is None

    # Supported build with tokens > SPLIT_LAGGED_FUSED_MAX_TOKENS -> no arrive_counter.
    mhc_large = _build(tokens=16, fused_supported=True)
    assert mhc_large.arrive_counter is None

    # Supported build with tokens <= SPLIT_LAGGED_FUSED_MAX_TOKENS -> persistent zero int32[1] counter.
    mhc_fused = _build(tokens=8, fused_supported=True)
    assert mhc_fused.arrive_counter is not None
    assert mhc_fused.arrive_counter.shape == (1,)
    assert mhc_fused.arrive_counter.dtype == torch.int32
    assert int(mhc_fused.arrive_counter.item()) == 0
    assert mhc_fused.arrive_counter in recorded_persistent

    # start_sinkhorn passes arrive_counter when tokens <= limit, drops it when tokens > limit.
    orig_start_op = mhc_overlap._start_mhc_fn_sinkhorn
    dispatched: list[torch.Tensor | None] = []
    monkeypatch.setattr(
        mhc_overlap,
        "_start_mhc_fn_sinkhorn",
        lambda *args: dispatched.append(args[14]),
    )
    monkeypatch.setattr(mhc_overlap, "order_barrier", lambda *_a, **_kw: None)

    res8 = torch.zeros((8, 4, hidden), dtype=torch.bfloat16)
    trig = torch.zeros((1,), dtype=torch.float32)
    mhc_fused.start_sinkhorn(res8, trig)
    assert dispatched[-1] is mhc_fused.arrive_counter

    res16 = torch.zeros((16, 4, hidden), dtype=torch.bfloat16)
    mhc_fused.start_sinkhorn(res16, trig)
    assert dispatched[-1] is None

    # _start_mhc_fn_sinkhorn runtime forwarding: passes arrive_counter iff runner accepts it.
    runner_calls: list[dict[str, object]] = []

    def _modern_runner(*_args, stream=None, arrive_counter=None):
        runner_calls.append({"kind": "modern", "stream": stream, "arrive_counter": arrive_counter})

    def _legacy_runner(*_args, stream=None):
        runner_calls.append({"kind": "legacy", "stream": stream})

    class _FakeStream:
        def __init__(self, handle=0, device=None):
            self.handle = handle
            self.device = device

        def wait_stream(self, other):
            pass

    monkeypatch.setattr(mhc_overlap.torch.cuda, "current_stream", lambda device=None: _FakeStream(0, device))
    monkeypatch.setattr(mhc_overlap.torch.cuda, "ExternalStream", _FakeStream)
    monkeypatch.setattr(mhc_overlap.torch.cuda, "stream", lambda s: contextlib.nullcontext())

    partials = torch.zeros((8, 2, 25), dtype=torch.float32)
    pre_out = torch.zeros((8, 4), dtype=torch.float32)
    post_out = torch.zeros((8, 4), dtype=torch.float32)
    comb_out = torch.zeros((8, 4, 4), dtype=torch.float32)
    counter = torch.zeros((1,), dtype=torch.int32)

    # Invoke the underlying Python implementation directly on CPU tensors.
    monkeypatch.setattr(mhc_overlap, "_compile_fn_sinkhorn", lambda *_a, **_kw: (_modern_runner, 8))
    orig_start_op._init_fn(
        res8, trig, None, weights.fn, weights.scale, weights.base,
        partials, pre_out, post_out, comb_out, 1e-6, 1e-6, 20, 77, counter,
    )
    assert runner_calls[-1]["kind"] == "modern"
    assert runner_calls[-1]["arrive_counter"] is counter

    monkeypatch.setattr(mhc_overlap, "_compile_fn_sinkhorn", lambda *_a, **_kw: (_legacy_runner, 8))
    orig_start_op._init_fn(
        res8, trig, None, weights.fn, weights.scale, weights.base,
        partials, pre_out, post_out, comb_out, 1e-6, 1e-6, 20, 77, counter,
    )
    assert runner_calls[-1]["kind"] == "legacy"
