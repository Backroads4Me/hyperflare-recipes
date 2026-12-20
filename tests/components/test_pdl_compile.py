# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for same-stream Triton PDL compile options."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components.pdl_compile import (
    pdl_compile_options,
    supports_triton_pdl,
)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), False),
        ((8, 7), False),
        ((8, 9), False),
        ((9, 0), True),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), True),
        ((12, 1), True),
    ],
)
def test_supports_triton_pdl_gates_on_cuda_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: capability)

    assert supports_triton_pdl(torch.device("cuda", 0)) is expected
    assert supports_triton_pdl("cuda:0") is expected
    assert supports_triton_pdl(0) is expected


def test_supports_triton_pdl_rejects_non_cuda_rocm_and_unavailable(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))

    assert supports_triton_pdl(None) is False
    assert supports_triton_pdl(True) is False
    assert supports_triton_pdl("cpu") is False
    assert supports_triton_pdl(torch.device("cpu")) is False
    assert supports_triton_pdl(object()) is False

    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert supports_triton_pdl("cuda:0") is False

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert supports_triton_pdl("cuda:0") is False


def test_pdl_compile_options_merges_without_mutating_base(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))

    assert pdl_compile_options("cuda:0") == {"triton.enable_pdl": True}

    base = {"reorder_for_peak_memory": False}
    merged = pdl_compile_options("cuda:0", base)
    assert merged == {"reorder_for_peak_memory": False, "triton.enable_pdl": True}
    assert base == {"reorder_for_peak_memory": False}

    explicit_off = {"triton.enable_pdl": False, "reorder_for_peak_memory": False}
    assert pdl_compile_options("cuda:0", explicit_off) == explicit_off


def test_pdl_compile_options_leaves_unsupported_devices_unchanged(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 7))

    assert pdl_compile_options("cuda:0") is None
    base = {"reorder_for_peak_memory": False}
    merged = pdl_compile_options("cuda:0", base)
    assert merged == {"reorder_for_peak_memory": False}
    assert merged is not base
