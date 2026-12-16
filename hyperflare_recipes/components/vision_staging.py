# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Stage host-parked weight sets into forward-local VRAM copies inside captured graphs.

A vision tower parked in device-visible host memory is correct but slow: every GEMM re-reads its
weight tile per row block over PCIe. ``stage_copies`` copies each block's weights into forward-local
graph temporaries on the main stream via a single ordered custom operator so Inductor places and
reuses the staged bytes like any other temporary without hoisting all blocks' copies simultaneously.
"""

import torch

_INTEGER_VIEWS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@torch.library.custom_op("flare::stage_parked_weights", mutates_args=("destinations",))
def _stage(
    token: torch.Tensor,
    sources: list[torch.Tensor],
    destinations: list[torch.Tensor],
    kernel_copy: bool,
) -> None:
    del token
    for source, destination in zip(sources, destinations, strict=True):
        if kernel_copy:
            # Bitwise identity through an elementwise kernel: coalesced sequential loads from the
            # mapped host range, independent of memcpy-kind inference for host-mapped pointers.
            view = _INTEGER_VIEWS[destination.element_size()]
            torch.bitwise_or(source.view(view), 0, out=destination.view(view))
        else:
            destination.copy_(source, non_blocking=True)


@_stage.register_fake
def _fake_stage(token, sources, destinations, kernel_copy):
    pass


def stage_copies(token, sources, *, kernel_copy=False):
    """Functional staging (Inductor-planned forwards): copy ``sources`` (name -> parked tensor) into new contiguous
    forward-local tensors on the current stream and return them by name.

    The destinations are graph temporaries, so the compiler places them in the forward's combined pool and reuses
    their bytes once their consumers have run; with one stream there is nothing to fork or join. ``token`` is a
    tensor the copies must follow (for example the previous block's output): the op reads it, so the compiler
    cannot hoist the copies above that work and keep many slot sets live at once.
    """
    names = tuple(sources)
    destinations = [
        torch.empty(
            tuple(sources[name].shape), dtype=sources[name].dtype, device=token.device
        )
        for name in names
    ]
    _stage(token, [sources[name] for name in names], destinations, bool(kernel_copy))
    return dict(zip(names, destinations))
