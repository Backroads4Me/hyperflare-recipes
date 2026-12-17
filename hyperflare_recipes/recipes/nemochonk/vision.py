# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk Pixtral patch uploads and generation-scoped image feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.pixtral_vision_sm103 import (
    PixtralVisionMetadata,
    PreparedPixtralVisionEncoder,
)
from ignition.components.vision_delivery import PreparedFeaturePublication

from .config import (
    VISION_MAX_GRID,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCHES_PER_FEATURE,
)


@dataclass(frozen=True)
class VisionInputs:
    """Host-to-device upload buffers shared across all captured Pixtral vision buckets."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        patches = max(VISION_PATCH_CAPACITIES)
        return cls(
            vision_pixel_values=torch.zeros(
                (patches, VISION_PATCH_FEATURES), dtype=torch.float32, device=device
            ),
            vision_position_ids=torch.full((patches, 2), -1, dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros(1, dtype=torch.int32, device=device),
            vision_num_features=torch.zeros(1, dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros(1, dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedNemoChonkVisionGeneration:
    """Validate uploaded Pixtral patches, run one captured vision bucket, and publish features."""

    def __init__(
        self,
        encoder: PreparedPixtralVisionEncoder,
        inputs: VisionInputs,
        state,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ) -> None:
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def __call__(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        r = s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count = i.vision_num_patches
        offset = i.vision_feature_offset
        features = count // VISION_PATCHES_PER_FEATURE

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = (
            current
            & (count > 0)
            & (count <= capacity)
            & (count % VISION_PATCHES_PER_FEATURE == 0)
            & (i.vision_num_features == features)
        )
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | (
            (s.generation[slot] == i.vision_generation) & (s.count[slot] == offset)
        )
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < VISION_MAX_GRID))).all()

        # Verify the final active patch describes an even 2x2-mergeable (H_p, W_p) grid matching count.
        last_idx = (count - 1).clamp(0, capacity - 1).long()
        last_pos = positions[last_idx].reshape(2)
        h_p = last_pos[0] + 1
        w_p = last_pos[1] + 1
        valid &= (h_p >= 2) & (w_p >= 2) & ((h_p % 2) == 0) & ((w_p % 2) == 0)
        valid &= (h_p * w_p) == count.long()

        errors = (~valid).to(torch.int32)
        usable = valid & live[:, None]
        e.metadata.position_ids.copy_(torch.where(usable, positions, -1))
        e.metadata.cu_seqlens.copy_(torch.where(valid, i.vision_cu_seqlens, 0))
        e.metadata.num_patches.copy_(torch.where(valid, count, 0))

        masked_pixels = torch.where(usable, pixels, 0.0)
        output = e(masked_pixels)

        valid_features = e.metadata.num_patches // VISION_PATCHES_PER_FEATURE
        feature_live = (
            torch.arange(capacity // VISION_PATCHES_PER_FEATURE, device=count.device)
            < valid_features
        )
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, valid_features, errors)
