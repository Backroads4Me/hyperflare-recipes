# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe registration, frontend asset packaging, Helios contract validation, and CLI planning tests for Mistral 5."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes import recipes
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5 import contract, frontend
from hyperflare_recipes.recipes.mistral5.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.pool import PAGE_TOKENS, continuation_layout, page_specs
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
from hyperflare_recipes.recipes.mistral5.vision_state import PATCH_CAPACITIES
from ignition import planning
from ignition.components.capacity import serving_modes, speculative_token_capacity
from ignition.components.completion import VECTOR_TOKENS_FIELD
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature, PreparedExecution

_PINNED_REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
_PINNED_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
_SNAPSHOT_CANDIDATE = (
    Path.home()
    / ".cache/huggingface/hub"
    / f"models--{_PINNED_REPO.replace('/', '--')}"
    / "snapshots"
    / _PINNED_REVISION
)


def _require_snapshot() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(_SNAPSHOT_CANDIDATE)))
    if not (path / "params.json").is_file() or not (path / "tekken.json").is_file():
        pytest.skip(f"Mistral 5 pinned snapshot not cached at {path}")
    return path


def _synthetic_catalog(
    snapshot: Path,
    *,
    include_vision: bool = True,
    include_mtp: bool = True,
    world_size: int = 1,
    max_concurrency: int = 4,
    prefill_chunk: int = 2048,
):
    model_cfg = Mistral5Config.load(snapshot)
    shard = TensorParallelShard(0, world_size)
    params = replace(
        RECIPE.parameters,
        max_concurrency=max_concurrency,
        prefill_chunk=prefill_chunk,
        vision=replace(RECIPE.parameters.vision, language_model_only=not include_vision),
        speculation=RECIPE.parameters.speculation if include_mtp else None,
    )
    cfg = PreparationConfig(parameters=params, devices=tuple(range(world_size)))
    slots = cfg.request_capacity
    blocks = cfg.context // PAGE_TOKENS
    pages = cfg.preparation_pages
    layout = continuation_layout(
        model_cfg,
        shard,
        speculative_tokens=cfg.max_draft_tokens,
        include_mtp=cfg.mtp,
        mtp_trailing_pages=cfg.mtp,
    )
    state_rows = slots + 2
    pool_pages = {
        name: torch.zeros((pages, *shape), dtype=torch.uint8)
        for name, shape in page_specs(model_cfg, shard, include_mtp=cfg.mtp)
    }
    pool = SimpleNamespace(
        layout=layout,
        backing=torch.zeros((state_rows, layout.row_bytes), dtype=torch.uint8),
        memory_capacity=torch.tensor([state_rows, pages], dtype=torch.int64),
        pages=pool_pages,
    )
    mask_words = (frontend.VOCABULARY + 31) // 32
    buffers: dict[str, torch.Tensor] = {
        "request_state_rows": torch.zeros((slots, 8), dtype=torch.int64),
        "row_slot_ids": torch.full((slots,), -1, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "token_ids": torch.zeros(cfg.prefill_chunk_size, dtype=torch.int64),
        "page_tables": torch.full((slots, blocks), -1, dtype=torch.int32),
        "sample_enabled": torch.zeros(slots, dtype=torch.int32),
        "state_request_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_source_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_destination_slots": torch.full((slots,), -1, dtype=torch.int64),
        "state_operation": torch.zeros(slots, dtype=torch.int32),
        "state_expected_consumed": torch.full((slots,), -1, dtype=torch.int64),
        "state_num_ops": torch.zeros(1, dtype=torch.int32),
        "admission_count": torch.zeros(1, dtype=torch.int32),
        "admission_slots": torch.full((slots,), -1, dtype=torch.int32),
        "admission_generations": torch.zeros(slots, dtype=torch.int64),
        "admission_seed_bits": torch.zeros(slots, dtype=torch.int64),
        "admission_parameters": torch.zeros((slots, 6), dtype=torch.float32),
        "admission_top_k": torch.zeros(slots, dtype=torch.int32),
        "admission_max_new_tokens": torch.zeros(slots, dtype=torch.int64),
        "admission_eos_token_ids": torch.full((slots, 8), -1, dtype=torch.int64),
        "admission_eos_count": torch.zeros(slots, dtype=torch.int32),
        "admission_histogram": torch.zeros((slots, frontend.VOCABULARY), dtype=torch.int32),
        "admission_grammar_mask": torch.full((slots, mask_words), -1, dtype=torch.int32),
        "admission_grammar_enabled": torch.zeros(slots, dtype=torch.int32),
        "state_pool": pool.backing,
        "memory_capacity": pool.memory_capacity,
        "sampling_grammar_mask": torch.full((slots, mask_words), -1, dtype=torch.int32),
        "request_pending_token": torch.full((slots,), -1, dtype=torch.int64),
        "frame_index": torch.zeros(1, dtype=torch.int32),
        "submission_sequence": torch.zeros(1, dtype=torch.int64),
        "completion_records": torch.zeros(
            (2, slots, VECTOR_TOKENS_FIELD + cfg.completion_token_capacity),
            dtype=torch.int64,
        ),
    }
    if cfg.mtp:
        buffers["draft_page_tables"] = torch.full((slots, blocks), -1, dtype=torch.int32)
    if include_vision:
        buffers.update(
            {
                "vision_pixel_values": torch.zeros((max(PATCH_CAPACITIES), 588), dtype=torch.float32),
                "vision_position_ids": torch.zeros((max(PATCH_CAPACITIES), 2), dtype=torch.int64),
                "vision_cu_seqlens": torch.zeros(2, dtype=torch.int32),
                "vision_num_patches": torch.zeros(1, dtype=torch.int32),
                "vision_slot": torch.full((1,), -1, dtype=torch.int32),
                "vision_generation": torch.zeros(1, dtype=torch.int64),
                "vision_feature_offset": torch.zeros(1, dtype=torch.int32),
                "vision_token_indices": torch.full((cfg.prefill_chunk_size,), -1, dtype=torch.int32),
                "vision_feature_slot": torch.full((1,), -1, dtype=torch.int32),
            }
        )

    signatures: dict[str, GraphSignature] = {}
    if include_vision:
        v_fields = (
            "vision_pixel_values",
            "vision_position_ids",
            "vision_cu_seqlens",
            "vision_num_patches",
            "vision_slot",
            "vision_generation",
            "vision_feature_offset",
            "vision_feature_slot",
        )
        for cap in PATCH_CAPACITIES:
            signatures[f"vision{cap}"] = GraphSignature("vision", 1, cap, v_fields)

    base_prefill = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    base_decode = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
    )
    spec_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        "draft_page_tables",
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    admission_fields = tuple(k for k in buffers if k.startswith("admission_"))
    command_fields = tuple(k for k in buffers if k.startswith("state_") and k != "state_pool")

    for enabled in serving_modes(cfg.mtp, cfg.mtp_only):
        suffix = "-no-mtp" if cfg.mtp and not enabled else ""
        for cap in cfg.prefill_capacities:
            p_fields = list(base_prefill)
            if enabled:
                p_fields.append("draft_page_tables")
            if include_vision:
                p_fields.extend(("vision_token_indices", "vision_feature_slot"))
            signatures[f"prefill{cap}{suffix}"] = GraphSignature(
                "prefill", 1, cap, tuple(p_fields), speculation_enabled=enabled
            )
        if not enabled:
            for b_cap in cfg.batch_capacities:
                signatures[f"decode{b_cap}"] = GraphSignature(
                    "decode", b_cap, 1, base_decode, speculation_enabled=False
                )
        for b_cap in cfg.batch_capacities:
            signatures[f"resume{b_cap}{suffix}"] = GraphSignature(
                "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask"), speculation_enabled=enabled
            )
            for mode in ("init", "restore", "snapshot"):
                m_fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission_fields)
                signatures[f"{mode}{b_cap}{suffix}"] = GraphSignature(
                    mode,
                    b_cap,
                    1,
                    (*m_fields, "page_tables", *(("draft_page_tables",) if enabled else ()), *command_fields),
                    speculation_enabled=enabled,
                )
    if cfg.mtp:
        for b_cap, width in cfg.speculative_shapes:
            signatures[f"speculative{b_cap}x{width}"] = GraphSignature(
                "speculative", b_cap, width, spec_fields, speculation_enabled=True
            )

    model_contract = contract.prepare(
        signatures,
        buffers,
        pool,
        image_slots=cfg.image_concurrency,
        vocabulary=frontend.VOCABULARY,
        draft_lag=1 if cfg.mtp else None,
        include_vision=include_vision,
        page_tokens=PAGE_TOKENS,
    )
    bundle = PreparedExecution(
        buffers=buffers,
        signatures=signatures,
        graphs=dict.fromkeys(signatures),
        max_active=cfg.max_active,
        device=0,
        estimated_durations_ns=dict.fromkeys(signatures, 1),
    )
    bundle._validate_resources = lambda: (
        1,
        list(range(1, len(signatures) + 1)),
        [(tensor.data_ptr(), tensor.nbytes) for tensor in buffers.values()],
    )
    manifest = PreparedExecution.manifest(bundle, all_variants=False)
    return cfg, model_contract, manifest


@pytest.mark.parametrize("alias", ["nemochonk-nano", "mistral5", _PINNED_REPO])
def test_recipe_resolution_aliases(alias: str) -> None:
    resolved = recipes.resolve(alias)
    assert resolved.recipe.name == "mistral5"
    assert resolved.checkpoint.repository == _PINNED_REPO
    assert resolved.checkpoint.revision == _PINNED_REVISION
    assert resolved.recipe.served_model_name == "NemoChonk-Nano-95B-A7B-Preview"
    defaults = resolved.recipe.sampling_defaults
    assert defaults is not None
    assert defaults.temperature == 1.0
    assert defaults.top_p == 1.0
    assert defaults.top_k == -1
    assert defaults.min_p == 0.005


def test_frontend_prepare_and_runtime_assets() -> None:
    snap = _require_snapshot()
    mm_settings = frontend.prepare(snap, language_model_only=False)
    assert mm_settings["eos_token_ids"] == [2]
    assert mm_settings["template_encoding"] == int(p.TEMPLATE_TOKEN_SEGMENTS)
    assert mm_settings["image"]["max_side_patch_merge"]["patch_size"] == 14
    assert mm_settings["image"]["max_side_patch_merge"]["spatial_merge_size"] == 2
    assert mm_settings["image"]["max_side_patch_merge"]["max_image_size"] == 1540
    assert mm_settings["image"]["max_side_patch_merge"]["image_token"] == "[IMG]"
    assert mm_settings["image"]["max_side_patch_merge"]["image_break_token"] == "[IMG_BREAK]"
    assert mm_settings["image"]["max_side_patch_merge"]["image_end_token"] == "[IMG_END]"

    text_settings = frontend.prepare(snap, language_model_only=True)
    assert "image" not in text_settings
    assert text_settings["template_encoding"] == int(p.TEMPLATE_TOKEN_SEGMENTS)

    assets = frontend.runtime_assets(snap)
    assert set(assets.keys()) == {"tokenizer", "chat_template"}
    assert not assets["chat_template"]["text"].startswith("{#")
    assert assets["chat_template"]["text"].startswith("{%- set ns =")
    assert len(assets["tokenizer"]["sha256"]) == 64
    assert len(assets["chat_template"]["sha256"]) == 64


@pytest.mark.parametrize(
    ("include_vision", "include_mtp"),
    [(True, True), (False, True), (True, False), (False, False)],
)
def test_native_contract_and_catalog_validation(
    tmp_path: Path,
    include_vision: bool,
    include_mtp: bool,
) -> None:
    import flare_heliopause

    validate_contract = getattr(flare_heliopause, "validate_prepared_contract", None)
    validate_catalog = getattr(flare_heliopause, "validate_prepared_catalog", None)
    if validate_contract is None or validate_catalog is None:
        pytest.skip("requires flare_heliopause built with the qualification feature")

    snap = _require_snapshot()
    cfg, model_contract, manifest = _synthetic_catalog(
        snap,
        include_vision=include_vision,
        include_mtp=include_mtp,
    )
    validate_contract(manifest, json.dumps(model_contract))

    # Verify domain-agnostic frontend primitives and codec layout.
    fc = model_contract["frontend"]
    assert fc["tools"]["kind"] == p.DELIMITED_ARGS_JSON
    assert fc["tools"]["open"] == "[TOOL_CALLS]"
    assert fc["tools"]["args_marker"] == "[ARGS]"
    assert fc["tools"]["call_id_marker"] == "[CALL_ID]"
    assert fc["reasoning"]["kind"] == p.THINK_TAGS
    assert fc["reasoning"]["open"] == "[THINK]"
    assert fc["reasoning"]["close"] == "[/THINK]"
    assert fc["reasoning"]["terminal_markers"] == ["[TOOL_CALLS]"]
    assert fc["assistant_marker"] == "[/INST]"
    if include_vision:
        assert fc["image_preparation"] == p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
        assert fc["image_layout"] == p.ROW_BROKEN_IMAGE_LAYOUT
        assert fc["image_tokens"]["feature_token"] == 10
        assert fc["image_tokens"]["span"]["max_tokens"] == 3080
        assert model_contract["vision"]["patch_capacities"] == [64, 256, 1024, 4096, 12100]
        assert model_contract["vision"]["patch_features"] == 588
    else:
        assert fc["image_preparation"] is None
        assert fc["image_layout"] is None
        assert fc["image_tokens"] is None
        assert model_contract["vision"]["max_images"] == 0

    # Verify INDEX_132 encoding is assigned to DSA index_k planes.
    codec_fields = model_contract["cache"]["codec_layout"]["fields"]
    index_fields = [f for f in codec_fields if f["buffer"].endswith(".index_k")]
    assert len(index_fields) == (9 if include_mtp else 8)
    assert all(f["encoding"] == int(contract.c.CodecEncoding.INDEX_132) for f in index_fields)

    fe_settings = frontend.prepare(snap, language_model_only=not include_vision)
    assets = frontend.runtime_assets(snap)
    # Bootstrap::load (in-process catalog validation) reads asset files by path; materialize the exact
    # verified inline payloads produced for export so Rust Helios loads our tokenizer and template.
    file_assets: dict[str, dict[str, str]] = {}
    for asset_name, payload in assets.items():
        dest = tmp_path / f"{asset_name}.asset"
        dest.write_text(payload["text"], encoding="utf-8")
        file_assets[asset_name] = {"path": str(dest), "sha256": payload["sha256"]}
    server_config: dict[str, object] = {
        "identity": "00" * 32,
        "model_id": RECIPE.served_model_name,
        "max_sequence_tokens": cfg.context,
        "prefill_chunk_size": cfg.prefill_chunk_size,
        "pages": 4096,
        "state_rows": cfg.request_capacity + 8,
        "snapshots": 8,
        "page_tokens": PAGE_TOKENS,
        "frontend": fe_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": file_assets,
        "model_contract": model_contract,
    }
    if include_mtp:
        server_config.update(
            speculative_widths=list(cfg.speculative_widths),
            speculative_token_capacity=speculative_token_capacity(
                cfg.max_active,
                max(cfg.speculative_widths),
                cfg.speculative_token_capacity,
            ),
            speculative_fixed_width=cfg.speculative_fixed_width,
        )
    validate_catalog(manifest, json.dumps(server_config))


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_memory_planning_tp1_tp2_tp4(world_size: int) -> None:
    resolved = recipes.resolve("nemochonk-nano")
    gpus = tuple(
        planning.Gpu(
            index=i,
            name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            capability=(12, 0),
            total_bytes=96 << 30,
            free_bytes=94 << 30,
            uuid=f"GPU-00000000-0000-0000-0000-00000000000{i}",
        )
        for i in range(world_size)
    )
    params = replace(resolved.recipe.parameters, max_concurrency=4, prefill_chunk=2048)
    plan = planning.plan(
        resolved.recipe,
        resolved.checkpoint,
        gpus,
        selected=tuple(range(world_size)),
        parameters=params,
    )
    assert plan.world_size == world_size
    assert plan.costs.page_bytes == 411_904


def test_frontend_contract_template_and_codec_encoding_cpu() -> None:
    """Verify bundled chat template stripping, domain-agnostic frontend contract, and KV codec rules without snapshot files."""
    template_body = frontend.chat_template_text()
    assert not template_body.startswith("{#")
    assert template_body.startswith("{%- set ns =")

    mm_contract = frontend.frontend_contract(include_vision=True)
    assert mm_contract["tools"]["kind"] == p.DELIMITED_ARGS_JSON
    assert mm_contract["tools"]["open"] == "[TOOL_CALLS]"
    assert mm_contract["tools"]["args_marker"] == "[ARGS]"
    assert mm_contract["tools"]["call_id_marker"] == "[CALL_ID]"
    assert mm_contract["reasoning"]["kind"] == p.THINK_TAGS
    assert mm_contract["reasoning"]["open"] == "[THINK]"
    assert mm_contract["reasoning"]["close"] == "[/THINK]"
    assert mm_contract["reasoning"]["terminal_markers"] == ["[TOOL_CALLS]"]
    assert mm_contract["assistant_marker"] == "[/INST]"
    assert mm_contract["image_preparation"] == p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
    assert mm_contract["image_layout"] == p.ROW_BROKEN_IMAGE_LAYOUT
    assert mm_contract["image_tokens"]["feature_token"] == 10
    assert mm_contract["image_tokens"]["span"]["max_tokens"] == 3080

    text_contract = frontend.frontend_contract(include_vision=False)
    assert text_contract["image_preparation"] is None
    assert text_contract["image_layout"] is None
    assert text_contract["image_tokens"] is None

    assert contract.checkpoint_encoding("cache.layer5.index_k", torch.uint8, (16, 8448)) == contract.c.CodecEncoding.INDEX_132
    assert contract.checkpoint_encoding("cache.mtp.key", torch.uint8, (16, 32768)) == contract.c.CodecEncoding.BFLOAT16
    assert contract.checkpoint_encoding("cache.mtp.value", torch.uint8, (16, 32768)) == contract.c.CodecEncoding.BFLOAT16


def test_exported_core_inspection_if_present() -> None:
    """Validate an exported Mistral 5 core with ``flare inspect`` when present on disk."""
    core_path = Path(os.environ.get("MISTRAL5_TEST_CORE", "/data/exports/mistral5-tp1.flare"))
    flare_bin_env = os.environ.get("FLARE_TEST_BIN")
    flare_bin = Path(flare_bin_env) if flare_bin_env else (Path(found) if (found := shutil.which("flare")) else None)
    if not core_path.is_file() or flare_bin is None or not flare_bin.is_file():
        pytest.skip("exported Mistral 5 core or flare binary not present")
    import subprocess

    proc = subprocess.run(
        [str(flare_bin), "inspect", str(core_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"flare inspect failed: {proc.stderr}"
    assert "NemoChonk" in proc.stdout or "mistral5" in proc.stdout.lower()
