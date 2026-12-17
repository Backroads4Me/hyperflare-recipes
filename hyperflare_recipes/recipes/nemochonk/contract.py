# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios runtime contract for NemoChonk (zero Helios ABI changes)."""

from __future__ import annotations

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .config import VOCAB_SIZE

# Reserve multimodal/audio control tokens from generation in text-only mode:
# [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13, [AUDIO]=24, [BEGIN_AUDIO]=25.
TEXT_REJECTED_TOKENS = (10, 12, 13, 24, 25)

FRONTEND = {
    **c.frontend(
        tools=0,
        reasoning_open="[THINK]",
        reasoning_close="[/THINK]",
        assistant_marker="[/INST]",
        rejected_tokens=list(TEXT_REJECTED_TOKENS),
        message_end_markers=["</s>", "[/TOOL_RESULTS]"],
        prefix_boundary=c.prefix_boundary(
            ["system"],
            append_role="user",
            minimum_messages=0,
            required_start="<s>[SYSTEM_PROMPT]",
            required_marker="[/SYSTEM_PROMPT]",
        ),
    ),
    # Omit tools until a Mistral [TOOL_CALLS]name[ARGS]{...} parser is added to Helios.
    "tools": None,
}


def prepare(
    signatures,
    buffers,
    pool,
    *,
    page_tokens: int,
    draft_lag: int | None,
    rows: int = 1,
    embedding_tables=(),
    regions=(),
):
    """Build the Helios ``ModelContract`` for NemoChonk Nano or Flash."""
    inputs = {
        kind: c.text_inputs(kind)
        for kind in {s.kind for s in signatures.values()}
        if kind != "vision"
    }
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=draft_lag,
        )
    )
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(
        signatures,
        inputs,
        continuation=continuation,
        pending=pending,
        cursor=cursor,
        rows=rows,
        embedding_tables=embedding_tables,
    )
    page_tables = [dict(buffer="page_tables", page_offset=0)]
    if "draft_page_tables" in buffers:
        page_tables.append(dict(buffer="draft_page_tables", page_offset=1))

    return c.model_contract(
        vocabulary=VOCAB_SIZE,
        input_vocabulary=VOCAB_SIZE,
        page_tokens=page_tokens,
        page_tables=page_tables,
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=graphs,
        vision=None,
        frontend=FRONTEND,
    )
