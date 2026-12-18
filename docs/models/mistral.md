# Mistral 5 (`mistral5`)

- **Checkpoints and topology:**
  - `nemochonk-nano` / `mistral5` ->
    `mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3` (58.9 GiB stored /
    55.8 GiB sharded text and draft device bytes plus 3.11 GiB replicated vision
    weights per rank; 1.75 GiB draft weights; declared TP1, TP2, or TP4).
  - `nemochonk-flash` / `mistral5-flash` ->
    `mistralai/NemoChonk-Flash-422B-A24B-Preview@418b84aa` (240.5 GiB stored /
    237.4 GiB sharded text and draft device bytes plus 3.16 GiB replicated
    vision weights per rank; 6.07 GiB draft weights; declared TP4 or TP8).
  Both variants share a 1,048,576-token context, 64-token logical pages, and
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.005)`
  verified from their model cards. Default preparation targets concurrency 8
  (max 16), 4,096-token prefill chunks, 4 image slots, and 3 causal MTP drafts
  (rectangular shapes capped at 64 tokens).
- **Backbone architecture and precision:**
  - **Nano:** 72 sublayers (`n_layers=72`, `dim=3072`) fused into 40 blocks
    combining 32 Gated DeltaProduct (GDP, 24 heads, `qk_head_dim=128`,
    `v_head_dim=64`, kernel size 4, 3 Householder steps) mixers and 8 NoPE
    Sparse MQA (16 query heads, 1 KV head, `head_dim=256`) mixers with Dynamic
    Sparse Attention (DSA, 4 indexer heads, `head_dim=128`, `topk=2048`). 28
    blocks carry Shortcut Latent MoE (512 packed MXFP4 routed experts, 10 active
    per token, `expert_hidden_dim=4096`, 768-dim latent projection with RMSNorm,
    1 shared MXFP8 expert, normalized sigmoid routing with score-space
    load-balancing bias) and 4 blocks carry dense MXFP8 squared-ReLU FFNs
    (tanh-clamped at 16.0).
  - **Flash:** 92 sublayers (`n_layers=92`, `dim=5632`) fused into 52 blocks
    combining 40 GDP (40 heads, `decay_lower_bound=-20.0`, `qk_head_dim=128`,
    `v_head_dim=64`, kernel size 4, 3 Householder steps) mixers and 12 NoPE
    Sparse MQA (32 query heads, 1 KV head, `head_dim=256`) mixers with DSA (8
    indexer heads, `head_dim=128`, `topk=2048`). 36 blocks carry Shortcut Latent
    MoE (512 packed MXFP4 routed experts via `converted.PackMxfp4RoutedExperts`,
    10 active per token, `expert_hidden_dim=7168`, 1,536-dim latent projection
    with RMSNorm, 1 shared BF16 expert, normalized sigmoid routing with
    logit-space load-balancing bias) and 4 blocks carry dense BF16 squared-ReLU
    FFNs (`hidden_dim=22528`, tanh-clamped at 16.0). Attention, shared-expert,
    MTP, and vision-adapter linears are BF16 (no `quantization` section).
  A 3-stream static-logit wide residual connects sublayers. Target Sparse MQA KV
  caches use FP8 E4M3 with block-128 scales and planar FP8 DSA index keys.
  Output logits accumulate in FP32 (`unemb_logits_in_fp32=true`).
- **Stream overlap and collectives:** By default (`stream_overlap=true`),
  Shortcut MoE blocks launch routed experts on a dedicated side stream
  concurrently with the paired mixer and shared-expert TP all-reduces, reserving
  collective SMs and registering each concurrent collective/expert pair with
  the shared MoE workspace. Pass `--no-stream-overlap` to serialize routed
  experts on the main stream.
- **Vision:** Replicated 30-layer Pixtral vision encoder (`hidden_size=2048`,
  `intermediate_size=6144`, 16 heads, 14x14 patches, 2D interleaved rotary
  embeddings, 1540x1540 maximum side) followed by a 2x2 patch merger and
  vision-language adapter projecting into text hidden states (`dim=3072` on
  Nano, `dim=5632` on Flash; up to 16,384 merged features per request slot).
  Pass `--language-model-only` to omit vision weights and graphs.
- **Speculation (MTP):** 1-layer Megatron-norm depth-3 Latent MoE drafter
  (shortcut layout `shortcut_moe=true` on Nano; sequential layout
  `shortcut_moe=false` on Flash) with BF16 Sparse MQA KV cache and FP8 DSA index
  cache (1-token shifted draft page table). Speculative decode uses a compact accept-absorption
  lane sized to the maximum speculative token capacity rather than the full
  prefill lane; the single-row prefill indexer page table uses a zero-stride
  view. Continuation rows persist GDP recurrent and convolution state, target
  partial KV pages, and two trailing shifted MTP KV and index pages for prefix
  snapshot and restore.
- **Frontend and tokenizer:** `hyperflare_recipes/recipes/mistral5/tokenizer.py`
  converts the checkpoint's Tekken v15 vocabulary (`tekken.json`, 262,144
  tokens) offline into a standard `tokenizers` JSON asset.
  `hyperflare_recipes/recipes/mistral5/frontend.py` bundles
  `assets/chat_template.jinja` with `TEMPLATE_TOKEN_SEGMENTS` encoding,
  `DELIMITED_ARGS_JSON` tool parsing (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`),
  `[THINK]`/`[/THINK]` reasoning markers, and `MAX_SIDE_PATCH_MERGE` plus
  `ROW_BROKEN` image layout (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).
- **Flags (`Mistral5Parameters`):** `--native-dense-activations`,
  `--no-stream-overlap`, plus standard vision and speculation flags
  (`--language-model-only`, `--image-concurrency`, `--no-mtp`,
  `--mtp-draft-tokens`, `--speculative-token-capacity`).
- **Qualification:** `nemochonk-nano` is presently qualified on single-host
  SM120 at TP1 and TP2 (text, Pixtral vision, and depth-3 MTP core export and
  live `flare run` serving). `nemochonk-flash` TP4 export and live `flare run`
  serving passed on single-host SM120 (4x RTX PRO 6000 Blackwell) with both
  `--autotune-effort off` and `--autotune-effort default` (text, Pixtral vision,
  parallel tool calling, depth-3 MTP, and 7,241-token prefix-cache restore;
  `ulimit -Sn >= 1144` required during TP4 core assembly). Nano TP4, Flash TP8,
  cross-node RoCE TP, and SM103/SM121 execution are declared but unqualified
  (tracked in [`docs/TODO.txt`](../TODO.txt)).
