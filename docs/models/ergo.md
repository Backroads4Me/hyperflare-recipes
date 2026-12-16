# Amazon Ergo (`ergo`, `ergo_parallax`)

- **Checkpoints and topology:**
  - `ergo` (`ergo`, `ergo-mxfp8`): Pure tensor-parallel preparation at TP4, TP8,
    or TP16, 1,048,576-token context, 128-token global pages, text-only (no
    vision), `--prompt-logprobs`, default concurrency 8 (max 64), 4,096-token
    prefill chunks, and `SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)`:
    - `ergo`: `Amazon-FMR/Ergo@5700ec7d` (583.0 GiB stored / 589.0 GiB device
      including 6.03 GiB DSpark draft).
    - `ergo-mxfp8`: `Amazon-FMR/Ergo-mxfp8@badd2eca` (1,091.0 GiB stored /
      1,097.0 GiB device including DSpark draft).
  - `ergo_parallax` (`ergo-parallax`): Single-GPU TP1 SM103 GB300 Parallax
    preparation for `Amazon-FMR/Ergo@5700ec7d` with HBM/Grace split-tier MoE
    placement, 1,048,576-token context, 128-token global pages, text-only,
    `--prompt-logprobs`, default concurrency 8 (max 64), 4,096-token prefill
    chunks, and the same `SamplingDefaults`.
- **Hybrid KV and speculation:** 48 sliding-window layers (512-token FP8 E4M3
  windows) plus 16 global layers (128-token FP8 E4M3 pages by default; `ergo`
  also supports SM120/SM121 block-16 `nvfp4_4o6k` four-plane pages under
  `--kv-cache-dtype nvfp4`, reducing global KV page bytes by 43.75%). DSpark
  (`Amazon-FMR/Ergo-dspark` or local `dspark/` directory) adds 5 BF16 paged
  layers to physical KV pages and partial-page continuation slots; `ergo`
  defaults to 8 drafts (packed 128-row target cap, 64-graph budget) and
  `ergo_parallax` defaults to 7 drafts (packed 64-row target cap, 64-graph
  budget).
- **Split-tier `down_proj` scale clamping (`ergo_parallax`):** Default
  preparation enables `--sm103-split-tier` with 4-bit base+delta UE8M0
  `down_proj` scale packing (`--sm103-split-scale-max-clamp-delta 1`,
  `--sm103-split-scale-max-clamped-scales 8`). This clamps up to 8 cumulative
  outlier scales by 1 UE8M0 exponent step across routed layers (measured 3
  scales on `Amazon-FMR/Ergo@5700ec7d`) and aborts preparation if a checkpoint
  exceeds either bound; passing `0` enforces strictly lossless packing.
- **Flags:**
  - `ergo`: `--kv-cache-dtype fp8|nvfp4`, `--no-stream-overlap`,
    `--native-dense-activations`.
  - `ergo_parallax`: `--sm103-split-tier`, `--sm103-config`,
    `--sm103-split-scale-max-clamp-delta`,
    `--sm103-split-scale-max-clamped-scales`, `--sm103-hbm-experts`,
    `--sm103-hbm-down-experts`, `--sm103-dynamic-cache-experts`,
    `--sm103-host-lane-clusters`, `--sm103-inline-csf`,
    `--sm103-host-embed-tokens`, `--sm103-online-mxfp8`, `--sm103-nvfp4-shared`,
    `--sm103-nvfp4-dspark-mlp`, `--sm103-stream-overlap`, `--draft-checkpoint`,
    `--native-dense-activations`.
