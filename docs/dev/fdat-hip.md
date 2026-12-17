# FDAT HIP migration

Status: FDAT HIP is implemented for the FP16/mixed half-storage NHWC path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), plus an NHWC FP32 reference
path (see `hip-fp32.md`).

## Workload

From [the FDAT handoff](handoff-fdat.md) and the presets in
`scripts/benchmark_esrgan.py`: batch 1, 256×256 tiles, even tiling with a
centered overlap of 32. The three models are the available IllustrationJaNai
checkpoints:

- `2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors`
  (`fdat-m-2x`, 3 pages in `samples/2x-test`, 96 tiles each).
- `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors`
  (`fdat-m-4x`, 4 pages in `samples/4x-test`, 24 tiles each).
- `4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16.safetensors`
  (`fdat-xl-4x`, same `samples/4x-test` workload).

Torch ROCm FP32 was measured once per preset; every HIP repeat used
`--timing-only`.

## Implementation

- `crates/pemulih-gambar-hip/hip/kernels/fdat/common.hpp`: pack/unpack
  (NCHW RGB with pixel-unshuffle and reflection), residual sums, fused
  add-conv/norm and fc2-add/norm kernels, tiled depthwise 3×3 with an optional
  fused branch sum (atomicAdd after zeroing `sums`), channel map, channel Gram
  and softmax, and spatial/channel interaction + LayerNorm kernels. `fp16`
  stores residual planes in half; `mixed` keeps residual planes in FP32 while
  all feature planes stay FP16, matching the CUDA half-mode storage boundaries.
- `crates/pemulih-gambar-hip/hip/kernels/fdat/kernels.hip`: WMMA kernels for
  runtime-shape linear projections (`OutTiles` 4/6/8 chosen by output-width
  divisibility), 3×3 dense convolutions, paired fc2 projection (both hidden
  halves accumulated in one launch), `upsample_gelu` (four transposed-conv
  phases), `upsample_rgb`, WMMA spatial attention (QK^T, shared-memory
  softmax, PV) and WMMA channel attention apply. Shared-memory weight panels
  are reused by all warps in a block.
- `crates/pemulih-gambar-hip/hip/kernels/fdat/mega.hpp`: fused WMMA linears
  (`fdat_ln_qkv`, `fdat_proj_fc1_{spatial,channel}`, `fdat_fc2_qkv`,
  `fdat_fc2`). Pass 7 added 8x8-window `fc2` kernels that compute the hidden
  depthwise directly into shared WMMA input, plus all-heads workgroups for
  spatial attention and channel apply; the rest of the block pipeline remains
  unfused token-major planes.
- `crates/pemulih-gambar-hip/hip/kernels/fdat/kernels_gfx10.hip`: scalar
  `amd_mixed_dot` gemm/conv/upsample/spatial-attention/channel-apply fallback
  for gfx10 and `PGRT_HIP_VARIANT=no-matmul`.
- `crates/pemulih-gambar-rt/src/kernels/fdat/hip.rs`: validates the FDAT
  payload, reuses the existing `layout::Network::pack(..., true)` FP32→FP16
  package transform (weights half; biases, norms, depthwise taps, gates and
  attention tables FP32), allocates one arena per plan, captures the forward
  pass in a single HIP graph per shape, and supports the shared HIP page
  walker. `layout::Network`/`Block`/`Group` derive `Clone` for plan capture.
- `crates/pemulih-gambar-hip/build.rs` and `src/context.rs` add
  `FDAT_IMAGES` / `Module::fdat`; `kernels/mod.rs` dispatches
  `ModelFamily::FDAT` to `fdat::hip::open`.

The HIP arena mirrors the unfused pipeline buffers (packed input,
residual stream, feature planes, hidden/mix planes, projection FP32 buffer,
Gram/attention buffers, upsampling planes). Pass 7 reuses the FP32 projection
region for the two half-precision hidden planes so the window-fused `fc2`
kernel can read hidden while writing QKV; full strip/ring aliasing is still
not implemented, so VRAM is higher than CUDA native (see below).

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB. Batch-1 ms/tile is the
average of individually timed synchronized synchronizations per tile; page
throughput includes host copies.

### 2× FDAT-M (`fdat-m-2x`)

| Run | Batch-1 ms/tile | Total s | Input MPx/s | Page PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 65.73 | 18.929 | 0.725 | reference | — | 707.1 (649.9) |
| HIP FP16 initial | 39.88 | 11.485 | 1.195 | 71.27 | 89.04 / 87.93 | 346.2 (289.0) |
| HIP FP16 final | 16.24 | 4.676 | 2.935 | 71.28 | 89.03 / 87.86 | 337.8 (280.6) |
| HIP FP16 repeat (`--timing-only`) | 16.13 | 4.645 | 2.954 | — | — | 337.8 (280.6) |

Per-image raw-float PSNR final: 70.90 / 72.26 / 70.84 dB; SSIMULACRA2
87.86 / 89.34 / 89.88.

### 4× FDAT-M (`fdat-m-4x`)

| Run | Batch-1 ms/tile | Total s | Input MPx/s | Page PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 286.05 | 27.460 | 0.177 | reference | — | 1,124.3 (1,067.1) |
| HIP FP16 initial | 172.44 | 16.555 | 0.294 | 68.33 | 87.40 / 86.20 | 592.3 (535.1) |
| HIP FP16 final | 75.19 | 7.218 | 0.673 | 68.34 | 87.36 / 86.04 | 583.8 (526.6) |
| HIP FP16 repeat (`--timing-only`) | 74.90 | 7.191 | 0.676 | — | — | 583.8 (526.6) |

Per-image raw-float PSNR final: 69.81 / 69.68 / 65.96 / 69.21 dB;
SSIMULACRA2 87.73 / 88.97 / 86.04 / 86.69.

### 4× FDAT-XL (`fdat-xl-4x`)

| Run | Batch-1 ms/tile | Total s | Input MPx/s | Page PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 1,318.72 | 126.597 | 0.038 | reference | — | 1,492.5 (1,435.3) |
| HIP FP16 initial | 899.25 | 86.328 | 0.056 | 68.59 | 86.35 / 85.83 | 780.5 (723.3) |
| HIP FP16 final | 354.51 | 34.033 | 0.143 | 68.63 | 86.37 / 85.84 | 772.1 (714.8) |
| HIP FP16 repeat (`--timing-only`) | 354.54 | 34.035 | 0.143 | — | — | 772.1 (714.8) |

Per-image raw-float PSNR final: 68.87 / 68.60 / 68.55 / 68.51 dB;
SSIMULACRA2 86.78 / 86.74 / 86.09 / 85.84.

Final HIP is 4.05× / 3.80× / 3.72× faster per tile than Torch FP32 and
reduces peak device memory by 369 / 540 / 720 MiB respectively. The final
numbers are similar to the CUDA handoff's RTX 3050 native tiles (21.3 / 74.7 /
384.7 ms) even though this path is still unfused.

## Optimization log

All probe timings are one 256×256 tile from `output/hip/fdat_probe.py` unless
noted; the official page reports are in
`output/hip/fdat-baseline/<preset>/batch-1/`.

| Pass | Result | Decision |
| --- | --- | --- |
| Baseline: unfused global pipeline with direct WMMA gemm/conv3/upsample, thread-per-element depthwise, scalar attention kernels | Page initial 39.88 / 172.44 / 899.25 ms/tile; probe profile depthwise 13.8 ms, gemms 16.1 ms, spatial attention 3.1 ms | kept as baseline |
| Tiled 8×16×64-channel shared-halo depthwise kernel (half2 compute, optional fused spatial sums with block atomicAdd) | Probe profile depthwise 13.8 → 1.7 ms; 2× probe 39.9 → 29.7 ms; later fused sums saved ~0.6 ms (2× probe 17.67 → 17.06, XL 395 → 386) | kept |
| LDS weight-panel gemm with `OutTiles=1` (64-column panel shared by 4 warps) | Probe 29.69 → 29.96 ms, no gain over direct WMMA | superseded |
| LDS weight-panel gemm/conv3 with `OutTiles=4` (64-output block, shared weight panel; later 4/6/8 selected by cout divisibility: 8 for 128/256, 6 for 192) | Probe 29.7 → ~19.9 ms; 2× profile linears ~16 → 6.5 ms; later OutTiles 8/6 cut 2× 18.7 → 18.0, 4×/XL further | kept |
| Fix WMMA warp divergence: return only after all shared-memory barriers (`contiguous_rows` before guards); round `parts` up and zero-pad partial K chunks for cin=8 first/last convolutions | Broken tail tiles / PSNR 6 dB fixed; conv3 maxerr 0.0015 vs reference; parity restored 72.0/68.8 dB | kept fix |
| Spatial attention: try half2 dot + transposed shared V | Probe 19.9 → 21.6 ms (slower) | ignored/reverted |
| Spatial attention: WMMA QK^T + shared softmax + WMMA PV, 4 warps/block, then stage K once in shared | Probe 19.9 → 18.7 ms; with shared K 18.0 ms; profile 3.1 → ~2.2 ms | kept |
| GEMM 256-thread blocks / 128 rows per block | 2× probe 18.0 → 17.9 ms but 4× 85.4 → 86.6 ms and XL 401 → 400 ms (worse occupancy) | ignored/reverted to 128 threads |
| WMMA channel-attention apply (32×32 padded attention matrix in shared, 16-token tiles) | 2× probe 17.96 → 17.67; 4× 85.4 → 83.5; XL 401 → 395 | kept |
| Paired fc2 GEMM kernel (`weight0`, `weight1`, both hidden halves accumulated before one output store) with suffix `_4/_6/_8` wrapper kernels | 2× 17.06 → 16.73; 4× 80.7 → 75.1; XL 386 → 354.7 ms | kept |
| `spatial_attn`/`channel_apply` scalar-vs-WMMA launch differences and `OutTiles` suffix selection | Scalar fallback parity 65–72 dB vs Torch; official final pages 16.2 / 75.2 / 354.5 ms | kept |

Final `rocprofv3` profile on one 4× XL tile (354 ms kernel sum): `gemm_h`
52.0 ms, fc2 pair 40.4, spatial attention 39.5, fc2 add+norm 35.9, depthwise
34.7, fc1 gelu 32.3, Gram 22.4, attention projection 21.9, interactions 39.7,
conv3 13.0, channel apply 9.5, upsampling 8.7, rest ~5 ms. The linear layers
run near 17–20 TFLOP/s effective on this device; the remaining large gap to
the fused CUDA path is mostly unfused intermediate planes and kernel traffic.

## Verification

- Parity against Torch FP32 on the real checkpoints (random inputs):
  - 2× M: 16×16 mixed 72.78 dB / fp16 69.44; 45×83 72.11 / 68.87;
    5×9 68.67 / 66.09; batch-2 34×50 72.30 / 68.76.
  - 4× M: 16×16 68.84 / 65.79; 5×9 65.94 / 61.46; 32×40 68.50 / 65.24.
  - 4× XL: 16×16 70.62 / 65.26; 5×9 71.62 / 66.32; 32×40 70.56 / 66.12.
- Scalar `PGRT_HIP_VARIANT=no-matmul` parity vs Torch FP32:
  - 2× M: 16×16 mixed 70.54 / fp16 67.00; 45×83 72.68 / 69.00;
    batch-2 17×23 70.35 / 67.98.
  - 4× M: 5×9 69.36 / 66.29; 32×40 69.32 / 65.89.
  - 4× XL: 16×16 70.75 / 65.84.
- Official page stress set all finite; page PSNR/SSIMULACRA2 as reported above.
- Shared HIP page walker: `run_tiled` with even/centered tiling at tile 32/48/
  64 and overlap 8/8/16 returned 128×128×3 uint8 finite outputs on a 64×64
  page for the 2× model.
- Default-arch build (`gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`,
  `gfx10-3-generic`), `cargo fmt --all -- --check`, `ruff format/check`, and
  `pyrefly check` passed.

## Gotchas

- Shared package layout is unchanged; `layout.rs` is shared with CUDA. The
  `up1_w` row formula packs a phase-dependent column shift
  (`(((ty*2+py)*3 + px + tx)*2 + px)*4 + c`) and was validated against Torch
  with a synthetic checkpoint before optimizing.
- `layernorm_write` indexes `norm[base + k*32]` where `base` already includes
  the lane; an earlier `base + slot` form double-added the lane and broke norm2.
- All warps in a WMMA block must reach every `__syncthreads()`; never
  `return` on a per-warp `tile*16 >= rows` check before the K-panel loop. The
  `OutTiles` shared weight stage is reused across k panels, so the trailing
  barrier is required in the paired kernel even on the last iteration.
- Depthwise first/last convolutions can have `cin=8`; the LDS panel loader
  rounds `parts` up and zero-fills the missing high uint4.
- Spatial sums are fused into branch depthwise via block atomicAdd after a
  tiny `fdat_zero` launch; summation order is not deterministic (same as the
  CUDA branch atomic) but affects only tiny channel-map rounding.
- The fp16/mixed arena aliases `conv_out -> kbuf`, `hidden -> kbuf+vbuf`,
  `mix -> proj`, and reuses the dead `x`/`res` tail for `up0`/`up1`/`last`,
  lowering page peak VRAM by 21-24% while preserving outputs within the
  inherited atomic channel-sum noise (~1e-3). Full fused window mega-kernels
  and strip ring buffers remain the Phase 5 opportunity (CUDA stays smaller at
  42 / 98 / 186 MiB).

## Pass 1 (Phase 1.2) and Pass 4 (aliasing) update

- Phase 1.2 landed WMMA `fdat_gram`, register-softmax `fdat_spatial_attn`,
  fused `fdat_fc2` + LayerNorm/residual, `OutTiles`-tuned conv3 and tiled
  upsampler wrappers, 16x16 depthwise, and fast GELU/sigmoid. Small 16x16
  mixed/fp16 parity measured ~68.4/64.7 dB, all finite.
- Pass 4 arena aliasing measured sequentially (`--timing-only`):
  - `fdat-m-4x`: **66.97 ms/tile** (was 75.19, -10.9%), throughput
    **0.756 MPx/s** (was 0.673), peak VRAM **414.8 MiB above background**
    (was 526.6, -21.2%).
  - `fdat-xl-4x`: **325.36 ms/tile** (was 354.51, -8.2%), throughput
    **0.156 MPx/s** (was 0.143), peak VRAM **547.0 MiB above background**
    (was 714.8, -23.5%).
  - Reports: `output/hip/fdat-baseline/{fdat-m-4x,fdat-xl-4x}/batch-1/hip-fp16-p4-alias/report.json`.
    Small 64x64 fp16/mixed checks stayed finite with differences at the atomic
    channel-sum noise floor.

## Reproduce

```bash
target/release/pemulih-gambar-cli export \
  models/illustjanai/2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors \
  -o output/hip/fdat_m_2x.ummodel --kernel fdat
target/release/pemulih-gambar-cli export \
  models/illustjanai/4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors \
  -o output/hip/fdat_m_4x.ummodel --kernel fdat
target/release/pemulih-gambar-cli export \
  models/illustjanai/4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16.safetensors \
  -o output/hip/fdat_xl_4x.ummodel --kernel fdat
maturin develop --release --features hip --skip-install
python scripts/benchmark_esrgan.py fdat-m-2x fp32 --output output/hip/fdat-baseline
python scripts/benchmark_esrgan.py fdat-m-2x hip-fp16 --native-model output/hip/fdat_m_2x.ummodel \
  --output output/hip/fdat-baseline --tag final
python scripts/benchmark_esrgan.py fdat-m-2x hip-fp16 --native-model output/hip/fdat_m_2x.ummodel \
  --output output/hip/fdat-baseline --tag final-timing --timing-only
# Repeat the export/fp32/HIP commands for fdat-m-4x and fdat-xl-4x.
```

Reports are under `output/hip/fdat-baseline/<preset>/batch-1/`; profiles under
`output/hip/fdat-profile*`.

## Pass 4 completion update (shared arena, lazy staging, page tiler)

- Session shares one activation arena across cached plans and allocates pinned
  staging only in `run_host`; preparing `(1,3,256,256)` then `(1,3,128,256)`
  measured VRAM after the second shape 285.01 -> 254.94 MiB (-30.1 MiB).
- Shared `hip_page.rs` now caches the five tiling kernel handles from the
  standalone tiling module, downloads ring strips asynchronously on a second
  stream with per-strip events, and uses host-offset copies. Interleaved
  ring-strip page (2000x1404, tile 128, batch 2, overlap 19 centered, uint8):
  857.39 -> 854.21 ms (3.28 -> 3.29 MPx/s), peak page VRAM 290.9 -> 305.6 MiB
  (separate tiling HSACO module load).
- Tiled output old-vs-new raw float PSNR 67.85 dB / uint8 max 1 LSB (atomic
  depthwise noise floor); direct output bit-identical.

## Pass 5 update (fused linear mega-kernels + depthwise retune)

- Added `kernels/fdat/mega.hpp` with `fdat_ln_qkv_h{4,6}`,
  `fdat_proj_fc1_h{4,6}_{spatial,channel}`, `fdat_fc2_qkv_h{4,6}` and
  `fdat_fc2_h{4,6}` (64 tokens x `32*heads` columns, 8 or 12 warps, FP32
  accumulators, shared panel staging in 48-60 KiB; WMMA path only, scalar
  `no_matmul` launches unchanged). Rewrote the half depthwise row-pixel loop
  with pointer increments and used `__frcp_rn` in the GELU reciprocal.
- Full official FP16 batch-1 results (baseline -> pass 4 -> pass 5):
  `fdat-m-2x`: 16.24 -> 12.68 ms/tile, throughput 2.935 -> 3.757 MPx/s,
  PSNR 71.28 dB, SSIM2 mean 89.05;
  `fdat-m-4x`: 75.19 -> 66.97 -> **61.42 ms/tile** (-18.3% baseline / -8.3%
  p4), throughput 0.673 -> 0.824 MPx/s, PSNR 68.34 dB, SSIM2 87.37;
  `fdat-xl-4x`: 354.51 -> 325.36 -> **279.81 ms/tile** (-21.1% baseline /
  -14.0% p4), throughput 0.143 -> 0.181 MPx/s, PSNR 68.61 dB (baseline 68.63),
  SSIM2 86.29 (baseline 86.37), peak background VRAM 547.1 MiB.
  Reports: `output/hip/fdat-baseline/fdat-{m-2x,m-4x,xl-4x}/batch-1/hip-fp16-p5-final/report.json`.
- XL one-tile profile (`output/hip/fdat-profile-p5-mega/`) dropped from the
  pre-mega 326.09 ms kernel sum to 291.79 ms after fusing ln/qkv/proj/fc1/fc2
  (`fdat_spatial_attn` 39.8 ms, depthwise ~51 ms, `fdat_fc2_qkv_h6` 74.7 ms,
  `fdat_proj_fc1_h6_{spatial,channel}` 34.1/34.7 ms, gram+apply 28 ms remain
  the dominant costs). Full 8x8 window mega-kernels/strip rings are deferred:
  they require window-aligned attention/depthwise LDS rewrites; current VRAM
  remains 547 MiB vs CUDA 186 MiB.

## Pass 6 update (register normalization epilogues + vector widths)

- `fdat/mega.hpp`: `proj_fc1` and `fc2_qkv` replaced the shared `stage_float`
  + per-row `layernorm_values` loops with register epilogues. Each lane's 4x8
  WMMA outputs stay in registers: per-token sums/variance are reduced across
  warps via a small shared stats scratch, residual/side/cmap/gamma/beta/hidden
  accesses are 8-wide vectorized half8/float8 loads/stores (preserving FP32/
  FP16 runtime `fp16` mode), and normalized inputs are packed straight into
  the shared panel layout (plus the `norm` half plane for `fc2_qkv`). The
  channel-gate dot in `proj_fc1` is reduced across warp columns at the same
  time. `fc2_last` remains on the old shared staging path.
- Full official FP16 batch-1 results (p5 -> p6):
  `fdat-m-2x` **12.68 -> 10.69 ms/tile** (-15.7%), throughput **3.757 -> 4.458
  MPx/s**, PSNR 71.27 dB, SSIM2 89.04;
  `fdat-m-4x` **61.42 -> 54.34 ms/tile** (-11.5%), throughput **0.824 -> 0.932
  MPx/s**, PSNR 68.31 dB, SSIM2 87.45;
  `fdat-xl-4x` **279.81 -> 243.82 ms/tile** (-12.9%), throughput **0.181 ->
  0.208 MPx/s**, PSNR 68.59 dB, SSIM2 86.24.
  Mixed p6 reports: `fdat-m-2x` 12.05 ms/tile, PSNR 74.61, SSIM2 89.23;
  `fdat-xl-4x` 280.70 ms/tile, PSNR 72.37, SSIM2 86.67. VRAM unchanged
  (310.1 / 472.1 / 604.1 MiB fp16). Reports:
  `output/hip/fdat-baseline/fdat-{m-2x,m-4x,xl-4x}/batch-1/hip-fp16-p6-final/report.json`
  and `hip-mixed-p6-final` for M2x/XL (p5 reports remain untouched).
- Small-shape fp16-vs-mixed parity: 2x3x34x50 M2 71.41 dB, 45x83 XL 70.92 dB.
  `cargo fmt --all -- --check` and all-four-architecture `cargo check
  --features hip --no-default-features` passed. FDAT-M 2x now beats Vulkan
  `coop-acc32` (10.69 vs 12.48 ms/tile); M4x/XL remain behind Vulkan but the
  gaps narrowed from 27.9%/25.3% to 18.6%/14.6%.

## Pass 7 update (window-fused depthwise/fc2 + all-heads attention blocks)

- **Root cause after Pass 6:** the XL one-tile profile was still
  `fdat_fc2_qkv_h6` 60.7 ms, separate hidden depthwise ~30.5 ms plus branch
  depthwise 18.3 ms, `fdat_spatial_attn` 39.6 ms, `fdat_proj_fc1_*` 43.5 ms,
  `fdat_gram` 18.2 ms and `fdat_channel_apply` 10.1 ms. Vulkan's fused
  `window.comp` stages (FFN+Gram 50.7 ms, FFN+attention 43.7 ms,
  project+channel 41.3 ms) keep hidden, FFN depthwise and next-block
  QKV/attention on 64-token tiles in shared memory, while HIP still paid the
  hidden `mix` global write/read and separate attention/apply launches with
  four-warp blocks. This was structural, not one slow GEMM.
- `fdat_fc2_qkv_h{4,6}` and `fdat_fc2_h{4,6}` now operate on 8x8 windows
  (`Window` in `fdat/mega.hpp`) and fuse the two hidden depthwise planes into
  fc2: each 64-channel group stages a 10x10 hidden halo in shared memory,
  computes the depthwise tile row-major, feeds WMMA through
  `input_operand_window`, and scatters residual/norm/QKV/store outputs using
  window token indices. Hidden lives in the idle FP32 projection region and
  `mix` uses the dead k/v region (`fdat/hip.rs`) so the fused kernel can read
  hidden while writing q/k/v. This removes the `mix` write/read round-trip and
  the separate depthwise launch.
- `fdat_spatial_attn` and `fdat_channel_apply` now put all heads of one window
  in one workgroup (`128 * heads` threads, grid y=1; 512/768 threads for 4/6
  heads, with per-head shared arrays). The 128-thread-per-head work is
  unchanged, but the larger workgroup raises occupancy and removes the
  4-warp block scheduling/latency bottleneck; XL `fdat_spatial_attn` fell from
  39.9 to 22.3 ms and channel apply from 10.1 to 8.3 ms. Scalar `no_matmul`
  launches in `kernels_gfx10.hip` remain one block per head.
- Rejected experiments (not in shipping code): fusing branch depthwise into
  `proj_fc1_channel` made XL slower (only one `warp_col` group of warps is
  active per 64-channel group, and the window branch work cost more than the
  saved branch plane traffic; +3 ms). Parallelizing Gram's `qn`/`kn` norms
  across warps and replacing `exp2f` with `__expf` in spatial attention had no
  measurable win and changed rounding, so both were reverted.
- Full official FP16 batch-1 results (p6 -> p7):
  `fdat-m-4x`: **54.34 -> 42.39 ms/tile** (-22.0%), throughput **0.932 ->
  1.194 MPx/s** (+28.1%), PSNR 68.34 dB, SSIM2 87.40, peak background VRAM
  414.9 MiB (page device 472.1 MiB);
  `fdat-xl-4x`: **243.82 -> 197.84 ms/tile** (-18.9%), throughput **0.208 ->
  0.256 MPx/s** (+23.1%), PSNR 68.58 dB, SSIM2 86.28, peak background VRAM
  547.0 MiB (page device 604.2 MiB).
  Both now beat Vulkan `coop-acc32` (`fdat-m-4x` 42.39 vs 44.25 ms/tile;
  `fdat-xl-4x` 197.84 vs 208.26 ms/tile).
  Mixed p7: `fdat-m-4x` 49.15 ms/tile, PSNR 70.82, SSIM2 87.37;
  `fdat-xl-4x` **280.70 -> 224.21 ms/tile** (-20.1%), PSNR 72.31, SSIM2 86.66.
  Reports:
  `output/hip/fdat-baseline/fdat-{m-4x,xl-4x}/batch-1/hip-{fp16,mixed}-p7-final/report.json`
  (all p6/p5 reports preserved).
- Verification: `cargo fmt --all -- --check`, all-four-architecture `cargo
  check -p pemulih-gambar-rt --features hip --no-default-features`,
  `cargo test -p pemulih-gambar-rt --lib` (19 passed, 7 ignored), and
  `ruff format/check scripts src` + `pyrefly check` passed. Small-shape Torch
  FP32 parity stayed at the prior level: M4x 16x16 fp16/mixed 64.74/67.08 dB,
  5x9 65.07/68.14; XL 16x16 64.59/69.55, 5x9 65.42/69.84; batch-2 2x3x34x50
  M4x 64.91/67.96, XL 64.58/69.67; batch-2 2x3x17x23 M4x 64.07/67.27, XL
  64.79/69.80. Scalar `PGRT_HIP_VARIANT=no-matmul` 16x16 parity stayed finite
  (M4x 64.94/67.63 dB fp16/mixed; XL 64.68/69.73).
