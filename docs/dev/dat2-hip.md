# DAT2 HIP migration

Status: DAT2 HIP is implemented for the FP16/mixed half-storage NHWC path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), plus an NHWC FP32 reference
path (see `hip-fp32.md`).

## Workload

`scripts/benchmark_dat2.py` exists, but its native rows hardcode
`backend="cuda"` and its base workload is the handoff's fixed overlap-0
white-padding grid. The official HIP comparison uses the
`scripts/benchmark_esrgan.py` preset `dat2-4x` (the same converter used for
FDAT):

- Checkpoint: `models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors`
  (`eb9faf6a37de81406765e0c99e76ad7dafe67e4877f32e186085ac277a0e6181`).
- Images: `samples/4x-test` (`image_001.jpg`, `image_002.jpg`,
  `image_004.jpg`, `image_005.jpg`; all 900×1350), 4× scale.
- Batch 1, tile 256, even tiling with centered overlap 32. For these image
  sizes the even grid is still 24 tiles of 256×256 per image (96 tiles total).
- Torch ROCm FP32 reference measured once; each HIP repeat used
  `--timing-only`. Raw PSNR is pooled pre-quantization float output against
  the matching Torch FP32 `.npy` (peak 1.0). SSIMULACRA2 is reported
  separately.

## Implementation

- `crates/pemulih-gambar-hip/hip/kernels/dat2/common.hpp`: pack/unpack (NCHW
  RGB with 192-slot head padding and mean subtraction), `ln_init`, group-start
  residual add plus LayerNorm, bare norm, SGFN norm, final LayerNorm, group
  residual, body output, bias/leaky, pixel-shuffle, tiled 8×16×64-channel
  depthwise 3×3 for the attention branch and SGFN gate (half2 compute, FP32
  weights/bias, optional fused spatial sums via block `atomicAdd` after
  `dat2_zero`), channel map, spatial/channel interaction, channel attention
  softmax, and channel sums. `fp16` stores the residual stream in half scaled
  by 1/64 and the group convolution input/output at the same scale; `mixed`
  keeps the residual stream in FP32 while feature planes stay FP16, matching
  the CUDA half-mode storage and scaling boundaries.
- `crates/pemulih-gambar-hip/hip/kernels/dat2/kernels.hip`: WMMA LDS
  weight-panel GEMM (`OutTiles=6`, 64 tokens × 96 output channels per block,
  shared 48-byte row-padded weight panels), planar QKV projection with bias,
  FC1 GELU projection, split-epilogue GEMM (`dat2_gemm_res`) that adds the
  residual stream and bias and writes either the updated residual or the
  scaled (`1/64`) group convolution input using 8-wide vectorized half/float
  accesses, 3×3 dense convolution (`conv3`, `OutTiles=4`) for all dense
  convs (conv_first 8→192, group 192→192, conv_after 192→192, before_up
  192→64, two 2× pixel-shuffle upsamplers 64→256, last 64→8), channel Gram
  (coalesced transposed shared tiles, per-warp WMMA 16×16 tiles), channel
  apply (attention matrix in shared, 256 tokens per block, block sums), and
  spatial window attention. Spatial attention processes one 256-token window
  per block with 512 threads (16 warps, 16 queries per warp), keeping online
  softmax statistics and output accumulators in registers, staging K and
  padded transposed V (`stride 264`) once per window, and sharing the dynamic
  position-bias table and shifted-region masks in shared memory. Both 8×32
  and 32×8 splits and shifted/non-shifted variants use the same kernel
  template; masks are recomputed for the actual padded tile dimensions.
- `crates/pemulih-gambar-hip/hip/kernels/dat2/kernels_gfx10.hip`: scalar
  `amd_mixed_dot` fallback for all matrix kernels (GEMM/GELU/QKV with
  `OutTiles`-independent channel blocks, dense 3×3 conv, channel Gram,
  channel apply, scalar `dat2_gemm_res`, and 256-thread scalar spatial
  attention) for gfx10 and `PGRT_HIP_VARIANT=no-matmul`.
- `crates/pemulih-gambar-rt/src/kernels/dat2/hip.rs`: validates the DAT2
  package, reuses the shared `layout::NetworkLayout` with `build(true)` for
  the half-weight device copy (same tensor order and FP32→FP16 conversion as
  CUDA half modes), owns one unfused arena per plan, captures the forward
  pass in one HIP graph per shape, caches two shapes, and supports the shared
  HIP page walker. `layout::NetworkLayout` and `GroupLayout` derive `Clone`
  for plan capture. `pemulih-gambar-hip/build.rs`, `src/context.rs`, and
  `kernels/mod.rs` add `DAT2_IMAGES` / `Module::dat2` and dispatch
  `ModelFamily::DAT2` to `dat2::hip::open`.
- The arena mirrors the unfused global pipeline (packed input, wide residual
  stream, Q/K/V planar features, hidden halves, normalized/mixed planes,
  conv input/output, recomputed shallow features, full first upsample and
  strip buffers). It has no CUDA-style arena aliasing, so VRAM is higher than
  the CUDA native path (see below).

## Results on RX 9060 XT (gfx1200)

Default-arch build (`gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`,
`gfx10-3-generic`); device background before setup was 57.2 MiB. Batch-1
ms/tile is the mean of individually timed synchronized tiles; page/time
columns cover all 96 tiles. Peak VRAM is device-wide.

| Run | Batch-1 ms/tile | Total s (96 tiles) | Input MPx/s | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 1,494.70 | 143.492 | 0.0339 | reference | — | 2,043.8 (1,986.6) |
| HIP FP16 final | 169.28 | 16.251 | 0.2991 | 68.84 | 87.30 / 86.31 | 699.9 (642.7) |
| HIP FP16 repeat (`--timing-only`) | 169.42 | 16.264 | 0.2988 | — | — | 699.9 (642.7) |
| HIP mixed final | 189.29 | 18.171 | 0.2675 | 73.37 | 87.42 / 86.41 | 753.8 (696.6) |
| HIP mixed repeat (`--timing-only`) | 189.18 | 18.161 | 0.2676 | — | — | 753.8 (696.6) |

Per-image raw-float PSNR final: FP16 `69.01 / 68.43 / 68.85 / 69.10 dB`
(SSIMULACRA2 `87.69 / 88.89 / 86.34 / 86.31`); mixed
`73.22 / 73.15 / 73.28 / 73.88 dB` (`87.76 / 89.08 / 86.41 / 86.44`).
HIP FP16 is 8.83× faster per tile than Torch FP32 and uses 1,344 MiB less
peak device memory; mixed is 7.90× faster and uses 1,290 MiB less. The FP16
result is comparable in speed to the CUDA handoff's RTX 3050 native FP16
tile (~250 ms/tile before its page-level overhead) with higher raw PSNR.

Reports are under `output/hip/dat2-baseline/dat2-4x/batch-1/{fp32,hip-fp16-final,hip-fp16-final-timing,hip-mixed-final,hip-mixed-final-timing}/report.json`.

## Optimization log

All probe/profile timings are one 256×256 tile unless noted; profiles are the
sum of kernel dispatch durations from `output/hip/dat2-profile-*/`.

| Pass | Change | Result | Decision |
| --- | --- | --- | --- |
| Baseline | Unfused global pipeline; WMMA attention with one block per 16-query window tile (54 KiB shared), scalar depthwise, WMMA LDS GEMM/conv/gram/apply, scalar no-matmul variants | 256-tile wall FP16 0.581 s / mixed 0.594 s; profile sum 574.0 ms: spatial attention 395.3, residual_norm 28.1, gemm_f32 27.0, qkv 24.7, gemm_gelu 20.9, conv3 17.6, depthwise 15.3, channel_gram 13.0, interaction 12.2, channel_apply 10.2, sg_norm 5.3 | kept as baseline |
| 1 | Rewrite WMMA spatial attention: one 256-token window per block, 512 threads/16 warps, online softmax and output accumulators in registers, shared K and padded transposed V (`stride 264`), shifted/non-shifted variants | Attention 395.3 → 20.6 ms (10.3 + 10.3); profile sum 574.0 → 202.1 ms; 256-tile wall FP16 0.581 → 0.209 s; parity unchanged | kept |
| 2 | GEMM/QKV `OutTiles` 4 → 6; coalesced token-major Gram loads with transposed shared stride 136/STEP 128; channel_apply 256 tokens/block amortizing the attention matrix and block sums; interaction shared weights + 4 tokens/warp (later reverted) | Profile sum 202.1 → 193.5 ms: channel_gram 13.0 → 8.1, channel_apply 10.2 → 6.0, gemm_f32 27.0 → 24.4, qkv 24.7 → 24.0; interaction 12.2 → 14.1 | kept except interaction |
| 3 | Interaction shared-weight/4-token variant | Probe interaction 12.2 → 14.1 ms (regressed; serialized per-warp tokens/latency hiding outweighed reduced global weight reads) | reverted |
| 4 | Full fused 192-column GEMM + residual + LayerNorm (`OutTiles=12`) | gemm_res 47.4 ms replacing gemm_f32 24.4 + residual_norm 30.7 + group_conv 2.3; profile sum 193.5 → 185.0 ms; VGPR 168 / 36 KiB LDS halved GEMM throughput | kept temporarily, superseded |
| 5 | Fused 192-column panel/row-stride trials (`panel 32/stride 2`, `panel 64/stride 2`) | gemm_res 47.4 → 62.4 / 53.6 ms (shared bank conflicts and panel barriers outweighed occupancy) | ignored/reverted |
| 6 | Split epilogue: normal `OutTiles=6` `dat2_gemm_res` adds residual+bias and writes residual stream or scaled group input; separate bare norm kernel; vectorized 8-wide half/float residual accesses | First scalar-store epilogue regressed to 52.5 ms; after 8-wide vectors gemm_res 28.3 ms + norm_bare 7.5 ms; profile sum 193.5 → 170.8 ms; 256-tile wall FP16 0.177 s / mixed 0.196 s | kept |

Final one-tile profile (`output/hip/dat2-profile-pass7/`, FP16): gemm_res
28.3 ms, qkv 23.8, gemm_gelu 21.0, conv3 17.7, depthwise 15.1, interaction
12.3, spatial attention 20.6 (both splits), channel Gram 8.2, norm_bare 7.5,
channel apply 6.0, sg_norm 5.2, rest ~4 ms; total ~170.8 ms kernel sum.

## Verification

- Parity against Torch ROCm FP32 on the real checkpoint (random inputs, TF32
  disabled), mixed / FP16 dB:
  - 16×16: 76.08 / 71.46; 5×9: 74.60 / 69.84; 45×83: 77.50 / 72.22;
    batch-2 34×50: 77.15 / 72.05; 256×256: 77.48 / 72.23.
- Scalar `PGRT_HIP_VARIANT=no-matmul` parity vs Torch FP32:
  - 16×16: 75.55 / 71.57; 5×9: 73.97 / 69.33; 45×83: 77.58 / 72.16;
    batch-2 34×50: 77.23 / 72.00; 256×256 FP16 72.25 (0.54 s/tile).
- Shared HIP page walker smoke on default build: 73×91 random page returned
  finite outputs for fixed tile 48 overlap 0 white-padding float32 and even
  tile 64 overlap 16 batch 2 uint8, in both FP16 and mixed precision.
- Default-arch build (`cargo check --release -p pemulih-gambar-rt --features hip`)
  compiled all four generic target images; `cargo fmt --all`,
  `ruff format scripts src`, `ruff check scripts src`, and `pyrefly check`
  passed.

## Gotchas

- Spatial attention position bias uses separate `[945][3]` tables for the
  8×32 and 32×8 splits (three heads each); shifted masks are region codes
  recomputed from the actual padded H/W (multiples of 32), and keys wrap on
  the padded torus while invalid `py >= h || px >= w` queries skip writes.
- WMMA accumulator mapping after `contiguous_rows`: element `j` of lane `l`
  is output row `second_operand_row (l % 16)` and output column
  `first_operand_column ((l/16)*8 + j)` for the GEMM/attention operand usage.
  In the spatial QK^T loop the key-column store needs the warp's key-slice
  offset (`warp * 64`); omitting it only showed up as low PSNR.
- Batch indexing in spatial attention: `qbase/kbase/vbase` already include
  `batch * h * w * 192`; pixel indices into those pointers must be local
  (`py * w + px`), while writes to the base `out` pointer use the global
  `batch * h * w + py * w + px`. Double-adding batch only broke batch > 1.
- FP16-mode residuals and the group convolution input/output are scaled by
  1/64 (`store_residual`/`load_residual`); `dat2_gemm_res` mode 1 calls the
  residual store helper which applies the scale itself, so pre-scaling the
  value double-scales it.
- The split `dat2_gemm_res` epilogue must load/store the 8-wide residual
  chunk with vector accesses; scalar per-element half stores/loads were 2×
  slower despite the same bytes.
- On gfx11 the WMMA probability operand needs both 8-value halves combined
  across the half-waves via `__shfl_xor(..., 16)`; gfx12 uses half-wave
  slices directly. The scalar fallback has different spatial-attention,
  channel-apply, Gram thread counts, and `dat2_gemm_res` grid/thread sizes;
  keep host selections in sync with `module.no_matmul()`.
- The fp16/mixed arena now uses the CUDA-style alias map (`fea -> x`,
  `hidden -> qkv[0..2]`, `mix/gated -> qkv[2]`, `conv_in/out -> qkv[0..2]`,
  upsampler tail reusing `x..`), cutting page peak VRAM by ~43% (642.7 ->
  364.7 MiB above background on `dat2-4x`). `norm` stays separate because the
  legacy HIP kernels use it across the block. The fp32 arena remains
  unaliased for now. Atomic depthwise sums make channel-map order
  non-deterministic at ~1e-3 scale (inherited from the CUDA branch atomic).

## Pass 1 (Phase 1.3) and Pass 4 (aliasing) update

- Phase 1.3 landed channel-map sigmoid fusion, fused FC1 + SGN LayerNorm,
  `OutTiles` tuning for `dat2_conv3`, register-softmax spatial attention
  (`exp2f`, padded shared K, in-place alpha), vectorized padded Gram/apply,
  16x16 LDS depthwise and fast GELU/sigmoid. Small 16x16 parity: mixed ~75.7
  dB, FP16 ~71.1 dB, finite across stress set.
- Pass 4 aliasing measured sequentially with `--timing-only` (`dat2-4x`):
  - batch-1 **164.24 ms/tile** (was 169.28, -3.0%), throughput **0.308 MPx/s**
    (was 0.299), peak VRAM **364.7 MiB above background** (was 642.7, -43.2%).
  - Small 64x64 fp16/mixed parity vs the pre-alias run stayed finite at
    71.4/77.3 dB; repeat-run differences up to ~0.0015 are explained by the
    existing atomic depthwise channel-sum ordering. Report:
    `output/hip/dat2-baseline/dat2-4x/batch-1/hip-fp16-p4-alias/report.json`.

## Reproduce

```bash
export PATH=/root/dev/rocm-sdk/bin:$PATH
export VIRTUAL_ENV=/root/dev/rocm-sdk
export ROCM_PATH=/root/dev/rocm-sdk/lib/python3.14/site-packages/_rocm_sdk_devel
export HIPCXX=/root/dev/rocm-sdk/bin/hipcc
export LD_LIBRARY_PATH=$ROCM_PATH/lib
export PGRT_SKIP_NVRTC=1
export PYTHONPATH=$PWD/src:$PWD/scripts
# Dev build: export PGRT_HIP_ARCHES=gfx1200; final validation leaves it unset.
cargo build --release -p pemulih-gambar-cli --features hip
target/release/pemulih-gambar-cli export \
  models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors \
  -o output/hip/dat2_4x.ummodel --kernel dat2
maturin develop --release --features hip --skip-install
python scripts/benchmark_esrgan.py dat2-4x fp32 --output output/hip/dat2-baseline
python scripts/benchmark_esrgan.py dat2-4x hip-fp16 \
  --native-model output/hip/dat2_4x.ummodel --output output/hip/dat2-baseline --tag final
python scripts/benchmark_esrgan.py dat2-4x hip-fp16 \
  --native-model output/hip/dat2_4x.ummodel --output output/hip/dat2-baseline \
  --tag final-timing --timing-only
# Repeat with hip-mixed for the mixed-precision row.
```

## Pass 4 completion update (shared arena, lazy staging, dead-kernel purge)

- Plan pins no host staging until `run_host`; session owns one shared arena and
  one lazy `HostStaging` (`hip_staging.rs`). Preparing `(1,3,256,256)` then
  `(1,3,128,256)` measured VRAM after the second shape 443.10 -> 369.00 MiB
  (-74.1 MiB); pinned RSS for `prepare((16,3,128,128))` above session-open went
  28.5 -> 2.7 MiB (second shape +32.6 -> +3.6 MiB).
- Removed unused `dat2_gemm_f32`, `dat2_residual_norm`, `dat2_group_conv_input`
  and split shared tiling/FP32 modules; native `.so` 10.99 -> 7.58 MB, gfx1200
  HSACO total 4.12 -> 0.699 MB.
- Output verification vs pre-Pass4 binary: direct 71.11 dB / tiled raw 67.85 dB
  (uint8 max 1 LSB), matching existing atomic depthwise-sum ordering noise.

## Pass 5 update (192-column mega-linears)

- Added `kernels/dat2/mega.hpp` and rewired the WMMA half path to six fused
  kernels (`dat2_ln_qkv_{fp16,mixed}`, `dat2_proj_fc1_{fp16,mixed}_{spatial,
  channel}`, `dat2_fc2_ln_qkv_{fp16,mixed}`); no_matmul keeps the previous
  scalar launches. Interaction is fused inside `proj_fc1`; the standalone
  `dat2_interaction` launch is skipped in WMMA mode. Blocks are 384 threads
  (12 waves), 64 tokens x 192 cols, FP32 WMMA accumulators, 48 KiB shared.
- Full official `dat2-4x` batch-1 results: FP16 **164.24 -> 139.70 ms/tile**
  (-14.9% vs p4), throughput **0.308 -> 0.362 MPx/s**, PSNR 68.87 dB,
  SSIM2 mean 87.38 (baseline 68.84 / 87.30), VRAM 364.8 MiB above bg;
  mixed **189.29 -> 149.12 ms/tile** (-21.2%), throughput
  **0.267 -> 0.339 MPx/s**, PSNR 73.37 dB, SSIM2 87.51. Reports:
  `output/hip/dat2-baseline/dat2-4x/batch-1/{hip-fp16,hip-mixed}-p5-final/report.json`.
- Post-mega profile (`output/hip/dat2-profile-p5-mega/`, 150.6 ms kernel sum):
  proj_fc1 spatial/channel 24.46/24.26 ms, depthwise 23.87 ms, fc2_ln_qkv
  20.45 ms, conv3 15.3 ms, spatial_attn(+shifted) 21.13 ms, channel gram+apply
  11.95 ms. Half depthwise/gelu was retuned (row-major pointer loop, fast GELU
  reciprocal), giving the final 139.70 ms over the earlier 142.10 ms.

## Pass 6 update (register epilogues, WMMA interaction, vector widths)

- `dat2/mega.hpp`: the interaction gate now converts the 11x192 FP32 `si_w1`
  to FP16 shared panels and computes `W1 * x` for 64 tokens with WMMA (4 warps,
  12 K16 MMAs), then applies GELU/weighted-sum per token and builds the 64x192
  result with vectorized half8 loads/stores. This replaces the scalar per-token
  11-vector dot/GELU loop (~22x fewer warp GELU instructions).
- Both `proj_fc1` normalization epilogues (projection residual -> fc1 input, and
  the second fc1 half -> affine norm) now reduce per-token mean/variance across
  the 3 warp-column groups in registers and a tiny shared float stats array,
  write the input panel layout directly, and use 16-byte vector loads/stores for
  residual, bias, gamma/beta, cmap, hidden and interactive vectors (preserving
  the 1/64 half residual scaling). The old 48 KiB `stage_float`/24 KiB
  `stage_gelu_half` shared staging paths are gone from the WMMA path.
- `dat2/common.hpp`: depthwise now shares four staged input rows across each
  warp's two output rows with a sliding 3-column register window, reducing
  shared loads (~0.35 ms/tile in isolation; small alongside the epilogue win).
- Full official `dat2-4x` batch-1 results (p5 -> p6):
  FP16 **139.70 -> 119.26 ms/tile** (-14.6%), throughput **0.362 -> 0.424
  MPx/s** (+17.1%), PSNR 68.87 dB (pages 69.13 / 68.41 / 68.88 / 69.12, same
  as p5), SSIM2 mean 87.43 (p5 87.38), peak device VRAM 422.0 MiB (same);
  mixed **149.12 -> 135.19 ms/tile** (-9.3%), throughput **0.339 -> 0.374
  MPx/s** (+10.3%), PSNR 73.37 dB, SSIM2 87.46. Reports:
  `output/hip/dat2-baseline/dat2-4x/batch-1/{hip-fp16,hip-mixed}-p6-final/report.json`.
  The previous p5 reports remain untouched.
- Sequential GPU verification: full pages above; small-shape finite parity
  (2x3x34x50 fp16 vs mixed 73.09 dB); `cargo fmt --all -- --check`;
  `PGRT_HIP_ARCHES=gfx11-generic,gfx12-generic,gfx10-1-generic,gfx10-3-generic
  cargo check -p pemulih-gambar-rt --features hip --no-default-features`
  passed. DAT2 4x now beats Vulkan `coop-acc32` (119.26 vs 128.59 ms/tile).
