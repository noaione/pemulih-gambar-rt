# MoESR HIP migration

Status: MoESR HIP is implemented for the FP16/mixed NHWC path on gfx11/gfx12
(WMMA) and gfx10 (scalar fallback), plus an NHWC FP32 reference path (see
`hip-fp32.md`; schema 1 packages are limited by their FP16 dense weights).

## Workload

From [the MoESR handoff](handoff-moesr.md) and
`scripts/benchmark_architectures.py moesr`: checkpoint
`models/4x_dwtp_ds_moesr_v2.pth`, three 900x1350 pages in `samples/mscale`,
batch 2, tile 256, overlap 0, replicate edge padding. Individual per-tile
latency is measured with a synchronized batch-1 session. Torch ROCm FP32 was
measured once; repeat runs use `--timing-only`.

## Implementation

- `hip/kernels/moesr/kernels.hip`: generic runtime 3x3 WMMA convolution
  (16x16 spatial tile, 512 threads, 32-channel K chunks, FP32 accumulation).
  Output channels are split into <=128-channel launches (`moesr_conv_1..8`),
  which gives 8 output tiles for full-width chunks. `moesr_expand_fused_wmma`
  loops over all 64-wide output chunks in one launch with a resident 64-channel
  spatial halo and double-buffered K=32 weight stages, applying the fused
  plain-gate epilogue (rounding FP32 accumulators to FP16 before bias/data
  math) and writing the 48 branch channels to `projected`.
  `moesr_project_fused_{norm,res}` fuse the 176/96->64 projection, bias + Mish,
  gamma residual, next LayerNorm, and state update; LayerNorm reduces the 32
  channels owned by each lane pair with one `shfl_xor(16)`.
- `hip/kernels/moesr/kernels_gfx10.hip`: scalar `amd_mixed_dot` fallback for
  gfx10 and `PGRT_HIP_VARIANT=no-matmul`. It runs the original non-fused path
  with standard convolutions and full `gate_full/reduced` kernels.
- `hip/kernels/moesr/common.hpp`: RGB pack with CUDA-compatible even-dimension
  clamp (`h - 2` / `w - 2`), fused input bias + LayerNorm, residual + LayerNorm,
  half2 residual, downsampling pixel-unshuffle/leaky/norm, upsampling
  shuffle/leaky/residual/norm and add, grouped Mish gate, branch-only Mish gate
  for the fused WMMA path, and 4x output pixel-shuffle. Pointwise math,
  LayerNorm reductions and depthwise filters stay in FP32.
- `rt/moesr/hip.rs`: reuses the existing `Network::new(false, false)` source
  descriptor and `Network::new(true, false)` padded device layout with
  `device_weights(source, target, data, false, false)`. The arena mirrors the
  CUDA activation buffers (`initial`, `state`, `reduced`, `normalized`,
  `projected`, `gated`); on WMMA, `projected` only needs 64 channels per
  padded pixel instead of 344 because the fused expand writes branch channels
  into a 48-channel stride. The scalar fallback keeps the 344-channel projected
  buffer. Forward is captured in one HIP graph and the shared HIP page walker
  supports all tiling layouts.

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB. Batch-2 MPx/s is input
page pixels per second (including host transfers); per-tile latency is the
synchronized batch-1 call.

| MoESR (`4x_dwtp_ds_moesr_v2`) | Batch-1 ms/tile | Total batch s | Batch-2 input MPx/s | Median image ms | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 198.87 | 15.439 | 0.236 | 5,152.4 | reference | — | 1,180.8 (1,123.6) |
| HIP FP16 initial | 64.98 | 4.708 | 0.774 | 1,570.7 | 67.295 | 87.216 / 87.030 | 621.9 (564.7) |
| HIP FP16 final | 49.37 | 3.655 | 0.997 | 1,219.8 | 67.295 | 87.216 / 87.030 | 515.2 (458.0) |
| HIP FP16 repeat (`--timing-only`) | 49.54 | 3.669 | 0.993 | 1,223.2 | — | — | 513.0 (455.8) |
| HIP FP16 WMMA fusion pass | **46.76** | **3.404** | **1.071** | **1,135.1** | **67.294** | **87.187 / 87.038** | **515.3 (458.1)** |

Final HIP is 4.25x faster per tile than Torch FP32 (46.76 ms vs 198.87 ms) and
uses 665 MiB less peak device memory on the page benchmark.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First WMMA version: generic conv chunk <=64, ported non-fused pointwise/gate kernels | 64.98 ms/tile, 621.9 MiB peak VRAM | kept as baseline |
| Raise WMMA output chunk 64 -> 128 (`moesr_conv_5..8`) | `rocprofv3` 256 tile: 66.5 -> 64.6 ms GPU; conv time ~45.6 -> 42.0 ms; no spills (VGPR 96, scratch 0) | kept |
| Gate thread split (24 depthwise channels per pixel, one channel/thread) and 64 -> 256 gate blocks | No measurable end-to-end gain; full gate stayed ~0.47 ms/call in profile (batch2 124.6 vs 124.7 ms), reduced gate only 1.28 -> 1.19 ms | ignored; kept simpler direct CUDA port |
| Fuse plain Mish gate into WMMA expand epilogue (`moesr_expand_conv_*`) and add branch-only gate; shrink `projected` 344 -> 64 channels on WMMA | 64.98 -> 49.37 ms/tile (-24%), page 1.57 -> 1.22 s, VRAM 621.9 -> 515.2 MiB; PSNR/SSIM unchanged | kept |
| WMMA fusion pass: resident-halo multi-chunk expand, LDS-tiled branch gate, fused projection + Mish + residual + LayerNorm | `moesr` 49.37 -> **46.76 ms/tile** (-5.3%), batch 3.655 -> 3.404 s, PSNR 67.294 -> 67.294 dB, SSIM2 87.216/87.030 -> 87.187/87.038, VRAM 515.2 -> 515.3 MiB. Expand kernel loops all 344/192 output chunks in one CTA with 64-ch halo resident in 46.7 KiB LDS + 2x5 KiB weight stages, one barrier/tap; branch tiled kernel uses 13 KiB float LDS and 256 threads; fused project removes 24 project launches + 24 norm/residual launches per tile and the `projected` round-trip. Stress set finite, parity 67.29 dB | kept |
| Debug pass: fused epilogue pad condition | Initial fused run scored 38.8 dB because reduced group 22 matched `off + 8 == stride` and overwrote group 23 with zeros; fixed by checking the last global group (`goc + 8 == total_channels`) | kept fix |
| Debug pass: tiled branch gate reads | First tiled implementation read 16 channels through one `uint4` (8 halves), producing 23 dB; fixed with two `uint4` loads per type, restoring exact old PSNR | kept fix |

After the fused pass, `rocprofv3` on one 256 tile reports roughly: expand convs
27.7 ms (8-tile, 6-tile and 4-tile chunks), standard convs 17.5 ms (mostly
176/96->64 projection and up/down), residual/LayerNorm ~2.7 ms, branch gates
3.2 ms, other pointwise <2 ms. The main convolutions run near 35 TFLOP/s
effective on this device, so further gains would need flop/layout changes such
as porting the CUDA swizzled fused expansion rather than more launch tuning.

## Verification

- Small-input parity vs Torch FP32 after the fused pass:
  - 16x16: FP16 66.03 dB, mixed 66.25 dB.
  - 17x19: 65.55 dB FP16 / 65.73 dB mixed (earlier non-fused check); 66.0 dB
    on the cross-shape sweep after the fused pass.
  - 3x5 and batch-2 8x9 were also finite and matched (76.5 dB / 64.5 dB on the
    sweep input).
- Scalar no-matmul fallback: 16x16 65.87 dB, 17x19 65.51 dB; isolated 64x64
  tile ~17.5 ms wall.
- Benchmark stress set all finite (94.99 dB black, 60.39-75.87 dB on the
  remaining stress inputs/pages); pooled page PSNR 67.295 dB, SSIMULACRA2
  87.216 / 87.030.
- Shared HIP page walker stress: `fixed`/`variable`/`even`/`fewest-even` x
  overlap 0/19 x `centered`/`linear` all returned finite 404x492 pages
  (`output/hip/moesr-verify.log`).

## Reproduce

```bash
target/release/pemulih-gambar-cli export models/4x_dwtp_ds_moesr_v2.pth \
  -o output/hip/moesr.ummodel --kernel moesr
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py moesr fp32 --output output/hip/moesr-baseline
python scripts/benchmark_architectures.py moesr hip-fp16 --native-model output/hip/moesr.ummodel \
  --output output/hip/moesr-baseline --tag final
python scripts/benchmark_architectures.py moesr hip-fp16 --native-model output/hip/moesr.ummodel \
  --output output/hip/moesr-baseline --tag final-timing --timing-only
```

Reports are in `output/hip/moesr-baseline/moesr/batch-2/` (`fp32`,
`hip-fp16-initial`, `hip-fp16-final`, `hip-fp16-final-timing`). Profiles are in
`output/hip/moesr-profile*`.
