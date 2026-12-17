# ESRGAN HIP migration

Status: ESRGAN HIP is implemented for the FP16/mixed NHWC half path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), plus an NHWC FP32 reference
path (see `hip-fp32.md`). All three MangaJaNai presets were validated and
benchmarked.

## Workload

From [the ESRGAN handoff](handoff-esrgan.md): batch 1, Even tiling with centered
overlap (`2x-1300`: tile 256 overlap 32 on `samples/mscale`; `4x-1300`: tile
256 overlap 48 on `samples/mscale`; `2x-2048`: tile 256 overlap 32 on
`samples/mscale-big`). Torch ROCm FP32 was run once per preset; later runs used
`--timing-only`.

## Implementation

- `hip/kernels/esrgan/kernels.hip`: one generic WMMA 3x3 convolution template
  instantiated for 1..8 16-channel output tiles. It handles arbitrary runtime
  `cin`/`cout` multiples of 8, input/output strides and output channel offsets,
  optional FP32 bias, and optional 0.2 LeakyReLU. Blocks cover 32x16 pixels
  (512 threads, one 32-pixel row per wave), stage a 32-channel halo in LDS and
  double-buffer the per-tap weight panel with register prefetch, streaming K in
  32-channel chunks. A second fused epilogue mode applies `residual + scale *
  conv` for `conv5`/`conv_body`, or updates the RRDB buffer directly for the
  last RDB in a block.
- `hip/kernels/esrgan/kernels_gfx10.hip`: scalar `amd_mixed_dot` fallback with
  the same runtime shape parameters and fused epilogue modes.
- `hip/kernels/esrgan/common.hpp`: pack/unshuffle (reflection into NHWC),
  vectorised copy/nearest2x/unpack kernels.
- `hip/kernels/esrgan/kernels.hip` tail kernels: `upconv_nearest2x_leaky_f16`
  computes the CUDA-folded four-quadrant 2x2 LR upconvolutions (pre-swizzled
  `tail_kind=1` weights, 8x8 input tiles with a 10x10 LDS halo, double-buffered
  weight stages), and `hr_conv1_unpack_f16/f32` fuses Conv3x3(64->3) + bias +
  planar NCHW output (4x16 tiles, LDS input halo and all 36 swizzled weight
  panels). `rt/esrgan/hip.rs` reuses `esrgan/network.rs::tail_strips` to run the
  tail in body-row strips of at most 32 rows, shrinking the tail feature
  buffers from full output resolution to one strip. The CUDA `fast_tail`
  weight layouts (`tail_kind=1` upconvs, `tail_kind=2` hr_conv1) are reused
  unchanged from `pack_half_weights`; the gfx10/no-matmul fallback keeps the
  original unfused tail path.
- `rt/esrgan/hip.rs`: reuses the existing source/destination `Network` builders
  and `pack_half_weights` to produce FP16 OHWI weights + FP32 biases, captures
  the complete RRDB trunk, upsample stages and HR tail into one HIP graph, and
  supports shared HIP page tiling. Two concat buffers ping-pong between RDBs;
  `conv5` fuses the 0.2 residual in its FP32 epilogue, the last RDB updates
  `rrdb_buf` directly, and `conv_body` fuses the feature-add shortcut. Only one
  `rrdb -> cat` copy is needed per RRDB.

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB.

| Preset | Backend | Batch-1 ms/tile | Total s | MPx/s | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `2x-1300` | Torch FP32 | 47.31 | 3.406 | 1.070 | reference | — | 574.3 (517.1) |
| `2x-1300` | HIP FP16 full run | 21.80 | 1.570 | 2.322 | 66.523 | 90.078 / 89.731 | 358.1 (300.9) |
| `2x-1300` | HIP FP16 repeat | 21.53 | — | 2.351 | — | — | 358.1 (300.9) |
| `2x-1300` | HIP FP16 opt1 full | **17.47** | **1.258** | **2.898** | 66.679 | 90.075 / 89.638 | 360.2 (302.9) |
| `2x-1300` | HIP FP16 opt1 repeat | 17.39 | 1.252 | 2.911 | — | — | 360.2 (302.9) |
| `2x-1300` | HIP FP16 fast-tail | 17.58 | 1.266 | 2.879 | 67.159 | 90.085 / 89.714 | 312.2 (255.0) |
| `4x-1300` | Torch FP32 | 172.94 | 18.159 | 0.201 | reference | — | 911.9 (854.7) |
| `4x-1300` | HIP FP16 full run | 63.54 | 6.672 | 0.546 | 59.418 | 87.116 / 86.707 | 542.1 (484.9) |
| `4x-1300` | HIP FP16 opt1 full | **54.88** | **5.762** | **0.633** | 59.590 | 87.167 / 86.876 | 548.1 (490.9) |
| `4x-1300` | HIP FP16 opt1 repeat | 54.99 | 5.774 | 0.631 | — | — | 548.1 (490.9) |
| `4x-1300` | HIP FP16 fast-tail | 55.26 | 5.802 | 0.628 | 59.561 | 87.144 / 86.800 | 366.3 (309.0) |
| `2x-2048` | Torch FP32 | 47.45 | 3.322 | 0.965 | reference | — | 541.3 (484.1) |
| `2x-2048` | HIP FP16 full run | 21.29 | 1.490 | 2.152 | 67.593 | 88.891 / 88.891 | 358.1 (300.9) |
| `2x-2048` | HIP FP16 opt1 full | **16.95** | **1.186** | **2.703** | 67.710 | 88.995 / 88.995 | 360.1 (302.9) |
| `2x-2048` | HIP FP16 fast-tail timing | 17.11 | 1.198 | 2.678 | — | — | 312.2 (255.0) |

GPU-tiled `run_tiled` on `2x-1300` (batch 1, tile 256, overlap 32, Even, uint8
output): baseline 0.499 / 0.500 / 0.497 s per page, 2.435 MPx/s, peak device
VRAM 390.1 MiB; opt1 0.400 / 0.417 / 0.414 s per page, 1.230 s total,
2.963 MPx/s, peak 392.1 MiB, SSIM2 90.075.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| Generic scalar fallback (`amd_mixed_dot`) | one 256x256 `2x-1300` probe ~69–72 ms | kept for gfx10 |
| Generic WMMA conv template (16-tile height, LDS halo + weight panel, 512 threads) | 21.8 ms/tile official; 22.0 ms GPU profile | kept |
| Keep RDB state in `cat_buf[0..nf]`, residual updates in place, drop one copy per RDB | copy time 0.16 ms/tile total; reduced memory by one 64ch buffer | kept |
| Dedicated CUDA fused direct_rdb/direct_c5/Winograd/fast_tail paths | not ported; generic WMMA is already faster than Torch FP32 and handles all presets | deferred |
| Strip tail (full-resolution ping-pong buffers used instead) | peak VRAM 548 MiB on 4x-1300, fits comfortably | deferred |
| Wider 32x16 tile (512 threads, one 32-pixel row/wave) + double-buffered LDS weights prefetched into registers | 2x 22.0 → 17.8 ms probe; 4x 60.0 → 53.4 ms probe; halves per-pixel weight reloads and drops half the tap barriers while keeping 16-wave occupancy for `cout=32/64` | kept |
| Fuse `conv5` residual and last-RDB update into WMMA epilogue; ping-pong `cat` buffers; fuse `conv_body` shortcut | removed 69 `rdb_residual`, 23 `rrdb_residual`, 1 `add_nhwc` and `conv5_buf`; official 2x 21.8 → 17.47 ms, 4x 63.54 → 54.88 ms, 2x-2048 21.29 → 16.95 ms | kept |
| Stage all 9 taps of weights in LDS at once (K step16, no padding) | slower (24.3 ms probe vs 22.4 baseline): extra LDS footprint lowered occupancy and removed bank-conflict padding | reverted |
| 256-thread 16x16 two-row/wave variant (before wide tile) | 2x probe 20.7 ms (improved), 4x unchanged; superseded by 32x16 wide tile with weight prefetch | replaced |
| Tail nearest2x/upconv folding and strip tail | Ported CUDA `tail_kind=1` quadrant-folded upconv (8x8 tiles, 10x10 LDS halo, double-buffered swizzled stages), fused `hr_conv1_unpack_f16/f32` (4x16 tiles, LDS halo + 36 weight panels) and `tail_strips` (window ≤32 body rows). 2x-1300: 17.58 ms/tile, PSNR 67.159 dB, SSIM2 90.085/89.714, peak VRAM 312.2 (255.0 above bg) instead of 360.2 (302.9); 4x-1300: 55.26 ms/tile, PSNR 59.561 dB, SSIM2 87.144/86.800, peak VRAM 366.3 (309.0 above bg) instead of 548.1 (490.9); 2x-2048 timing 17.11 ms/tile, 312.2 (255.0) MiB. Outputs match the previous tail at the tested shapes; latency is unchanged within noise because the tail is only 6–8% of runtime, while tail feature VRAM falls by ~48 MiB (2x) / ~182 MiB (4x) above background. Reports under `output/hip/esrgan-baseline/*/batch-1/hip-fp16-fast-tail/` | kept |

The current GPU profile (`output/hip/esrgan-profile-{2x,4x}-w2/`) is 17.9 ms
(`2x`) and 58.9 ms (`4x`, profiler adds overhead vs 53 ms probe) with the RDB
`conv3x3_2` at 9.76 / 33.61 ms, fused `conv3x3_res_4` + `conv3x3_rrdb_4` at
6.50 / 20.28 ms, and the tail (upconvs + `hr_conv0` + `hr_conv1`) about
1.45 / 4.40 ms.

## Verification

- Tensor parity vs Torch FP32 on 24x32 inputs: `2x-1300` 62.26 dB fp16 and
  62.39 dB mixed; `4x-1300` 54.93 / 54.95 dB.
- Scalar `PGRT_HIP_VARIANT=no-matmul` fallback matches Torch on a 24x32 input
  after the fused-epilogue change: `2x` 62.74 dB fp16 / 62.87 dB mixed,
  `4x` 55.13 / 55.15 dB, all finite.
- All full runs against the stored Torch FP32 references use
  `--tag opt1`; timing-only repeats use `--tag opt1-repeat`.
- Full benchmark runs against Torch FP32 are in `output/hip/esrgan-*-hip-wmma.log`;
  layout stress (`fixed`, `variable`, `even`, `fewest-even` x overlap 0/19 x
  centered/linear) passed for both 2x and 4x models (`output/hip/esrgan-verify.log`).

## Reproduce

```bash
target/release/pemulih-gambar-cli export models/mjn/2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth \
  -o output/hip/mjn_2x_1300.ummodel --kernel esrgan
maturin develop --release --features hip --skip-install
python scripts/benchmark_esrgan.py 2x-1300 fp32 --output output/hip/esrgan-baseline
python scripts/benchmark_esrgan.py 2x-1300 hip-fp16 --native-model output/hip/mjn_2x_1300.ummodel \
  --output output/hip/esrgan-baseline --tag wmma
python scripts/benchmark_esrgan.py 2x-1300 hip-fp16 --native-model output/hip/mjn_2x_1300.ummodel \
  --output output/hip/esrgan-baseline --tag final --timing-only
```

## Pass 4 completion update (dead kernels, fast-tail interleaved check)

- Removed dead `rdb_residual`/`rrdb_residual`/`add_nhwc` kernels and capped
  WMMA `OutTiles` instantiations to {1,2,4} (both WMMA and gfx10 fallback);
  shared tiling/FP32 modules and lazy pinned staging apply. Direct 2x/4x output
  finite and bit-identical old vs new.
- Fast-tail interleaved A/B against the pre-tail commit (`2c5891d`, reports
  under `output/hip/esrgan-baseline/{2x-1300,4x-1300}/batch-1/hip-fp16-ab-*`):
  2x old 17.537/17.4867/17.5339 vs current 17.5473/17.5457 ms/tile (first
  current run 20.2906 was a cold outlier); 4x old 55.4987/55.7877 vs current
  55.4006/56.0717 ms/tile. Fast tail is latency-neutral within noise, with
  ~48/182 MiB smaller feature buffers at 2x/4x.

## Pass 5 update (WMMA Winograd prototype rejected)

- Prototyped a HIP WMMA Winograd F(2x2, 3x3) path using the existing
  `Network::build(..., with_winograd=true)` packed weights, 4x8 output-tile
  blocks, fused leaky/RDB/RRDB/body epilogues, and both f32-accum and selective
  f16-accum (`HalfAcc`) variants.
- Result on `2x-1300` with `--kernel-option winograd=1`:
  **26.51 ms/tile** vs 17.58 direct (+50.8% slower), throughput 1.909 vs
  2.879 MPx/s, PSNR **65.21 dB** vs 67.16 (-1.95 dB), SSIM2 mean 89.99 vs
  90.08, peak background VRAM 310.8 vs 255.0 MiB (+55.8 MiB from expanded
  Winograd weights). Profile (`output/hip/esrgan-wino-profile-{0,1}/`):
  winograd kernel sum 27.36 ms vs direct 17.78 ms; `winograd_f2x2_leaky_32`
  alone was 18.43 ms vs direct `conv3x3_2` 9.77 ms. Report:
  `output/hip/esrgan-baseline/2x-1300/batch-1/hip-fp16-p5-wino/report.json`.
- Rejected and fully reverted: no Winograd kernels/options remain in HIP.
  Selective `HalfAcc` WMMA was also measured slower in a standalone gfx1200
  microbenchmark (66.85/72.57 TFLOP/s vs 76.25/77.58 f32 accum) and lower
  precision in the prototype (tile PSNR 58.0 vs 63.3 dB vs direct), so it was
  not enabled.
