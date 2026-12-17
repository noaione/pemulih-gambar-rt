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
| `4x-1300` | Torch FP32 | 172.94 | 18.159 | 0.201 | reference | — | 911.9 (854.7) |
| `4x-1300` | HIP FP16 full run | 63.54 | 6.672 | 0.546 | 59.418 | 87.116 / 86.707 | 542.1 (484.9) |
| `4x-1300` | HIP FP16 opt1 full | **54.88** | **5.762** | **0.633** | 59.590 | 87.167 / 86.876 | 548.1 (490.9) |
| `4x-1300` | HIP FP16 opt1 repeat | 54.99 | 5.774 | 0.631 | — | — | 548.1 (490.9) |
| `2x-2048` | Torch FP32 | 47.45 | 3.322 | 0.965 | reference | — | 541.3 (484.1) |
| `2x-2048` | HIP FP16 full run | 21.29 | 1.490 | 2.152 | 67.593 | 88.891 / 88.891 | 358.1 (300.9) |
| `2x-2048` | HIP FP16 opt1 full | **16.95** | **1.186** | **2.703** | 67.710 | 88.995 / 88.995 | 360.1 (302.9) |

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
| Tail nearest2x/upconv folding and strip tail | CUDA `tail_kind` layouts/custom kernels not ported yet; tail is ~6–8% of runtime | deferred |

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
