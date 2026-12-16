# ESRGAN HIP migration

Status: ESRGAN HIP is implemented for the FP16/mixed NHWC half path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback). The FP32 NCHW-cuDNN path is
still CUDA-only. All three MangaJaNai presets were validated and benchmarked.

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
  optional FP32 bias, and optional 0.2 LeakyReLU. Blocks cover 16x16 pixels
  (512 threads, one 16-pixel row per wave), staging a 32-channel halo and each
  tap's weight panel in LDS; K is streamed in 32-channel chunks.
- `hip/kernels/esrgan/kernels_gfx10.hip`: scalar `amd_mixed_dot` fallback with
  the same runtime shape parameters.
- `hip/kernels/esrgan/common.hpp`: pack/unshuffle (reflection into NHWC),
  strided NHWC copy, vectorised residual/add/nearest2x/unpack kernels.
- `rt/esrgan/hip.rs`: reuses the existing source/destination `Network` builders
  and `pack_half_weights` to produce FP16 OHWI weights + FP32 biases, captures
  the complete RRDB trunk, upsample stages and HR tail into one HIP graph, and
  supports shared HIP page tiling. No RDB strided-cat copies are done inside a
  block: the current RDB state lives in `cat_buf[0..nf]` and is updated in place
  by `rdb_residual`; only one `rrdb -> cat` copy is needed per RRDB.

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB.

| Preset | Backend | Batch-1 ms/tile | Total s | MPx/s | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `2x-1300` | Torch FP32 | 47.31 | 3.406 | 1.070 | reference | — | 574.3 (517.1) |
| `2x-1300` | HIP FP16 full run | 21.80 | 1.570 | 2.322 | 66.523 | 90.078 / 89.731 | 358.1 (300.9) |
| `2x-1300` | HIP FP16 repeat | 21.53 | — | 2.351 | — | — | 358.1 (300.9) |
| `4x-1300` | Torch FP32 | 172.94 | 18.159 | 0.201 | reference | — | 911.9 (854.7) |
| `4x-1300` | HIP FP16 full run | 63.54 | 6.672 | 0.546 | 59.418 | 87.116 / 86.707 | 542.1 (484.9) |
| `2x-2048` | Torch FP32 | 47.45 | 3.322 | 0.965 | reference | — | 541.3 (484.1) |
| `2x-2048` | HIP FP16 full run | 21.29 | 1.490 | 2.152 | 67.593 | 88.891 / 88.891 | 358.1 (300.9) |

GPU-tiled `run_tiled` on `2x-1300` (batch 1, tile 256, overlap 32, Even, uint8
output, timing-only repeat): 0.499 / 0.500 / 0.497 s per page, 2.435 MPx/s,
peak device VRAM 390.1 MiB (333 MiB above background).

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| Generic scalar fallback (`amd_mixed_dot`) | one 256x256 `2x-1300` probe ~69–72 ms | kept for gfx10 |
| Generic WMMA conv template (16-tile height, LDS halo + weight panel, 512 threads) | 21.8 ms/tile official; 22.0 ms GPU profile | kept |
| Keep RDB state in `cat_buf[0..nf]`, residual updates in place, drop one copy per RDB | copy time 0.16 ms/tile total; reduced memory by one 64ch buffer | kept |
| Dedicated CUDA fused direct_rdb/direct_c5/Winograd/fast_tail paths | not ported; generic WMMA is already faster than Torch FP32 and handles all presets | deferred |
| Strip tail (full-resolution ping-pong buffers used instead) | peak VRAM 542 MiB on 4x-1300, fits comfortably | deferred |

The GPU profile (`output/hip/esrgan-profile/`) is 20.96 ms of 22.16 ms in the
345 `conv3x3_*` launches (276 `cout=32` at 45.4 us, 74/68 `cout=64` at 111 us),
with residual kernels ~0.9 ms and everything else <0.4 ms.

## Verification

- Tensor parity vs Torch FP32 on 24x32 inputs: `2x-1300` 62.26 dB fp16 and
  62.39 dB mixed; `4x-1300` 54.93 / 54.95 dB.
- Scalar `PGRT_HIP_VARIANT=no-matmul` fallback matches Torch on the same input
  (61.62 dB) and is finite.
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
