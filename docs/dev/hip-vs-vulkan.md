# HIP versus Vulkan comparisons

Status: measured on 2026-12-17 with the RX 9060 XT (gfx1200), Ubuntu, ROCm
10.2.0 SDK, RADV Mesa 26.0.8-1ubuntu0.3, and the default-arch HIP build; updated
2026-12-18 after the RADV Vulkan fixes and the HIP Pass 6/7 optimizations. All
measurements use the official family benchmarks and checkpoints. This comparison
now covers all 11 families: GateRV3 (original and IDC), GateRV2, MoESR, MoSR
(`mosr`, `mosr-l`, `mosr-t`), SMoSR, FiGSR, GFISRv2, SPAN, ESRGAN (`2x-1300`,
`2x-2048`, `4x-1300`), DAT2 and FDAT (`M 2x`, `M 4x`, `XL 4x`).

## Vulkan modes

Four Vulkan FP16 configurations were compared with HIP FP16:

| Label | `precision` | `kernel_options` |
| --- | --- | --- |
| `vk-coop-acc16` | `fp16` | `cooperative_matrix=1, fp16_accumulation=1` |
| `vk-coop-acc32` | `fp16` | `cooperative_matrix=1, fp16_accumulation=0` |
| `vk-nocm-acc16` | `fp16` | `cooperative_matrix=0, fp16_accumulation=1` |
| `vk-nocm-acc32` | `fp16` | `cooperative_matrix=0, fp16_accumulation=0` |

`vk-coop-acc32` (cooperative matrix with FP32 accumulation) is the reliable
reference on RADV. RADV reports FP16-accumulating cooperative matrices but gfx12
produces large numerical errors with them; the session detects RADV and keeps
the cooperative-matrix backend while forcing FP32 accumulation, so
`vk-coop-acc16` on RADV runs the same arithmetic as `vk-coop-acc32` (its
diagnostics show `coopmat_fp16_accumulation=0`). Other drivers still use FP16
cooperative-matrix accumulation for `vk-coop-acc16`. `‡` marks a row with a
caveat noted below.

The Vulkan runs used `--vulkan-device 0` (RADV GFX1200). Benchmark scripts and
reports:

- GateRV3 original and IDC: `scripts/benchmark_hip.py`, reports under
  `output/hip/vulkan-compare/gaterv3-{original,idc}/{torch,hip-fp16,vulkan-coop-acc16,vulkan-coop-acc32,vulkan-nocm-acc16,vulkan-nocm-acc32}/`.
  The Torch FP32 reference pages were regenerated once because the earlier
  report-only directories had no `.npy`/`.png` outputs.
- Other families: `scripts/benchmark_architectures.py <family> vulkan-fp16
  --native-model output/hip/<model>.umodel --vulkan-device 0
  --vulkan-option cooperative_matrix=<0|1> --vulkan-option
  fp16_accumulation=<0|1>`, reports under
  `output/hip/<family>-baseline/<family>/batch-*/vulkan-fp16-vulkan-{coop-acc16,coop-acc32,nocm-acc16,nocm-acc32}/`.
- SPAN, ESRGAN, DAT2 and FDAT: `scripts/benchmark_esrgan.py <preset> vulkan-fp16
  --batch 1 --native-model output/hip/<model>.umodel --vulkan-device 0
  --kernel-option cooperative_matrix=<0|1> --kernel-option
  fp16_accumulation=<0|1>`, reports under
  `output/hip/{span,esrgan,dat2,fdat}-baseline/<preset>/batch-1/vulkan-fp16-vulkan-{coop-acc16,coop-acc32,nocm-acc16,nocm-acc32}/`.
- HIP reports: `output/hip/vulkan-compare/gaterv3-*/hip-fp16/` and the
  `<family>-baseline` directories (`hip-fp16-final`, `hip-fp16-opt` for
  MoSR/MoSR-L/MoSR-T, `hip-fp16-compare-hip` for SMoSR/SPAN/ESRGAN,
  `hip-fp16-p6-final` for DAT2 and FDAT-M 2x, and `hip-fp16-p7-final` for
  FDAT-M 4x/XL; mixed FDAT p7 reports are `hip-mixed-p7-final`).

## Latency and throughput

Batch-1 ms/tile is the mean of individually synchronized batch-1 calls (GateRV3
reports `batch1_mean_tile_ms`; other families use
`average_batch1_tile_latency_ms`). Throughput is the workload page batch's input
MPx/s (`batch_input_mpx_per_second`; GateRV3 reports `batch16_mpx_per_s`):
GateRV3 original/IDC and GateRV2 are batch-16, MoESR/GFISRv2 are batch-2, and
MoSR (`mosr`, `mosr-l`, `mosr-t`), SMoSR, FiGSR, SPAN, ESRGAN, DAT2 and FDAT are
batch-1. Bold marks the faster of the two reliable FP32-accumulation
configurations per row (`HIP` versus `vk-coop-acc32`).

| Model | HIP FP16 ms/tile (batch MPx/s) | vk-coop-acc16 | vk-coop-acc32 | vk-nocm-acc16 | vk-nocm-acc32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GateRV3 original | **3.85 (8.430)** | 4.94 (6.614) | 4.95 (6.475) | 6.25 (5.459) | 6.51 (5.360) |
| GateRV3 IDC | 2.43 (10.60) | 2.40 (8.113) | **2.42 (8.104)** | 3.68 (6.649) | 3.69 (6.701) |
| GateRV2 | **3.38 (11.29)** | 4.74 (7.281) | 4.75 (7.161) | 5.61 (6.595) | 5.67 (6.504) |
| MoESR | **49.37 (0.997)** | 83.17 (0.618) | 83.00 (0.611) | 155.34 (0.327) | 162.94 (0.311) |
| MoSR | **120.44 (1.681)** | 157.32 (1.287) | 148.48 (1.364) | 237.53 (0.853) | 248.65 (0.814) |
| MoSR-L | **158.73 (1.276)** | 181.10 (1.118) | 176.76 (1.146) | 260.25 (0.778) | 272.95 (0.742) |
| MoSR-T | **25.52 (7.934)** | 37.66 (5.378) | 37.80 (5.358) | 57.51 (3.521) | 58.62 (3.454) |
| SMoSR | **2.89 (19.63)** | 7.34 (7.724) | 7.36 (7.703) | 12.00 (4.725) | 11.33 (5.006) |
| FiGSR | **23.92 (2.370)** | 26.06 (2.176) | 25.50 (2.224) | 37.63 (1.507) | 35.94 (1.578) |
| GFISRv2 | **25.47 (1.792)** | 34.21 (1.257) | 34.47 (1.172) | 65.57 (0.747) | 68.19 (0.727) |
| SPAN 2x | **2.31 (20.60)** | 4.27 (11.15) | 4.21 (11.31) | 12.06 (3.951) | 12.82 (3.716) |
| ESRGAN 2x-1300 | **19.57 (2.586)** | 25.12 (2.015) | 26.72 (1.895) | 68.58 (0.738) | 70.40 (0.719) |
| ESRGAN 2x-2048 | **17.16 (2.670)** | 24.98 (1.834) | 24.89 (1.841) | 68.34 (0.670) | 70.14 (0.653) |
| ESRGAN 4x-1300 | **55.71 (0.623)** | 68.05 (0.510) | 68.11 (0.510) | 240.29 (0.144) | 226.37 (0.153) |
| DAT2 4x | **119.26 (0.424)** | 127.94 (0.396) | 128.59 (0.394) | 484.04 (0.105) | 493.93 (0.102) |
| FDAT-M 2x | **10.69 (4.458)** | 11.63 (4.096) | 12.48 (3.819) | 45.19 (1.055) | 45.56 (1.046) |
| FDAT-M 4x | **42.39 (1.194)** | 43.62 (1.160) | 44.25 (1.144) | 184.98 (0.274) | 185.73 (0.273) |
| FDAT-XL 4x | **197.84 (0.256)** | 208.55 (0.243) | 208.26 (0.243) | 806.15 (0.063) | 822.90 (0.062) |

## Quality and VRAM

Raw-float PSNR is against the matching Torch FP32 page reference (peak 1,
before PNG quantization); SSIMULACRA2 is separate. VRAM values are the peak
device-used MiB reported by the runner (different runners sample slightly
different scopes; compare within a column).

| Model | HIP PSNR / SSIM2 mean (VRAM MiB) | vk-coop-acc16 | vk-coop-acc32 | vk-nocm-acc16 | vk-nocm-acc32 |
| --- | --- | --- | --- | --- | --- |
| GateRV3 original | 85.77 / 92.33 (454.5) | 85.79 / 92.33 (286.9) | 85.79 / 92.33 (286.9) | 75.50 / 92.01 (286.4) | 80.80 / 92.19 (286.4) |
| GateRV3 IDC | 71.82 / 92.01 (392.3) | 71.75 / 92.07 (226.3) | 71.75 / 92.07 (226.3) | 56.48 / 90.94 (225.8) | 68.46 / 92.11 (225.8) |
| GateRV2 | 75.03 / 90.44 (483.8) | 77.92 / 90.67 (313.5) | 77.92 / 90.67 (313.6) | 71.57 / 90.47 (312.5) | 75.41 / 90.55 (312.5) |
| MoESR | 67.29 / 87.22 (515.2) | 70.86 / 87.36 (488.8) | 70.86 / 87.36 (488.8) | 54.66 / 85.67 (487.8) | 70.29 / 87.30 (487.8) |
| MoSR | 67.73 / 87.33 (505.9) | 72.66 / 87.39 (378.0) | 72.66 / 87.39 (378.0) | 56.03 / 85.75 (377.5) | 71.78 / 87.43 (377.5) |
| MoSR-L | 66.84 / 86.94 (507.9) | 69.51 / 87.15 (378.7) | 69.51 / 87.15 (378.7) | 57.14 / 86.12 (378.2) | 68.27 / 87.04 (378.2) |
| MoSR-T | 68.73 / 89.72 (411.8) | 80.12 / 90.05 (246.6) | 80.12 / 90.05 (246.6) | 67.74 / 89.57 (246.1) | 77.29 / 90.01 (246.1) |
| SMoSR | 72.96 / 89.03 (273.8) | 72.24 / 88.98 (106.9) | 72.24 / 88.98 (106.9) | 51.27 / 88.00 (106.9) | 69.45 / 88.98 (106.9) |
| FiGSR | 65.70 / 88.39 (360.1) | 68.21 / 88.80 (128.6) | 68.21 / 88.80 (128.6) | 59.17 / 88.16 (128.1) | 67.01 / 88.63 (128.1) |
| GFISRv2 | 63.44 / 86.52 (492.3) | 52.83 / 85.78 (308.9) | 52.83 / 85.78 (308.9) | 49.03 / 85.23 (361.6) | 52.76 / 85.69 (361.6) |
| SPAN 2x | 73.19 / 89.06 (275.6) | 75.86 / 89.17 (103.5) | 75.86 / 89.17 (103.5) | 57.15 / 88.42 (121.0) | 69.78 / 89.00 (121.0) |
| ESRGAN 2x-1300 | 67.16 / 90.08 (311.8) | 70.37 / 90.10 (177.8) | 70.37 / 90.10 (177.8) | 49.91 / 87.73 (169.8) | 64.25 / 89.91 (169.8) |
| ESRGAN 2x-2048 | 68.02 / 88.98 (311.8) | 71.38 / 89.05 (177.8) | 71.38 / 89.05 (177.8) | 48.97 / 85.58 (169.8) | 64.89 / 88.75 (169.8) |
| ESRGAN 4x-1300 | 59.56 / 87.14 (365.8) | 60.01 / 87.19 (357.9) | 60.01 / 87.19 (357.9) | 44.34 / 82.27 (340.8) | 57.52 / 87.02 (340.8) |
| DAT2 4x | 68.87 / 87.43 (422.0) | 74.39 / 87.44 (417.2) | 74.39 / 87.44 (417.2) | 57.01 / 87.15 (436.5) | 72.87 / 87.43 (436.5) |
| FDAT-M 2x | 71.27 / 89.04 (310.1) | 73.59 / 89.09 (130.0) | 73.59 / 89.09 (130.0) | 60.17 / 88.64 (120.2) | 71.59 / 89.04 (120.2) |
| FDAT-M 4x | 68.34 / 87.40 (472.1) | 63.69 / 87.29 (295.1) | 63.69 / 87.29 (295.1)‡ | 56.07 / 86.79 (261.3) | 67.02 / 87.44 (261.3) |
| FDAT-XL 4x | 68.58 / 86.28 (604.2) | 70.02 / 86.46 (443.4) | 70.02 / 86.46 (443.3) | 56.55 / 86.00 (393.6) | 69.15 / 86.38 (393.6) |

## Notes and findings

- **RADV `vk-coop-acc16` corruption is avoided without dropping the
  cooperative-matrix path.** RADV reports FP16-accumulating cooperative matrices
  for gfx12, but `FULL_HALF_ACCUMULATION` kernels produced severely corrupted
  outputs (negative SSIMULACRA2 scores and PSNR 1-48 dB on several families).
  The Vulkan session now disables `coopmat_fp16_accumulation` on RADV and keeps
  FP32 accumulation; `vk-coop-acc16` therefore matches `vk-coop-acc32` on RADV.
  This is not a performance loss on the old rows where `vk-coop-acc32` was
  already faster than `vk-coop-acc16`; on the new four families it gives up the
  small acc16 edge (up to about 13% on FDAT-XL) but still keeps the fast
  cooperative-matrix kernels.
- **The `cooperative_matrix=0` portable path is valid again on RADV.** The
  shared `common/upscale_ops.comp` CONCAT loop used dynamic push-constant vector
  indexing with a post-increment, which RADV miscompiled and corrupted SPAN and
  ESRGAN outputs in every precision. Replacing it with explicit slot selection
  fixes `vk-nocm-acc32` and `vk-nocm-acc16` for both families (all 11 families
  now produce valid portable results). The portable path is still slower and
  lower-precision than `vk-coop-acc32` (see the tables), and on DAT2/FDAT and
  SPAN/ESRGAN it is roughly 2.6-4.2x slower; it is a fallback, not the fast
  reference.
- **Quality:** `vk-coop-acc16` and `vk-coop-acc32` match on RADV and exceed or
  match HIP PSNR on most rows, with SSIMULACRA2 means within 0.74 points of HIP
  everywhere (largest gap GFISRv2 86.52 HIP vs 85.78 Vulkan). HIP PSNR is
  higher on GateRV3 IDC (71.82 vs 71.75), SMoSR (72.96 vs 72.24), GFISRv2
  (63.44 vs 52.83) and FDAT-M 4x (68.34 vs 63.69). `‡` On FDAT-M 4x,
  `vk-coop-acc32`'s `image_004.jpg` page measured 58.62 dB vs 64.17 dB for
  `vk-nocm-acc32` and 65.92 dB for HIP; the other three pages were 69.0-70.2 dB.
- **Latency:** HIP is faster on 17 of the 18 rows, while GateRV3 IDC is about
  2% slower on synchronized batch-1 tile latency (see retest above; HIP is
  ~30% faster there on batch-16 throughput). All ten older rows are HIP-faster,
  as are SPAN, all three ESRGAN presets, DAT2 4x, FDAT-M 2x, FDAT-M 4x and
  FDAT-XL 4x. The HIP
  Pass 6 inline epilogues improved DAT2 4x from 139.94 to 119.26 ms/tile
  (-14.8%) and FDAT-M 2x/M 4x/XL from 12.73/61.37/278.62 to
  10.69/54.34/243.82 ms. Pass 7 fused FDAT's hidden depthwise into window `fc2`
  and grouped all heads per workgroup for spatial attention/channel apply:
  FDAT-M 4x **54.34 -> 42.39 ms/tile** (-22.0%, now faster than Vulkan's
  44.25/43.62 ms), FDAT-XL 4x **243.82 -> 197.84 ms/tile** (-18.9%, now faster
  than Vulkan's 208.26/208.55 ms). Mixed FDAT p7 is 49.15 ms (M4x) and
  224.21 ms (XL).
- **GateRV3 IDC retest:** five fresh official `benchmark_hip.py` runs in
  alternating order (correct IDC checkpoint digest `6856db3d…`; the archived
  `vulkan-coop-acc32` report's digest metadata points at the default
  checkpoint although its inference used `output/hip/idc.ummodel`) measured
  HIP **2.504 ms/tile** (range 2.497-2.509, **10.55 MPx/s** batch-16) vs
  `vk-coop-acc16` 2.455 ms mean (2.437-2.472) and `vk-coop-acc32` 2.469 ms
  median (2.453-2.482, one 2.845 ms thermal outlier). The ~1.8% batch-1
  latency gap is reproducible, but HIP remains ~30% faster on batch-16
  throughput. Scaling from batch 1 to batch 16 shows the fixed per-call
  dispatch/sync overhead is ~0.99 ms on HIP vs ~0.49 ms on Vulkan; warmed
  profiles show HIP's ~202 kernels sum ~2.06 ms while Vulkan's 212 timestamped
  dispatches span ~2.28 ms. IDC's tiny 32-channel model makes that per-dispatch
  overhead dominate one synchronized tile, whereas batching amortizes it and
  HIP's convolution kernels are faster.
- **VRAM:** comparing HIP with `vk-coop-acc32`, HIP peak device VRAM is higher
  on every row. Examples: GateRV3 original 454.5 vs 286.9 MiB, SPAN 275.6 vs
  103.5, ESRGAN 2x-1300 311.8 vs 177.8, DAT2 422.0 vs 417.2 (small gap),
  FDAT-M 4x 472.1 vs 295.1, FDAT-XL 604.2 vs 443.3, MoSR-L 507.9 vs 378.7 and
  GFISRv2 492.3 vs 308.9 (the older rows retain the same unfused-arena gap).
- **Overall #5 gfx10 no-matmul:** the scalar fallback beats the required
  `vk-nocm-acc32` target on all 10 older rows and the beta `vk-nocm-acc16`
  target on 9/10 (only MoSR-L 270.5 vs 260.25 ms). See
  [gfx10-scalar.md](gfx10-scalar.md).
