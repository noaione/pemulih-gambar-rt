# HIP versus Vulkan comparisons

Status: measured on 2026-12-17 with the RX 9060 XT (gfx1200), Ubuntu, ROCm
10.2.0 SDK, RADV Mesa 26.0.8-1ubuntu0.3, and the default-arch HIP build.
All measurements use the official family benchmarks and checkpoints. This
comparison now covers all 11 families: GateRV3 (original and IDC), GateRV2,
MoESR, MoSR (`mosr`, `mosr-l`, `mosr-t`), SMoSR, FiGSR, GFISRv2, SPAN, ESRGAN
(`2x-1300`, `2x-2048`, `4x-1300`), DAT2 and FDAT (`M 2x`, `M 4x`, `XL 4x`).
The last four families now have Vulkan kernels as well.

## Vulkan modes

Four Vulkan FP16 configurations were compared with HIP FP16:

| Label | `precision` | `kernel_options` |
| --- | --- | --- |
| `vk-coop-acc16` | `fp16` | `cooperative_matrix=1, fp16_accumulation=1` |
| `vk-coop-acc32` | `fp16` | `cooperative_matrix=1, fp16_accumulation=0` |
| `vk-nocm-acc16` | `fp16` | `cooperative_matrix=0, fp16_accumulation=1` |
| `vk-nocm-acc32` | `fp16` | `cooperative_matrix=0, fp16_accumulation=0` |

`vk-coop-acc32` (cooperative matrix with FP32 accumulation) is the reliable
Vulkan FP16 reference on RADV; `vk-coop-acc16` is faster on some rows but the
RADV cooperative-matrix + FP16-accumulation path is not numerically reliable.
`†` marks a value from an unreliable or corrupt configuration; `‡` marks a row
with a caveat noted below.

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
  MoSR/MoSR-L/MoSR-T, or `hip-fp16-compare-hip` for SMoSR and the four new
  families).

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
| GateRV3 original | **3.85 (8.430)** | 6.04 (5.905)† | 4.95 (6.475) | 6.25 (5.459) | 6.51 (5.360) |
| GateRV3 IDC | 2.43 (10.60) | 3.05 (7.592)† | **2.42 (8.104)** | 3.68 (6.649) | 3.69 (6.701) |
| GateRV2 | **3.38 (11.29)** | 5.54 (6.563)† | 4.75 (7.161) | 5.61 (6.595) | 5.67 (6.504) |
| MoESR | **49.37 (0.997)** | 82.89 (0.606)† | 83.00 (0.611) | 155.34 (0.327) | 162.94 (0.311) |
| MoSR | **120.44 (1.681)** | 158.41 (1.278)† | 148.48 (1.364) | 237.53 (0.853) | 248.65 (0.814) |
| MoSR-L | **158.73 (1.276)** | 180.15 (1.124)† | 176.76 (1.146) | 260.25 (0.778) | 272.95 (0.742) |
| MoSR-T | **25.52 (7.934)** | 39.41 (5.139)† | 37.80 (5.358) | 57.51 (3.521) | 58.62 (3.454) |
| SMoSR | **2.89 (19.63)** | 7.52 (7.544)† | 7.36 (7.703) | 12.00 (4.725) | 11.33 (5.006) |
| FiGSR | **23.92 (2.370)** | 25.98 (2.183)† | 25.50 (2.224) | 37.63 (1.507) | 35.94 (1.578) |
| GFISRv2 | **25.47 (1.792)** | 36.54 (1.276)† | 34.47 (1.172) | 65.57 (0.747) | 68.19 (0.727) |
| SPAN 2x | **2.31 (20.60)** | 4.46 (10.68)† | 4.22 (11.29) | 12.46 (3.825)† | 15.71 (3.033)† |
| ESRGAN 2x-1300 | **19.57 (2.586)** | 25.48 (1.987)† | 26.06 (1.943) | 69.25 (0.731)† | 74.36 (0.681)† |
| ESRGAN 2x-2048 | **17.16 (2.670)** | 25.42 (1.802)† | 26.49 (1.729) | 68.65 (0.667)† | 70.67 (0.648)† |
| ESRGAN 4x-1300 | **55.71 (0.623)** | 69.59 (0.499)† | 68.76 (0.505) | 240.66 (0.144)† | 229.43 (0.151)† |
| DAT2 4x | 139.94 (0.362) | 119.78 (0.423)† | **128.59 (0.394)** | 484.04 (0.105) | 493.93 (0.102) |
| FDAT-M 2x | 12.73 (3.744) | 11.98 (3.979)† | **12.48 (3.819)** | 45.19 (1.055) | 45.56 (1.046) |
| FDAT-M 4x | 61.37 (0.825) | 41.15 (1.230)† | **44.25 (1.144)** | 184.98 (0.274) | 185.73 (0.273) |
| FDAT-XL 4x | 278.62 (0.182) | 180.86 (0.280)† | **208.26 (0.243)** | 806.15 (0.063) | 822.90 (0.062) |

## Quality and VRAM

Raw-float PSNR is against the matching Torch FP32 page reference (peak 1,
before PNG quantization); SSIMULACRA2 is separate. VRAM values are the peak
device-used MiB reported by the runner (different runners sample slightly
different scopes; compare within a column).

| Model | HIP PSNR / SSIM2 mean (VRAM MiB) | vk-coop-acc16 | vk-coop-acc32 | vk-nocm-acc16 | vk-nocm-acc32 |
| --- | --- | --- | --- | --- | --- |
| GateRV3 original | 85.77 / 92.33 (454.5) | 47.75 / 87.70 (286.9)† | 85.79 / 92.33 (286.9) | 75.50 / 92.01 (286.4) | 80.80 / 92.19 (286.4) |
| GateRV3 IDC | 71.82 / 92.01 (392.3) | 29.99 / 15.26 (226.3)† | 71.75 / 92.07 (226.3) | 56.48 / 90.94 (225.8) | 68.46 / 92.11 (225.8) |
| GateRV2 | 75.03 / 90.44 (483.8) | 22.03 / -37.12 (313.5)† | 77.92 / 90.67 (313.6) | 71.57 / 90.47 (312.5) | 75.41 / 90.55 (312.5) |
| MoESR | 67.29 / 87.22 (515.2) | 1.33 / -208.31 (488.7)† | 70.86 / 87.36 (488.8) | 54.66 / 85.67 (487.8) | 70.29 / 87.30 (487.8) |
| MoSR | 67.73 / 87.33 (505.9) | 17.20 / -64.36 (378.0)† | 72.66 / 87.39 (378.0) | 56.03 / 85.75 (377.5) | 71.78 / 87.43 (377.5) |
| MoSR-L | 66.84 / 86.94 (507.9) | 17.43 / -64.30 (378.7)† | 69.51 / 87.15 (378.7) | 57.14 / 86.12 (378.2) | 68.27 / 87.04 (378.2) |
| MoSR-T | 68.73 / 89.72 (411.8) | 72.20 / 89.89 (246.6)† | 80.12 / 90.05 (246.6) | 67.74 / 89.57 (246.1) | 77.29 / 90.01 (246.1) |
| SMoSR | 72.96 / 89.03 (273.8) | 68.31 / 88.94 (107.4)† | 72.24 / 88.98 (106.9) | 51.27 / 88.00 (106.9) | 69.45 / 88.98 (106.9) |
| FiGSR | 65.70 / 88.39 (360.1) | 27.24 / 14.29 (128.6)† | 68.21 / 88.80 (128.6) | 59.17 / 88.16 (128.1) | 67.01 / 88.63 (128.1) |
| GFISRv2 | 63.44 / 86.52 (492.3) | 50.70 / 85.46 (308.9)† | 52.83 / 85.78 (308.9) | 49.03 / 85.23 (361.6) | 52.76 / 85.69 (361.6) |
| SPAN 2x | 73.19 / 89.06 (275.6) | 69.23 / 89.04 (103.5)† | 75.86 / 89.17 (103.5) | corrupt† | corrupt† |
| ESRGAN 2x-1300 | 67.16 / 90.08 (311.8) | 61.41 / 89.85 (177.8)† | 70.37 / 90.10 (177.8) | corrupt† | corrupt† |
| ESRGAN 2x-2048 | 68.02 / 88.98 (311.8) | 62.53 / 88.59 (177.8)† | 71.38 / 89.05 (177.8) | corrupt† | corrupt† |
| ESRGAN 4x-1300 | 59.56 / 87.14 (365.8) | 52.02 / 85.97 (357.9)† | 60.01 / 87.19 (357.9) | corrupt† | corrupt† |
| DAT2 4x | 68.88 / 87.40 (422.0) | 63.09 / 87.22 (297.2)† | 74.39 / 87.44 (417.2) | 57.01 / 87.15 (436.5) | 72.87 / 87.43 (436.5) |
| FDAT-M 2x | 71.28 / 88.95 (310.1) | 70.65 / 89.01 (114.0)† | 73.59 / 89.09 (130.0) | 60.17 / 88.64 (120.2) | 71.59 / 89.04 (120.2) |
| FDAT-M 4x | 68.36 / 87.38 (472.2) | 57.81 / 86.97 (231.1)† | 63.69 / 87.29 (295.1)‡ | 56.07 / 86.79 (261.3) | 67.02 / 87.44 (261.3) |
| FDAT-XL 4x | 68.61 / 86.37 (604.3) | 54.82 / 85.86 (347.4)† | 70.02 / 86.46 (443.3) | 56.55 / 86.00 (393.6) | 69.15 / 86.38 (393.6) |

## Notes and findings

- **RADV `vk-coop-acc16` is not numerically reliable.** It produced severely
  corrupted pages on GateRV3 original/IDC, GateRV2, MoESR, MoSR, MoSR-L and
  FiGSR (negative SSIMULACRA2 scores and PSNR 1-48 dB), visibly reduced PSNR on
  GFISRv2, SMoSR and MoSR-T, and large errors on the new families as well (for
  example ESRGAN 2x-1300 61.41 / 89.85 vs `vk-coop-acc32` 70.37 / 90.10,
  ESRGAN 4x-1300 52.02 / 85.97 vs 60.01 / 87.19, DAT2 63.09 / 87.22 vs
  74.39 / 87.44, and FDAT-XL 54.82 / 85.86 vs 70.02 / 86.46). Most reports
  still completed with finite pages, so these values should not be used as
  quality references.
- **`vk-coop-acc32` is the reliable fast Vulkan mode on RADV.** It matches or
  exceeds HIP PSNR on most rows, with SSIMULACRA2 means within 0.74 points of
  HIP everywhere (largest gap GFISRv2 86.52 HIP vs 85.78 Vulkan). HIP PSNR is
  higher on GateRV3 IDC (71.82 vs 71.75), SMoSR (72.96 vs 72.24), GFISRv2
  (63.44 vs 52.83) and FDAT-M 4x (68.36 vs 63.69). `‡` On FDAT-M 4x,
  `vk-coop-acc32`'s `image_004.jpg` page measured 58.62 dB vs 64.17 dB for
  `vk-nocm-acc32` and 65.97 dB for HIP; the other three pages were 69.0-70.2 dB.
- **The portable (`cooperative_matrix=0`) path is corrupt on RADV for SPAN and
  ESRGAN.** Both `vk-nocm-acc16` and `vk-nocm-acc32` fail there: SPAN measured
  PSNR 9.45 dB / SSIMULACRA2 -77.9, while ESRGAN measured roughly -32 to
  -36 dB and -500 to -793 SSIMULACRA2, with non-finite pages in some presets
  (for example ESRGAN 2x-2048 was non-finite in both modes). The same portable
  path is valid on the older families and on DAT2/FDAT, but on DAT2/FDAT it is
  3.6-4.2x slower than `vk-coop-acc32`. This looks like a fallback bug and
  should be fixed before relying on `cooperative_matrix=0` for SPAN/ESRGAN on
  AMD.
- **Latency:** HIP is faster on 13 of the 18 rows, and effectively tied on
  GateRV3 IDC (2.43 vs 2.42 ms). `vk-coop-acc32` wins GateRV3 IDC (-0.4%),
  DAT2 4x (128.59 vs 139.94 ms, -8.1%), FDAT-M 2x (12.48 vs 12.73 ms, -2.0%),
  FDAT-M 4x (44.25 vs 61.37 ms, -27.9%) and FDAT-XL 4x (208.26 vs 278.62 ms,
  -25.3%). SPAN is still HIP-faster (2.31 vs 4.22 ms, +83% for Vulkan), as are
  all three ESRGAN presets (19.57 vs 26.06, 17.16 vs 26.49, 55.71 vs 68.76 ms),
  and HIP is faster on all ten older rows.
- **VRAM:** comparing HIP with `vk-coop-acc32`, HIP peak device VRAM is higher
  on every row. Examples: GateRV3 original 454.5 vs 286.9 MiB, SPAN 275.6 vs
  103.5, ESRGAN 2x-1300 311.8 vs 177.8, DAT2 422.0 vs 417.2 (small gap),
  FDAT-M 4x 472.2 vs 295.1, FDAT-XL 604.3 vs 443.3, MoSR-L 507.9 vs 378.7 and
  GFISRv2 492.3 vs 308.9 (the older rows retain the same unfused-arena gap).
- **Overall #5 gfx10 no-matmul:** the scalar fallback beats the required
  `vk-nocm-acc32` target on all 10 older rows and the beta `vk-nocm-acc16`
  target on 9/10 (only MoSR-L 270.5 vs 260.25 ms). See
  [gfx10-scalar.md](gfx10-scalar.md).
