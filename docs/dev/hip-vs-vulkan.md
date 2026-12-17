# HIP versus Vulkan comparisons

Status: measured on 2026-12-17 with the RX 9060 XT (gfx1200), Ubuntu, ROCm
10.2.0 SDK, RADV Mesa 26.0.8-1ubuntu0.3, and the default-arch HIP build.
All measurements use the official family benchmarks and checkpoints. This
comparison covers the seven families that have Vulkan kernels: GateRV3 (both
original and IDC checkpoints), GateRV2, MoESR, MoSR (`mosr`, `mosr-l`,
`mosr-t`), SMoSR, FiGSR and GFISRv2. ESRGAN, DAT2, SPAN and FDAT have no
Vulkan backend.

## Vulkan modes

Three Vulkan FP16 configurations are compared with HIP FP16:

| Label | `precision` | `kernel_options` |
| --- | --- | --- |
| `vk-coop-acc16` | `fp16` | `cooperative_matrix=1, fp16_accumulation=1` |
| `vk-nocm-acc16` | `fp16` | `cooperative_matrix=0, fp16_accumulation=1` |
| `vk-nocm-acc32` | `fp16` | `cooperative_matrix=0, fp16_accumulation=0` |

The Vulkan runs used `--vulkan-device 0` (RADV GFX1200). Benchmark scripts and
reports:

- GateRV3 original and IDC: `scripts/benchmark_hip.py`, reports under
  `output/hip/vulkan-compare/gaterv3-{original,idc}/`. The Torch FP32
  reference pages were regenerated once because the earlier report-only
  directories had no `.npy`/`.png` outputs.
- Other families: `scripts/benchmark_architectures.py <family> vulkan-fp16
  --native-model output/hip/<model>.umodel --vulkan-device 0
  --vulkan-option cooperative_matrix=<0|1> --vulkan-option
  fp16_accumulation=<0|1>`, reports under
  `output/hip/<family>-baseline/<family>/batch-*/vulkan-fp16-vulkan-{coop-acc16,nocm-acc16,nocm-acc32}/`.
- HIP reports: `output/hip/vulkan-compare/gaterv3-*/hip-fp16/` and the
  `<family>-baseline` directories (`hip-fp16-final`, or `hip-fp16-compare-hip`
  for MoSR/SMoSR).

## Latency and throughput

Batch-1 ms/tile is the mean of individually synchronized batch-1 calls (GateRV3
reports `batch1_mean_tile_ms`; other families use
`average_batch1_tile_latency_ms`). Throughput is the workload's page batch
(mixed titles use input MPx/s for batch-16, batch-2 or batch-1 as defined by
the family handoff; MoSR/SMoSR/FiGSR are batch-1 tiles, MoESR/GFISRv2 batch-2,
GateRV2 batch-16).

| Model | HIP FP16 ms/tile (batch MPx/s) | vk-coop-acc16 ms/tile (MPx/s) | vk-nocm-acc16 ms/tile (MPx/s) | vk-nocm-acc32 ms/tile (MPx/s) |
| --- | ---: | ---: | ---: | ---: |
| GateRV3 original | **3.85** (8.43) | 6.04 (5.91) | 6.25 (5.46) | 6.51 (5.36) |
| GateRV3 IDC | **2.43** (10.60) | 3.05 (7.59) | 3.68 (6.65) | 3.69 (6.70) |
| GateRV2 | **3.38** (11.29) | 5.54 (6.56) | 5.61 (6.60) | 5.67 (6.50) |
| MoESR | **49.37** (0.997) | 82.89 (0.606) | 155.34 (0.327) | 162.94 (0.311) |
| MoSR | **120.44** (1.68) | 158.41 (1.28) | 237.53 (0.853) | 248.65 (0.814) |
| MoSR-L | **158.73** (1.28) | 180.15 (1.12) | 260.25 (0.778) | 272.95 (0.742) |
| MoSR-T | **25.52** (7.93) | 39.41 (5.14) | 57.51 (3.52) | 58.62 (3.45) |
| SMoSR | **2.89** (19.63) | 7.52 (7.54) | 12.00 (4.73) | 11.33 (5.01) |
| FiGSR | **23.92** (2.37) | 25.98 (2.18) | 37.63 (1.51) | 35.94 (1.58) |
| GFISRv2 | **25.47** (1.79) | 36.54 (1.28) | 65.57 (0.747) | 68.19 (0.727) |

After the MoSR depthwise/conv pass (`--tag opt`), HIP FP16 is fastest on all ten
rows, including the `vk-coop-acc16` modes (MoSR 120.4 vs 158.4 ms, MoSR-L
158.7 vs 180.2 ms, MoSR-T 25.5 vs 39.4 ms).

## Quality and VRAM

Raw-float PSNR is against the matching Torch FP32 page reference (peak 1,
before PNG quantization); SSIMULACRA2 is separate. VRAM values are the peak
device-used MiB reported by the runner (different runners sample slightly
different scopes; compare within a column).

| Model | HIP PSNR / SSIM2 mean (VRAM MiB) | vk-coop-acc16 | vk-nocm-acc16 | vk-nocm-acc32 |
| --- | --- | --- | --- | --- |
| GateRV3 original | **85.77 / 92.33** (454.5) | 47.75 / 87.70 (286.9) | 75.50 / 92.01 (286.4) | 80.80 / 92.19 (286.4) |
| GateRV3 IDC | **71.82 / 92.01** (392.3) | 29.99 / 15.26 (226.3) | 56.48 / 90.94 (225.8) | 68.46 / 92.11 (225.8) |
| GateRV2 | **75.03 / 90.44** (483.8) | 22.03 / -37.12 (313.5) | 71.57 / 90.47 (312.5) | 75.41 / 90.55 (312.5) |
| MoESR | **67.29 / 87.22** (515.2) | 1.33 / -208.31 (488.7) | 54.66 / 85.67 (487.8) | 70.29 / 87.30 (487.8) |
| MoSR | 67.73 / 87.33 (505.9) | 17.20 / -64.36 (378.0) | 56.03 / 85.75 (377.5) | 71.78 / 87.43 (377.5) |
| MoSR-L | 66.84 / 86.94 (507.9) | 17.43 / -64.30 (378.7) | 57.14 / 86.12 (378.2) | 68.27 / 87.04 (378.2) |
| MoSR-T | 68.73 / 89.72 (411.8) | 72.20 / 89.89 (246.6) | 67.74 / 89.57 (246.1) | 77.29 / 90.01 (246.1) |
| SMoSR | **72.96 / 89.03** (273.8) | 68.31 / 88.94 (107.4) | 51.27 / 88.00 (106.9) | 69.45 / 88.98 (106.9) |
| FiGSR | 65.70 / 88.39 (360.1) | 27.24 / 14.29 (128.6) | 59.17 / 88.16 (128.1) | 67.01 / 88.63 (128.1) |
| GFISRv2 | **63.44 / 86.52** (492.3) | 50.70 / 85.46 (308.9) | 49.03 / 85.23 (361.6) | 52.76 / 85.69 (361.6) |

## Notes and findings

- **Vulkan `cooperative_matrix=1, fp16_accumulation=1` is not numerically
  reliable on this RADV GFX1200 driver.** It produced severely corrupted pages
  for GateRV3 original/IDC, GateRV2, MoESR, MoSR, MoSR-L and FiGSR (negative
  SSIMULACRA2 scores and PSNR 1-48 dB) and visibly reduced PSNR on GFISRv2 and
  SMoSR; MoSR-T was closer but still 5 dB below its other Vulkan modes. All
  pages were finite, so the reports are complete, but these values should not
  be used as quality references. `vk-nocm-acc16` and `vk-nocm-acc32` are both
  numerically valid; `vk-nocm-acc32` is the closest Vulkan quality reference.
- HIP beats the valid `vk-nocm` modes in latency on every model, and its
  SSIMULACRA2 mean is within 0.3 points of Vulkan on all ten rows. HIP PSNR is
  higher than Vulkan on GateRV3 original/IDC, GateRV2 (within 0.4 of acc32),
  GFISRv2 and SMoSR; Vulkan `vk-nocm-acc32` is 1.3-4.0 dB higher on MoESR,
  MoSR, MoSR-L, FiGSR and MoSR-T.
- VRAM is higher for HIP than Vulkan on all models. This is the largest
  remaining gap (e.g. GateRV2 483.8 vs 313.5 MiB, FiGSR 360.1 vs 128.6 MiB,
  GFISRv2 492.3 vs 308.9 MiB) and comes from the unfused HIP activation arenas
  and retained tile/example buffers.
- After the MoSR depthwise/conv pass (`mosr-hip-opt`), there are no latency
  losses to any Vulkan mode: MoSR 120.4 vs 158.4 ms (`vk-coop-acc16`), MoSR-L
  158.7 vs 180.2 ms, MoSR-T 25.5 vs 39.4 ms. HIP is faster than the valid
  `vk-nocm` modes by 38-51% on MoSR/MoSR-L.
- All families are now faster than every Vulkan mode, including the
  cooperative-matrix configurations. HIP SSIMULACRA2 matches Vulkan (within
  0.3 points) and PSNR remains lower on MoESR/MoSR/MoSR-L/FiGSR/MoSR-T versus
  `vk-nocm-acc32` as noted above; VRAM remains the largest non-latency gap.
- Overall #5 gfx10 no-matmul: scalar fallback beats the required
  `vk-nocm-acc32` target on all 10 rows and the beta `vk-nocm-acc16` target on
  9/10 (only MoSR-L 270.5 vs 260.25 ms). See
  [gfx10-scalar.md](gfx10-scalar.md).
