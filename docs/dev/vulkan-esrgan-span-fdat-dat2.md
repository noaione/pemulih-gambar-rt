# Vulkan port of ESRGAN, SPAN, FDAT and DAT2

Status (2026-12-17): all four families run on Vulkan in `fp32`, `mixed` and `fp16`. The target was at most
20-30% slower than native CUDA. Whole pages are -2% to +22%. One number misses it: the mean latency of
isolated SPAN tiles in `fp16` is +35% (median +29%), see [limits](#limits).

Measured on an RTX 3050 Laptop (4 GB) in the original pass; see the AMD RADV validation section at the bottom for the first RX 9060 XT results. No Intel or MoltenVK device has run these kernels.

## Workload

Batch 1, 256 px tiles, even tiling, centered overlap of 32 px (48 px for `4x-1300`). Modes are compared at equal
accumulation: CUDA `fp16` against Vulkan `fp16` with `fp16_accumulation=1`, and `mixed` against `mixed`.
Vulkan `fp16` without that option accumulates in FP32, like `mixed`.

## Whole pages

`run_tiled`, total seconds for all pages of the preset in three interleaved runs. Run 1 also saved images and
scores. VRAM is the highest rise over the background before session setup, from device-wide samples in runs 2-3,
so other programs add noise.

| Preset | Backend | Runs (s) | Median (s) | VRAM (MiB) |
| --- | --- | --- | ---: | ---: |
| span-2x | CUDA fp16 | 1.089 / 0.989 / 0.993 | 0.993 | 36 |
| span-2x | Vulkan fp16 | 1.338 / 1.192 / 1.213 | 1.213 (+22%) | 145 |
| span-2x | CUDA mixed | 1.539 / 1.425 / 1.403 | 1.425 | 38 |
| span-2x | Vulkan mixed | 1.607 / 1.485 / 1.473 | 1.485 (+4%) | 148 |
| 2x-1300 | CUDA fp16 | 2.658 / 2.449 / 2.418 | 2.449 | 52 |
| 2x-1300 | Vulkan fp16 | 2.628 / 2.581 / 2.556 | 2.581 (+5%) | 160 |
| 2x-1300 | CUDA mixed | 3.647 / 3.400 / 3.520 | 3.520 | 57 |
| 2x-1300 | Vulkan mixed | 3.774 / 3.475 / 3.882 | 3.774 (+7%) | 160 |
| 2x-2048 | CUDA fp16 | 2.349 / 2.361 / 2.516 | 2.361 | 52 |
| 2x-2048 | Vulkan fp16 | 2.472 / 2.510 / 2.677 | 2.510 (+6%) | 198 |
| 2x-2048 | CUDA mixed | 3.277 / 3.351 / 3.506 | 3.351 | 56 |
| 2x-2048 | Vulkan mixed | 3.371 / 3.441 / 3.580 | 3.441 (+3%) | 198 |
| 4x-1300 | CUDA fp16 | 10.908 / 11.081 / 12.111 | 11.081 | 82 |
| 4x-1300 | Vulkan fp16 | 12.176 / 13.461 / 13.281 | 13.281 (+20%) | 552 |
| 4x-1300 | CUDA mixed | 16.330 / 16.262 / 17.140 | 16.330 | 97 |
| 4x-1300 | Vulkan mixed | 16.981 / 18.568 / 18.245 | 18.245 (+12%) | 546 |
| fdat-m-2x | CUDA fp16 | 6.294 / 5.628 / 5.909 | 5.909 | 42 |
| fdat-m-2x | Vulkan fp16 | 7.079 / 6.037 / 6.286 | 6.286 (+6%) | 164 |
| fdat-m-2x | CUDA mixed | 7.094 / 6.674 / 6.953 | 6.953 | 50 |
| fdat-m-2x | Vulkan mixed | 7.229 / 6.948 / 7.272 | 7.229 (+4%) | 178 |
| fdat-m-4x | CUDA fp16 | 8.091 / 7.341 / 7.781 | 7.781 | 98 |
| fdat-m-4x | Vulkan fp16 | 8.079 / 7.806 / 8.159 | 8.079 (+4%) | 309 |
| fdat-m-4x | CUDA mixed | 9.234 / 9.020 / 9.195 | 9.195 | 250 |
| fdat-m-4x | Vulkan mixed | 8.608 / 9.868 / 9.013 | 9.013 (-2%) | 364 |
| fdat-xl-4x | CUDA fp16 | 37.792 / 41.173 / 36.641 | 37.792 | 274 |
| fdat-xl-4x | Vulkan fp16 | 42.887 / 44.211 / 41.681 | 42.887 (+13%) | 445 |
| fdat-xl-4x | CUDA mixed | 47.562 / 45.084 / 49.509 | 47.562 | 362 |
| fdat-xl-4x | Vulkan mixed | 51.032 / 48.786 / 54.042 | 51.032 (+7%) | 526 |
| dat2-4x | CUDA fp16 | 23.104 / 22.710 / 24.904 | 23.104 | 158 |
| dat2-4x | Vulkan fp16 | 25.765 / 24.639 / 29.175 | 25.765 (+12%) | 476 |
| dat2-4x | CUDA mixed | 26.898 / 28.284 / 30.349 | 28.284 | 207 |
| dat2-4x | Vulkan mixed | 27.711 / 29.149 / 29.549 | 29.149 (+3%) | 510 |

For the SPAN, FDAT and DAT2 presets, run 1 was made later than runs 2-3, because the first attempt had no
reference images to score against.

## Individual tiles

Every tile timed on its own in a synchronized batch-1 host call, plus the throughput of the batch-1 page run.

| Preset | Backend | Median tile latency (ms) | Mean tile latency (ms) | Throughput (input MPx/s) |
| --- | --- | ---: | ---: | ---: |
| span-2x | CUDA fp16 | 4.23 | 4.34 | 10.97 |
| span-2x | Vulkan fp16 | 5.47 (+29%) | 5.84 (+35%) | 8.15 |
| span-2x | CUDA mixed | 6.51 | 6.71 | 7.10 |
| span-2x | Vulkan mixed | 6.04 (-7%) | 6.35 (-5%) | 7.50 |
| 2x-1300 | CUDA fp16 | 33.53 | 34.10 | 1.48 |
| 2x-1300 | Vulkan fp16 | 35.68 (+6%) | 36.78 (+8%) | 1.38 |
| 2x-1300 | CUDA mixed | 48.02 | 49.95 | 1.01 |
| 2x-1300 | Vulkan mixed | 50.05 (+4%) | 52.45 (+5%) | 0.97 |
| 2x-2048 | CUDA fp16 | 36.05 | 36.33 | 1.26 |
| 2x-2048 | Vulkan fp16 | 38.71 (+7%) | 39.78 (+9%) | 1.15 |
| 2x-2048 | CUDA mixed | 52.09 | 52.38 | 0.87 |
| 2x-2048 | Vulkan mixed | 52.84 (+1%) | 53.52 (+2%) | 0.86 |
| 4x-1300 | CUDA fp16 | 103.50 | 104.19 | 0.33 |
| 4x-1300 | Vulkan fp16 | 120.17 (+16%) | 122.59 (+18%) | 0.28 |
| 4x-1300 | CUDA mixed | 158.18 | 160.22 | 0.22 |
| 4x-1300 | Vulkan mixed | 170.61 (+8%) | 172.79 (+8%) | 0.20 |
| fdat-m-2x | CUDA fp16 | 22.13 | 22.07 | 2.16 |
| fdat-m-2x | Vulkan fp16 | 24.17 (+9%) | 24.69 (+12%) | 1.93 |
| fdat-m-2x | CUDA mixed | 25.71 | 26.20 | 1.82 |
| fdat-m-2x | Vulkan mixed | 26.14 (+2%) | 26.33 (+1%) | 1.81 |
| fdat-m-4x | CUDA fp16 | 83.06 | 84.27 | 0.60 |
| fdat-m-4x | Vulkan fp16 | 83.45 (+0%) | 86.65 (+3%) | 0.58 |
| fdat-m-4x | CUDA mixed | 96.58 | 97.97 | 0.52 |
| fdat-m-4x | Vulkan mixed | 90.35 (-6%) | 91.43 (-7%) | 0.55 |
| fdat-xl-4x | CUDA fp16 | 389.41 | 380.35 | 0.13 |
| fdat-xl-4x | Vulkan fp16 | 432.04 (+11%) | 436.12 (+15%) | 0.12 |
| fdat-xl-4x | CUDA mixed | 486.01 | 490.03 | 0.10 |
| fdat-xl-4x | Vulkan mixed | 539.58 (+11%) | 548.23 (+12%) | 0.09 |
| dat2-4x | CUDA fp16 | 233.04 | 233.27 | 0.22 |
| dat2-4x | Vulkan fp16 | 252.37 (+8%) | 252.87 (+8%) | 0.20 |
| dat2-4x | CUDA mixed | 281.02 | 281.68 | 0.18 |
| dat2-4x | Vulkan mixed | 287.87 (+2%) | 288.85 (+3%) | 0.18 |

## Fidelity

Against the Torch FP32 output, per image. PSNR uses the raw floats with peak 1; SSIMULACRA2 compares PNGs of the
`run_tiled` pages.

| Preset | Backend | PSNR (dB) | SSIMULACRA2 |
| --- | --- | --- | --- |
| span-2x | CUDA fp16 | 69.97 / 70.70 / 68.30 | 87.86 / 89.38 / 89.82 |
| span-2x | Vulkan fp16 | 70.90 / 71.75 / 69.19 | 88.05 / 89.49 / 89.97 |
| span-2x | CUDA mixed | 75.80 / 75.87 / 75.66 | 88.03 / 89.47 / 89.95 |
| span-2x | Vulkan mixed | 75.80 / 75.88 / 75.66 | 88.10 / 89.43 / 89.95 |
| 2x-1300 | CUDA fp16 | 61.09 / 57.17 / 57.31 | 90.37 / 89.52 / 89.54 |
| 2x-1300 | Vulkan fp16 | 70.06 / 61.14 / 64.26 | 90.56 / 89.61 / 89.58 |
| 2x-1300 | CUDA mixed | 74.40 / 67.04 / 69.29 | 90.59 / 89.99 / 89.76 |
| 2x-1300 | Vulkan mixed | 76.20 / 68.04 / 70.25 | 90.69 / 89.97 / 89.86 |
| 2x-2048 | CUDA fp16 | 60.78 | 88.40 |
| 2x-2048 | Vulkan fp16 | 65.00 | 88.76 |
| 2x-2048 | CUDA mixed | 70.31 | 88.87 |
| 2x-2048 | Vulkan mixed | 71.35 | 89.00 |
| 4x-1300 | CUDA fp16 | 57.90 / 49.62 / 53.31 | 87.27 / 85.22 / 86.23 |
| 4x-1300 | Vulkan fp16 | 60.73 / 51.28 / 55.62 | 87.28 / 85.93 / 86.69 |
| 4x-1300 | CUDA mixed | 65.92 / 56.68 / 59.57 | 87.76 / 86.69 / 86.82 |
| 4x-1300 | Vulkan mixed | 66.75 / 57.46 / 60.08 | 87.67 / 86.69 / 87.11 |
| fdat-m-2x | CUDA fp16 | 68.39 / 69.86 / 68.20 | 87.73 / 89.29 / 89.81 |
| fdat-m-2x | Vulkan fp16 | 73.09 / 74.15 / 72.45 | 87.90 / 89.33 / 89.94 |
| fdat-m-2x | CUDA mixed | 74.30 / 75.06 / 74.55 | 87.97 / 89.42 / 90.03 |
| fdat-m-2x | Vulkan mixed | 74.25 / 74.78 / 73.59 | 87.96 / 89.35 / 90.00 |
| fdat-m-4x | CUDA fp16 | 67.28 / 67.62 / 63.76 / 67.83 | 87.72 / 89.02 / 86.12 / 86.65 |
| fdat-m-4x | Vulkan fp16 | 70.05 / 70.03 / 64.78 / 70.61 | 87.67 / 88.96 / 86.02 / 86.72 |
| fdat-m-4x | CUDA mixed | 72.94 / 73.81 / 67.47 / 72.20 | 87.72 / 89.06 / 86.23 / 86.72 |
| fdat-m-4x | Vulkan mixed | 71.08 / 70.82 / 66.65 / 71.28 | 87.73 / 89.09 / 86.11 / 86.77 |
| fdat-xl-4x | CUDA fp16 | 66.17 / 67.25 / 65.07 / 66.18 | 86.75 / 87.04 / 86.02 / 85.78 |
| fdat-xl-4x | Vulkan fp16 | 68.30 / 68.20 / 67.04 / 68.37 | 86.94 / 86.79 / 86.27 / 85.82 |
| fdat-xl-4x | CUDA mixed | 72.80 / 73.46 / 71.49 / 71.88 | 87.00 / 87.08 / 86.33 / 86.04 |
| fdat-xl-4x | Vulkan mixed | 70.51 / 70.26 / 69.74 / 70.69 | 86.93 / 86.83 / 86.16 / 85.83 |
| dat2-4x | CUDA fp16 | 63.19 / 62.58 / 62.74 / 63.32 | 87.58 / 88.90 / 86.45 / 86.13 |
| dat2-4x | Vulkan fp16 | 67.08 / 65.82 / 66.09 / 65.69 | 87.57 / 88.97 / 86.44 / 86.05 |
| dat2-4x | CUDA mixed | 73.27 / 73.19 / 73.30 / 73.91 | 87.75 / 89.08 / 86.55 / 86.40 |
| dat2-4x | Vulkan mixed | 73.94 / 74.48 / 73.23 / 75.72 | 87.86 / 88.99 / 86.57 / 86.52 |

## Limits

- **SPAN tile calls.** The kernels take 3.4 ms of a 4.8 ms call. The rest is transfers and submission. Vulkan
  sessions always exchange FP32 arrays, while CUDA `fp16` exchanges FP16, which is probably most of the gap.
  Polling the fence instead of blocking on it did not help. Pages are not affected.
- **VRAM.** Vulkan needs more than CUDA everywhere, most on 4x ESRGAN (about 550 against 100 MiB). CUDA runs the
  upsampling tail in strips; Vulkan runs it whole.
- **Shared memory.** The fused kernels need 36-48 KiB. Below that, or with `cooperative_matrix=0`, the portable path
  runs: 1219 ms per DAT2 tile in `fp16` instead of 253 ms.
- A 1x1 DAT2 input reaches only 44.5 dB in every mode, `fp32` included.

## What made the kernels fast

- **Registers.** The GPU has 65536 registers per SM. A 384-invocation workgroup must stay at or below 80 registers for two to
  fit on an SM. Above that it is clearly slower, below it loop layout hardly matters.
- **Attention in slices.** Handling 16 queries at a time halved the accumulators of the DAT2 attention kernel
  (151 to 95 registers).
- **Bank conflicts.** Shared token tiles are laid out as `[16-channel plane][token]`.
- **Biases in matrix inputs.** A spare input slot holds 1, so a bias is one more matrix column.
- **Page tiler.** `tiling.comp` now blends in blocks of 16 rows and writes pixels covered by one tile directly, as the
  CUDA tiler does. SPAN pages went from +26% to +21%.

Shared helpers for token models are `shaders/common/token_*.glsl`, `token_ops.comp` and `kernels/vulkan/tokens.rs`.

## Checks

- The Vulkan and CUDA tilers were compared with SPAN `fp32` in 256 combinations of tiling, overlap, batch, tile size and output type: within one
  8-bit level, or 0.001 in float output.
- DAT2 was checked at odd sizes from 9x7 to 100x40 and at batch 2. The validation layer reports nothing.

## Reproducing

```powershell
C:\Python314\python.exe scripts/benchmark_esrgan.py dat2-4x fp32 --output output/vulkan-baselines
# Pages; repeat with another --tag and --timing-only for more runs
C:\Python314\python.exe scripts/benchmark_esrgan.py dat2-4x vulkan-fp16 --gpu-tiled --native-model output/native/illustjanai_dat2_4x.ummodel --native-cache-dir output/cache --output output/vulkan-baselines --kernel-option fp16_accumulation=1 --tag vk1
# Individual tiles and raw PSNR: the same command without --gpu-tiled
```

## AMD RADV validation (2026-12-17, RX 9060 XT gfx1200)

The four new families were benchmarked on RADV Mesa 26.0.8-1ubuntu0.3 in FP16
and compared with HIP FP16; full tables are in [hip-vs-vulkan.md](hip-vs-vulkan.md)
and reports under `output/hip/{span,esrgan,dat2,fdat}-baseline/`.

- `cooperative_matrix=1, fp16_accumulation=0` (`vk-coop-acc32`) is the reliable
  fast mode on RADV. HIP beats it on every SPAN, ESRGAN, DAT2 and FDAT row
  (and on 17 of the 18 overall comparison rows; GateRV3 IDC is effectively
  tied); updated HIP Pass 7 numbers: DAT2 4x HIP 119.26 vs Vulkan 128.59
  ms/tile; FDAT-M 2x 10.69 vs 12.48; FDAT-M 4x **42.39 vs 44.25**; FDAT-XL
  **197.84 vs 208.26**. `coop-acc32` quality matched or exceeded HIP except
  FDAT-M 4x's `image_004.jpg` page (58.62 dB vs 64.17 dB `vk-nocm-acc32` and
  65.92 dB HIP).
- On RADV, `cooperative_matrix=1, fp16_accumulation=1` (`vk-coop-acc16`) keeps
  the cooperative-matrix backend but accumulates in FP32: RADV reported
  FP16-accumulating cooperative matrices, yet the `FULL_HALF_ACCUMULATION`
  kernels produced large numerical errors on gfx12. The session detects RADV
  and sets `coopmat_fp16_accumulation=0`, so `vk-coop-acc16` now matches
  `vk-coop-acc32` instead of corrupting. Other drivers still use the FP16
  cooperative-matrix path.
- The `cooperative_matrix=0` portable path is **valid on RADV** after fixing
  `common/upscale_ops.comp`: its CONCAT loop used dynamic push-constant vector
  indexing with a post-increment, which RADV miscompiled and corrupted all
  SPAN/ESRGAN precisions. Replacing it with explicit slot selection fixes both
  `vk-nocm-acc16` and `vk-nocm-acc32` for SPAN and ESRGAN (and the fp32/mixed
  portable modes); DAT2/FDAT were already valid. The portable path is still
  roughly 2.6-4.2x slower than `vk-coop-acc32` on these four families and lower
  precision with `fp16_accumulation=1`.
- Only FP16 was benchmarked in this AMD pass; the RTX 3050 FP32/mixed numbers
  above remain from the original NVIDIA run. The portable-space fixes were also
  spot-checked in FP32/mixed on RADV.
