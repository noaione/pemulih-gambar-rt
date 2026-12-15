# Vulkan first pass

Use the FAMILIES defaults in scripts/benchmark_architectures.py.

| Family | Batch | Tile | Overlap | Samples |
|---|---:|---:|---:|---|
| GateRV2 smooth | 16 | 128 | 0 | halftone |
| MoESR | 2 | 256 | 0 | mscale |
| GFISRv2 | 2 | 256 | 32 | mscale |
| SMoSR, FiGSR | 1 | 256 | 0 | 2x-test |
| MoSR, L, T | 1 | 512 | 0 | 4x-test |

Reuse native packages, Vulkan device setup and page tiling. Record a scalar
compute sequence per shape with planar float buffers. Compare against eager
FP32 on NVIDIA before considering workgroup tiling, fusion or matrix paths.
Keep GateRV3 and CUDA execution unchanged.

## Running the baseline

Select `backend="vulkan"` on an InferenceSession. The six ports accept
`mixed` or `fp32` and use FP32 NCHW host tensors, activations and arithmetic.
The model package determines weight precision. MoESR dense filters and
legacy SMoSR schema 1 filters are stored in FP16. Explicit FP16 execution
and CUDA kernel options are unsupported. The GateRV3 backend was unchanged in
this pass; it later moved onto the shared NHWC runtime ([GateRV3 Vulkan](gaterv3-vulkan.md)).

Use the same Python environment for both reports. With a release build in
`src/pemulih_gambar`, run the following from the repository root. Substitute the
family and checkpoint from FAMILIES for other models.

```powershell
target/release/pemulih-gambar-cli.exe export models/2x_enhancr_da_smosr_v1.safetensors -o target/smosr.ummodel
C:/Python314/python.exe scripts/benchmark_architectures.py smosr fp32
C:/Python314/python.exe scripts/benchmark_architectures.py smosr vulkan-fp32 --native-model target/smosr.ummodel
```

The benchmark uses an NVIDIA adapter, validates the package digest and
times synchronous host calls. It opens a separate session for individual
tiles when throughput uses a larger batch. Full reports contain per-tile
latency, batch calls, raw PSNR, SSIMULACRA2 and sampled device memory.

## First-batch checks on 2026-12-13

NVIDIA GeForce RTX 3050 Laptop GPU, driver 610.62, Vulkan SDK 1.4.363.1,
Python 3.14, Torch 2.15.0+cu132, Resselt 1.4.1. Used the development
extension with optimized SPIR-V. For every image, extract the first
row-major batch with the table defaults and replicate padding. Compare
against eager CUDA FP32 with TF32 disabled. Time one synchronous Vulkan
host call after prepare, including copies. The first call can include
driver startup. These numbers cover only one batch per image and exclude
page stitching. Throughput counts submitted input tiles.

| Entry | Images | Median seconds per batch | Lowest raw PSNR (dB) | Peak absolute error |
|---|---:|---:|---:|---:|
| smosr | 3 | 0.870 | 128.51 | 6.68e-6 |
| gaterv2 | 2 | 3.884 | 129.44 | 7.69e-6 |
| mosr-t | 4 | 4.163 | 126.50 | 2.28e-5 |
| figsr | 3 | 3.149 | 127.69 | 1.98e-5 |
| gfisrv2 | 3 | 14.135 | 124.08 | 5.39e-5 |
| mosr | 4 | 29.000 | 131.60 | 7.27e-6 |
| mosr-l | 4 | 35.405 | 132.11 | 5.29e-6 |
| moesr | 3 | 39.090 | 84.46 | 2.20e-3 |

| Entry | Image | Batch seconds | Tiles/s | Raw PSNR (dB) |
|---|---|---:|---:|---:|
| smosr | 9798855404661.jpg | 0.870 | 1.150 | 128.51 |
| smosr | 9798855424195.jpg | 0.876 | 1.142 | 129.82 |
| smosr | 9798855444216.jpg | 0.845 | 1.183 | 130.90 |
| gaterv2 | watanare-page-085.jpg | 4.195 | 3.814 | 138.10 |
| gaterv2 | watanare-page-086.jpg | 3.574 | 4.477 | 129.44 |
| mosr-t | image_001.jpg | 4.360 | 0.229 | 129.99 |
| mosr-t | image_002.jpg | 4.196 | 0.238 | 132.39 |
| mosr-t | image_004.jpg | 4.129 | 0.242 | 126.50 |
| mosr-t | image_005.jpg | 4.061 | 0.246 | 127.33 |
| figsr | 9798855404661.jpg | 3.153 | 0.317 | 127.69 |
| figsr | 9798855424195.jpg | 3.149 | 0.318 | 134.54 |
| figsr | 9798855444216.jpg | 3.110 | 0.322 | 134.44 |
| gfisrv2 | lb-page-003.png | 14.948 | 0.134 | 129.25 |
| gfisrv2 | lb-page-004.png | 14.135 | 0.141 | 124.08 |
| gfisrv2 | lb-page-005.png | 13.972 | 0.143 | 126.18 |
| mosr | image_001.jpg | 30.041 | 0.033 | 134.29 |
| mosr | image_002.jpg | 27.895 | 0.036 | 133.88 |
| mosr | image_004.jpg | 27.959 | 0.036 | 131.60 |
| mosr | image_005.jpg | 31.609 | 0.032 | 133.06 |
| mosr-l | image_001.jpg | 36.602 | 0.027 | 135.14 |
| mosr-l | image_002.jpg | 36.420 | 0.027 | 134.44 |
| mosr-l | image_004.jpg | 34.389 | 0.029 | 132.11 |
| mosr-l | image_005.jpg | 29.675 | 0.034 | 133.32 |
| moesr | lb-page-003.png | 39.090 | 0.051 | 88.89 |
| moesr | lb-page-004.png | 40.457 | 0.049 | 84.46 |
| moesr | lb-page-005.png | 36.871 | 0.054 | 87.67 |

Local logs are in `target/vk-batch.log` and `target/vk-gfi-fixed.log`.
The latter supersedes the initial GFISRv2 rows.

## GateRV2 benchmark integration check

Ran `fp32` and `vulkan-fp32` with the smooth package, using the top-left
512×512 region of both halftone images to exercise a complete batch of 16
per image and 32 separate synchronized batch-1 calls. Tile size was 128,
zero overlap, no padding. All 12 stress cases were finite. The lowest
stress PSNR was 78.42 dB on the checkerboard.

| Crop | Batch-16 seconds | Tiles/s | Mean batch-1 ms | Raw PSNR (dB) | SSIMULACRA2 | Peak device MiB |
|---|---:|---:|---:|---:|---:|---:|
| watanare-page-085 | 4.344 | 3.683 | 302.79 | 137.19 | 96.706 | 1587.96 |
| watanare-page-086 | 4.188 | 3.821 | 276.46 | 128.77 | 96.274 | 1587.96 |
| Combined | 8.532 | 3.751 | 289.62 | 131.20 | 96.490 | 1587.96 |

Sampled peak was 225.20 MiB above the 1362.77 MiB setup background.
Reports, renders and individual tile samples are under
`target/vk-check/benchmark/gaterv2/batch-16/{fp32,vulkan-fp32}/`.
Full-page and other-backend comparisons are still pending.

## Verification

All eight packages matched direct Vulkan output exactly on 48×48
single-tile page probes. On a separate 61×48 crop, all six families
produced finite, repeatable, correctly sized outputs with fixed, variable,
even and fewest-even layouts, 32×32 tiles, batch 2 and overlap 8. These
are functional probes only. Logs are in `target/vk-center.log` and
`target/vk-page.log`.

The workspace passed 31 tests, Clippy with warnings denied, Rust formatting,
Ruff and Pyrefly. The CUDA-only inference build passed its two tests.
Check shader formatting from PowerShell with the following commands.

```powershell
$files = (Get-ChildItem crates/pemulih-gambar-vulkan/shaders -Recurse -File -Include *.comp,*.glsl).FullName
clang-format -style=file --dry-run --Werror $files
```

## Implementation and follow-up

Each family owns its Rust graph in `kernels/<family>/vulkan.rs` and
special operations in `shaders/<family>/baseline.comp`. The common
session records secondary commands for direct inference and the existing
page tiler. Tensor storage is reused after the last consumer. The shader
directory has its own clang-format configuration. The Vulkan build runs
glslc and spirv-val on every variant.

The learned Fourier projection produces imaginary DC and Nyquist bins.
The original direct inverse discarded them, giving 52.54–61.80 dB on
GFISRv2. Replacing Torch's inverse with a direct inverse reproduced this
difference. Separate single-tile calls matched batch 2 exactly. Isolated
imaginary-bin probes showed that the reference mixes these values into
opposite real bins for specific widths and row counts. The corrected
inverse follows those measured boundaries. Recheck them on another
cuFFT version or device before assuming identical behavior.

Profile the dense 3×3 convolutions first, especially on MoESR and MoSR.
Try shared-memory tiles and keeping weights in device-local memory.
Measure the separable direct DFT separately before replacing it with an
FFT. Preserve the endpoint tests and compare intermediate Fourier output
when changing the transform.
