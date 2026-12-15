# GateRV3 Apple M4 benchmark (2026-12-12)

## Workload and environment

Mac mini Apple M4 (10-core GPU), 16 GB unified memory, macOS 27.2.1,
Python 3.13.3, PyTorch 2.15.0, ONNX 1.23.2, ONNX Runtime 1.31.1,
ORT WebGPU plugin 0.5.0, NumPy 2.3.2 and Pillow 12.1.1. Vulkan SDK
1.4.363.1 supplies MoltenVK 1.4.2 and KosmicKrisp vulkan-sdk-1.4.363.
The macOS `/opt/homebrew/bin/ssimulacra2` executable supplied perceptual scores
(SHA-256 `fee4539e1e3492781d1eaab09979da3b8bafd55aa816e453fccc71f3faec19a5`).

Checkpoint: `models/1x_umzi_digital_decompress_gaterv3_1.pth`, SHA-256
`3e2c315094669301fdf0860276cd15e43dce91ee5f9851534d83fd340d30fd91`.
Resselt recognizes and executes GateRV3, scale 1; the benchmark reference
loader preserves the checkpoint's spatial attention and evaluates in FP32.
All three `samples/input` JPEGs were used, 528 tiles in total. RGB tiles are
128×128, overlap 0, batch 16, with the last batch repeated to fill it and
partial image edges replicated. The GPU tiler receives a host-replicate-padded
page, then the result is cropped; the host padding is outside its timed region.
An all-tile assertion confirmed GPU and host inputs match, including edges.

This Mac has no CUDA: eager Torch MPS FP32 is the local reference, not the
historical CUDA FP32 reference. FP32 reference and all candidate comparisons
use the same 3 outputs. Raw PSNR uses unclamped float output and peak 1;
SSIMULACRA2 compares separately rendered PNGs. They are different metrics.
A single warmup call per shape precedes timing. Batch-16 timing is the sum
of synchronized CPU-input to CPU-output calls for each image; GPU-tiler timing
includes GPU tiling, while host tile assembly/stitching is excluded. The
individual tile latency is the mean of 528 independently synchronized batch-1
calls, not batch time divided by tiles. Loading, export, compilation, metrics,
and PNG encoding are excluded. The GPU runs are sequential single runs, not
statistical medians over repeated benchmark passes.

## Summary

| Runner | Batch-16 total (s) | Median image time (s) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Median image tile mean (ms) | Raw PSNR (dB) | Mean SSIMULACRA2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Torch MPS FP32 reference | 15.735 | 5.239 | 0.535 | 43.77 | 43.59 | reference | — |
| TorchInductor MPS FP16 | 9.719 | 3.242 | 0.867 | 31.16 | 30.79 | 72.40 | 91.96 |
| ORT WebGPU FP16 | 11.739 | 3.902 | 0.718 | 28.55 | 28.54 | 68.54 | 91.86 |
| ORT CoreML FP32 CPUAndGPU | 15.042 | 4.893 | 0.560 | 94.26 | 98.69 | 156.82 | 96.63 |
| ORT CoreML FP16 CPUAndGPU | 10.933 | 3.561 | 0.770 | 48.57 | 47.77 | 69.47 | 91.83 |
| MoltenVK FP16 host tiler | 5.607 | 1.868 | 1.502 | 18.41 | 18.34 | 80.81 | 92.19 |
| MoltenVK FP16 GPU tiler | 5.821 | 1.922 | 1.447 | 18.68 | 18.56 | 80.81 | 92.19 |
| KosmicKrisp FP16 host tiler | 5.795 | 1.932 | 1.454 | 15.54 | 15.54 | 80.81 | 92.26 |
| KosmicKrisp FP16 GPU tiler | 5.904 | 1.970 | 1.427 | 15.72 | 15.72 | 80.81 | 92.26 |

`CPUAndGPU` is used for both CoreML precisions. It avoids the FP16 error on these pages,
but this is a workaround, not proof of a general CoreML fix. The earlier
`ALL` FP16 run scored 27.34 dB and 39.83 mean SSIMULACRA2 across the three
pages. A separate first tile probe measured 27.87 dB with `ALL`, 77.06 dB with `CPUAndGPU`, and
76.01 dB with `CPUOnly`. `ALL` permits the Neural Engine; the experiment
does not identify which CoreML operator or hardware unit caused the error.
CoreML MLProgram assignment included 1,397 CoreML and 72 CPU nodes for FP32,
and 1,697 CoreML and 72 CPU nodes for FP16; disabling runtime fallback does
not remove the deliberately allowed CPU graph partitions. WebGPU's two shapes
were verified fully assigned to WebGPU (1,591 nodes); its fallback was disabled.
The initial attempt explicitly set Dawn `Metal`, which this plugin rejects;
omitting the setting uses its macOS default. TorchInductor used `fullgraph=True`
and successfully ran both fixed shapes on MPS.

## Per-image results

| Runner | Image | Batch-16 time (ms) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| Torch MPS FP32 reference | page-001.jpg | 5238.9 | 0.536 | 44.21 | reference | — |
| Torch MPS FP32 reference | page-005.jpg | 5225.4 | 0.537 | 43.59 | reference | — |
| Torch MPS FP32 reference | page-009.jpg | 5270.6 | 0.533 | 43.49 | reference | — |
| TorchInductor MPS FP16 | page-001.jpg | 3255.1 | 0.863 | 32.04 | 73.70 | 94.18 |
| TorchInductor MPS FP16 | page-005.jpg | 3241.7 | 0.866 | 30.79 | 71.94 | 90.62 |
| TorchInductor MPS FP16 | page-009.jpg | 3222.3 | 0.871 | 30.66 | 71.79 | 91.07 |
| ORT WebGPU FP16 | page-001.jpg | 3897.1 | 0.721 | 28.64 | 67.20 | 93.98 |
| ORT WebGPU FP16 | page-005.jpg | 3940.2 | 0.713 | 28.49 | 70.23 | 90.65 |
| ORT WebGPU FP16 | page-009.jpg | 3901.8 | 0.720 | 28.54 | 68.71 | 90.95 |
| ORT CoreML FP32 CPUAndGPU | page-001.jpg | 5374.2 | 0.522 | 84.36 | 156.79 | 96.40 |
| ORT CoreML FP32 CPUAndGPU | page-005.jpg | 4892.7 | 0.574 | 99.73 | 156.82 | 97.38 |
| ORT CoreML FP32 CPUAndGPU | page-009.jpg | 4775.0 | 0.588 | 98.69 | 156.86 | 96.13 |
| ORT CoreML FP16 CPUAndGPU | page-001.jpg | 3835.6 | 0.732 | 47.77 | 67.73 | 94.04 |
| ORT CoreML FP16 CPUAndGPU | page-005.jpg | 3536.7 | 0.794 | 47.77 | 71.13 | 90.59 |
| ORT CoreML FP16 CPUAndGPU | page-009.jpg | 3561.2 | 0.789 | 50.16 | 70.31 | 90.85 |
| MoltenVK FP16 host tiler | page-001.jpg | 1867.1 | 1.504 | 18.68 | 80.39 | 94.39 |
| MoltenVK FP16 host tiler | page-005.jpg | 1871.9 | 1.500 | 18.22 | 84.39 | 90.75 |
| MoltenVK FP16 host tiler | page-009.jpg | 1868.1 | 1.503 | 18.34 | 79.16 | 91.43 |
| MoltenVK FP16 GPU tiler | page-001.jpg | 1866.7 | 1.504 | 19.04 | 80.39 | 94.39 |
| MoltenVK FP16 GPU tiler | page-005.jpg | 1922.1 | 1.461 | 18.45 | 84.39 | 90.75 |
| MoltenVK FP16 GPU tiler | page-009.jpg | 2032.2 | 1.382 | 18.56 | 79.16 | 91.43 |
| KosmicKrisp FP16 host tiler | page-001.jpg | 1931.1 | 1.454 | 15.56 | 80.39 | 94.43 |
| KosmicKrisp FP16 host tiler | page-005.jpg | 1931.8 | 1.454 | 15.54 | 84.40 | 90.98 |
| KosmicKrisp FP16 host tiler | page-009.jpg | 1932.5 | 1.453 | 15.51 | 79.16 | 91.37 |
| KosmicKrisp FP16 GPU tiler | page-001.jpg | 1976.0 | 1.421 | 15.63 | 80.39 | 94.43 |
| KosmicKrisp FP16 GPU tiler | page-005.jpg | 1970.0 | 1.425 | 15.72 | 84.40 | 90.98 |
| KosmicKrisp FP16 GPU tiler | page-009.jpg | 1957.9 | 1.434 | 15.81 | 79.16 | 91.37 |

## Reproduction

The native extension and CLI were built without CUDA using the SDK:

```sh
export VULKAN_SDK="$HOME/VulkanSDK/1.4.363.1/macOS"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib"
export PGRT_SKIP_NVRTC=1
cargo rustc --release -p pemulih-gambar-py -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/lib_native.dylib src/pemulih_gambar/_native.abi3.so
cargo build --release -p pemulih-gambar-cli
mkdir -p output/gaterv3-mac
./target/release/pemulih-gambar-cli export models/1x_umzi_digital_decompress_gaterv3_1.pth -o output/gaterv3-mac/gaterv3.ummodel --kernel gaterv3
python3 scripts/benchmark_vulkan.py --devices
python3 scripts/benchmark_vulkan.py --torch-device mps --backends inductor webgpu coreml --webgpu-precision fp16 --coreml-precision fp32 --coreml-precision fp16 --output output/gaterv3-mac/reproduce --warmup 1
python3 scripts/benchmark_vulkan.py --torch-device mps --backends vulkan --model output/gaterv3-mac/gaterv3.ummodel --vulkan-device 0 --vulkan-device 1 --vulkan-precision fp16 --tiler both --reference output/gaterv3-mac/reproduce/torch_mps_fp32 --output output/gaterv3-mac/reproduce-vulkan --warmup 1
```

The recorded outputs are under ignored `output/gaterv3-mac/`: `ort/report.json`,
`webgpu/report.json`, `coreml-fp32-gpu/report.json`, `coreml-gpu/report.json`, `vulkan/report.json` (host), and
`vulkan-replicate/report.json` (GPU). Reports contain per-image scores and
all individual tile timestamps and coordinates. The first Vulkan GPU-tiler
run used white edge padding; it is deliberately excluded from these tables.
The WebGPU and CPUAndGPU reruns reused the already-exported ONNX files from the
same checkpoint. Reports and model package include SHA-256 checks. Do not use
cached reference files with a different checkpoint or workload.

## Sampled Metal allocation

Each page and batch shape ran separately in a fresh process, with allocations
sampled at roughly 5 ms intervals plus after calls. The table shows the maximum sampled
Metal `currentAllocatedSize` increase above the pre-setup baseline, in MiB;
the peak includes the prepared session. This is process-scoped Metal allocation,
not device-wide VRAM or total unified memory; a device-wide background reading
was unavailable. It may omit CPU and Neural
Engine allocations and can miss transients between samples. Baseline and
sample counts are preserved in the JSON reports. The last row for each case
is the maximum of its image measurements.

| Runner | Image | Batch-1 baseline (MiB) | Batch-1 peak delta (MiB) | Batch-16 baseline (MiB) | Batch-16 peak delta (MiB) |
|---|---|---:|---:|---:|---:|
| Torch MPS FP32 | page-001.jpg | 0.5 | 1191.5 | 0.5 | 2237.3 |
| Torch MPS FP32 | page-005.jpg | 0.5 | 1191.5 | 0.5 | 2234.3 |
| Torch MPS FP32 | page-009.jpg | 0.5 | 1191.5 | 0.5 | 2234.3 |
| Torch MPS FP32 | Peak across images | — | 1191.5 | — | 2237.3 |
| TorchInductor MPS FP16 | page-001.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | page-005.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | page-009.jpg | 0.5 | 146.5 | 0.5 | 1140.0 |
| TorchInductor MPS FP16 | Peak across images | — | 146.5 | — | 1140.0 |
| ORT WebGPU FP16 | page-001.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | page-005.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | page-009.jpg | 0.5 | 125.8 | 0.5 | 790.9 |
| ORT WebGPU FP16 | Peak across images | — | 125.8 | — | 790.9 |
| ORT CoreML FP32 CPUAndGPU | page-001.jpg | 0.5 | 243.5 | 0.5 | 5805.8 |
| ORT CoreML FP32 CPUAndGPU | page-005.jpg | 0.5 | 243.5 | 0.5 | 5787.8 |
| ORT CoreML FP32 CPUAndGPU | page-009.jpg | 0.5 | 243.5 | 0.5 | 5787.8 |
| ORT CoreML FP32 CPUAndGPU | Peak across images | — | 243.5 | — | 5805.8 |
| ORT CoreML FP16 CPUAndGPU | page-001.jpg | 0.5 | 125.4 | 0.5 | 3689.1 |
| ORT CoreML FP16 CPUAndGPU | page-005.jpg | 0.5 | 125.4 | 0.5 | 3661.2 |
| ORT CoreML FP16 CPUAndGPU | page-009.jpg | 0.5 | 125.4 | 0.5 | 3661.2 |
| ORT CoreML FP16 CPUAndGPU | Peak across images | — | 125.4 | — | 3689.1 |
| MoltenVK FP16 host | page-001.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | page-005.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | page-009.jpg | 0.5 | 79.9 | 0.5 | 211.3 |
| MoltenVK FP16 host | Peak across images | — | 79.9 | — | 211.3 |
| MoltenVK FP16 GPU | page-001.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | page-005.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | page-009.jpg | 0.5 | 80.4 | 0.5 | 285.6 |
| MoltenVK FP16 GPU | Peak across images | — | 80.4 | — | 285.6 |
| KosmicKrisp FP16 host | page-001.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | page-005.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | page-009.jpg | 0.5 | 152.0 | 0.5 | 283.4 |
| KosmicKrisp FP16 host | Peak across images | — | 152.0 | — | 283.4 |
| KosmicKrisp FP16 GPU | page-001.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | page-005.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | page-009.jpg | 0.5 | 142.4 | 0.5 | 296.4 |
| KosmicKrisp FP16 GPU | Peak across images | — | 142.4 | — | 296.4 |

## Initial optimization profile

A separate exploratory profile used the first batch of `page-001.jpg`, five
timed runs, and per-operation Vulkan timestamp instrumentation. On MoltenVK,
the batch-16 host median was 170.09 ms; timestamp group medians were 66.49 ms
for 1×1 convolutions, 45.74 ms for 3×3 convolutions, 16.34 ms for inception,
and 11.22 ms for fused residual normalization. Timestamp instrumentation can
change performance. KosmicKrisp returned no valid GPU timestamp samples, so
these group figures cannot be generalized to that driver.

With timestamps disabled and seven runs per configuration, batch-16 host
medians were 171.21 ms for default MoltenVK kernels and 193.83 ms with
Winograd disabled; KosmicKrisp measured 175.06 ms and 195.83 ms respectively.
These are short, sequential single-batch probes, without fidelity checks, and
do not establish a production speedup. Existing Winograd kernels should remain
the baseline for further Apple-specific convolution experiments.

```sh
python3 scripts/profile_vulkan.py --model output/gaterv3-mac/gaterv3.ummodel --device 0 --batch 16 --precision fp16 --runs 5
python3 scripts/profile_vulkan.py --model output/gaterv3-mac/gaterv3.ummodel --device 0 --batch 16 --precision fp16 --runs 7 --host-only --vulkan-option winograd_convolution=0
```

## Portable FP16 accumulation and convolution–Span fusion experiment

These options have since been consolidated: `full_fp16_accumulation=1` is now
`fp16_accumulation=1`, Span fusion is always on, and `winograd_convolution` can no
longer be switched (see [the Vulkan notes](gaterv3-vulkan.md)).

The original experiment used two options that were off by default:

- `full_fp16_accumulation=1` keeps the full reduction in FP16 in the portable
  implicit-GEMM convolution, and merges both 16-channel blocks in FP16 in the
  input-reuse Winograd convolution. Bias, the Winograd transforms, and other
  kernels retain their prior precision. Cooperative-matrix convolutions and the
  older Winograd implementation are unchanged. This option requires FP16
  precision and FP16 storage.
- `fuse_conv_span=1` fuses an eligible 32-channel input-reuse Winograd
  convolution and its following Span operation. It preserves the FP16
  intermediate rounding and only fuses a single-use convolution output with a
  same-shaped skip tensor. For this checkpoint it reduces 361 dispatches to
  355. Other convolution routes and models without a matching pair are unchanged.

Both SDK drivers on this M4 report no cooperative-matrix support. The FP16
experiment therefore uses portable shader arithmetic, not tensor cores. The
original experiment left the default shader and dispatch choices unchanged.
Windows and non-Apple Vulkan GPUs were not available for testing.

Results below use both options together and the same workload, reference,
timing boundaries, and memory procedure as above. Each is a single complete
three-page run; compare cautiously with the earlier runs.

| Driver / tiler | Batch-16 total (s) | MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | Mean SSIMULACRA2 | Peak batch-16 Metal delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | 4.985 | 1.690 | 17.83 | 75.52 | 91.99 | 211.3 |
| MoltenVK / GPU | 4.939 | 1.706 | 18.41 | 75.52 | 91.99 | 285.6 |
| KosmicKrisp / host | 5.597 | 1.505 | 15.12 | 75.52 | 92.03 | 284.4 |
| KosmicKrisp / GPU | 5.524 | 1.525 | 15.26 | 75.52 | 92.03 | 296.2 |

| Driver / tiler | Image | Batch-16 time (ms) | Batch-16 MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| MoltenVK / host | page-001.jpg | 1655 | 1.697 | 18.78 | 76.14 | 94.16 |
| MoltenVK / host | page-005.jpg | 1669 | 1.683 | 17.55 | 78.94 | 90.66 |
| MoltenVK / host | page-009.jpg | 1661 | 1.690 | 17.16 | 73.28 | 91.15 |
| MoltenVK / GPU | page-001.jpg | 1649 | 1.702 | 19.28 | 76.14 | 94.16 |
| MoltenVK / GPU | page-005.jpg | 1646 | 1.706 | 18.34 | 78.94 | 90.66 |
| MoltenVK / GPU | page-009.jpg | 1643 | 1.709 | 17.62 | 73.28 | 91.15 |
| KosmicKrisp / host | page-001.jpg | 1865 | 1.505 | 15.11 | 76.14 | 94.16 |
| KosmicKrisp / host | page-005.jpg | 1864 | 1.507 | 15.07 | 78.94 | 90.84 |
| KosmicKrisp / host | page-009.jpg | 1868 | 1.504 | 15.17 | 73.28 | 91.08 |
| KosmicKrisp / GPU | page-001.jpg | 1842 | 1.524 | 15.15 | 76.14 | 94.16 |
| KosmicKrisp / GPU | page-005.jpg | 1842 | 1.524 | 15.35 | 78.94 | 90.84 |
| KosmicKrisp / GPU | page-009.jpg | 1839 | 1.527 | 15.28 | 73.28 | 91.08 |

All individual sample-page PSNRs exceed 71.59 dB. This is not a universal
quality guarantee: on a synthetic 128×128 checkerboard, FP16 accumulation
scored 59.87 dB on both drivers, compared with 62.82 dB for the existing
FP16 path. Full-accumulation black, white and seeded random stress tiles
scored 97.04, 92.18 and about 68.92 dB respectively. All were finite. The
fused and unfused paths were bit-identical for these four batch-1 tiles and
for seeded random batch-1 and batch-16 tiles with either accumulation option,
on both drivers. Rendered outputs were identical for all three sample pages
between the unfused prototype and the combined options. With both options
omitted, all default sample-page PNGs matched the earlier native baseline on
both drivers.

For a short single-batch probe with 12 timed calls per configuration, enabling
Span fusion with full FP16 accumulation reduced the MoltenVK batch-16 median
from 152.74 to 150.58 ms, and KosmicKrisp from 170.92 to 168.70 ms. These
small differences need repeated alternating-order measurement on more devices.

```sh
python3 scripts/benchmark_vulkan.py --torch-device mps --backends vulkan \
  --model output/gaterv3-mac/gaterv3.ummodel --vulkan-device 0 --vulkan-device 1 \
  --vulkan-precision fp16 --tiler both \
  --vulkan-option fp16_accumulation=1 \
  --reference output/gaterv3-mac/ort/torch_mps_fp32 \
  --output output/gaterv3-mac/optimized --warmup 1
```

`output/gaterv3-mac/optimized/report.json` includes all per-image timing,
raw-float quality, individual batch-1 tile samples and per-image memory data.
Each memory measurement includes its pre-setup process Metal baseline and the
sampled peak; it is not device-wide unified memory. Device index assignments
should be checked with `--devices` on each machine.

## M4 rerun at 305dcf2 (2026-12-12)

Enabling `fp16_accumulation=1` increased batch-16 throughput by 11.9% (host)
and 12.9% (GPU tiler) on MoltenVK. KosmicKrisp gained 2.7% and 2.5%.
Batch-1 mean latency changed by −2.3% to +2.8% across configurations.
Raw PSNR against MPS FP32 dropped by 5.29 dB and mean SSIMULACRA2 fell
by 0.20 on MoltenVK and 0.23 on KosmicKrisp. Sampled peak Metal allocations
were unchanged within each pair.

Compared with the earlier combined experiment, enabled batch-16 times were
within 1.4% on both drivers. All 24 PNGs matched their respective historical
outputs byte for byte (default baseline with accumulation off, combined
experiment with it on). The model package, input and raw reference hashes
matched. Both drivers used portable FP16. Host diagnostics confirmed 355
dispatches at both batch sizes and the requested accumulation setting.
GPU tiler reports record the requested options without dispatch diagnostics.

Use the release build above with `PYTHONPATH=src` and repeat the preceding
Vulkan command twice. First omit `--vulkan-option` and use
`--output output/gaterv3-mac/305dcf2/default`, then include
`--vulkan-option fp16_accumulation=1` and use
`--output output/gaterv3-mac/305dcf2/accum`. Each directory contains
`report.json` with 528 synchronized batch-1 samples per configuration and
per-page memory baselines. This was one sequential pass per configuration,
so small differences may reflect run variability.

Medians are over three pages. Peak MiB shows process Metal allocation
above baseline for batch 1 and batch 16, respectively.

| Driver / tiler | FP16 accumulation | Batch-16 total s | Median page ms | MPx/s | Mean batch-1 ms | Median page mean ms | PSNR dB | SSIMULACRA2 | Peak MiB (1 / 16) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | Off | 5.546 | 1850.7 | 1.519 | 18.20 | 18.20 | 80.81 | 92.19 | 79.9 / 211.3 |
| MoltenVK / GPU | Off | 5.567 | 1857.6 | 1.513 | 18.67 | 18.50 | 80.81 | 92.19 | 80.4 / 285.6 |
| KosmicKrisp / host | Off | 5.822 | 1937.4 | 1.447 | 15.48 | 15.47 | 80.81 | 92.26 | 153.0 / 284.4 |
| KosmicKrisp / GPU | Off | 5.701 | 1901.7 | 1.478 | 15.53 | 15.54 | 80.81 | 92.26 | 143.4 / 296.2 |
| MoltenVK / host | On | 4.958 | 1653.5 | 1.699 | 18.71 | 18.26 | 75.52 | 91.99 | 79.9 / 211.3 |
| MoltenVK / GPU | On | 4.931 | 1644.2 | 1.708 | 18.55 | 18.40 | 75.52 | 91.99 | 80.4 / 285.6 |
| KosmicKrisp / host | On | 5.671 | 1900.2 | 1.485 | 15.32 | 15.28 | 75.52 | 92.03 | 153.0 / 284.4 |
| KosmicKrisp / GPU | On | 5.561 | 1852.7 | 1.515 | 15.17 | 15.17 | 75.52 | 92.03 | 143.4 / 296.2 |

| Driver / tiler | FP16 accumulation | Page | Batch-16 ms | MPx/s | Mean batch-1 ms | PSNR dB | SSIMULACRA2 | Peak MiB (1 / 16) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | Off | 001 | 1843.1 | 1.524 | 18.28 | 80.39 | 94.39 | 79.9 / 211.3 |
| MoltenVK / host | Off | 005 | 1852.7 | 1.516 | 18.20 | 84.39 | 90.75 | 79.9 / 211.3 |
| MoltenVK / host | Off | 009 | 1850.7 | 1.517 | 18.13 | 79.16 | 91.43 | 79.9 / 211.3 |
| MoltenVK / GPU | Off | 001 | 1850.9 | 1.517 | 19.03 | 80.39 | 94.39 | 80.4 / 285.6 |
| MoltenVK / GPU | Off | 005 | 1857.6 | 1.512 | 18.48 | 84.39 | 90.75 | 80.4 / 285.6 |
| MoltenVK / GPU | Off | 009 | 1858.5 | 1.511 | 18.50 | 79.16 | 91.43 | 80.4 / 285.6 |
| KosmicKrisp / host | Off | 001 | 1936.7 | 1.450 | 15.46 | 80.39 | 94.43 | 153.0 / 284.4 |
| KosmicKrisp / host | Off | 005 | 1948.3 | 1.441 | 15.50 | 84.40 | 90.98 | 153.0 / 284.4 |
| KosmicKrisp / host | Off | 009 | 1937.4 | 1.449 | 15.47 | 79.16 | 91.37 | 153.0 / 284.4 |
| KosmicKrisp / GPU | Off | 001 | 1897.4 | 1.480 | 15.44 | 80.39 | 94.43 | 143.4 / 296.2 |
| KosmicKrisp / GPU | Off | 005 | 1902.4 | 1.476 | 15.62 | 84.40 | 90.98 | 143.4 / 296.2 |
| KosmicKrisp / GPU | Off | 009 | 1901.7 | 1.477 | 15.54 | 79.16 | 91.37 | 143.4 / 296.2 |
| MoltenVK / host | On | 001 | 1653.9 | 1.698 | 19.86 | 76.14 | 94.16 | 79.9 / 211.3 |
| MoltenVK / host | On | 005 | 1653.5 | 1.698 | 18.26 | 78.94 | 90.66 | 79.9 / 211.3 |
| MoltenVK / host | On | 009 | 1650.3 | 1.702 | 18.00 | 73.28 | 91.15 | 79.9 / 211.3 |
| MoltenVK / GPU | On | 001 | 1646.2 | 1.706 | 19.08 | 76.14 | 94.16 | 80.4 / 285.6 |
| MoltenVK / GPU | On | 005 | 1644.2 | 1.708 | 18.40 | 78.94 | 90.66 | 80.4 / 285.6 |
| MoltenVK / GPU | On | 009 | 1640.5 | 1.712 | 18.18 | 73.28 | 91.15 | 80.4 / 285.6 |
| KosmicKrisp / host | On | 001 | 1900.2 | 1.478 | 15.55 | 76.14 | 94.16 | 153.0 / 284.4 |
| KosmicKrisp / host | On | 005 | 1901.2 | 1.477 | 15.28 | 78.94 | 90.84 | 153.0 / 284.4 |
| KosmicKrisp / host | On | 009 | 1870.0 | 1.502 | 15.12 | 73.28 | 91.08 | 153.0 / 284.4 |
| KosmicKrisp / GPU | On | 001 | 1852.3 | 1.516 | 15.17 | 76.14 | 94.16 | 143.4 / 296.2 |
| KosmicKrisp / GPU | On | 005 | 1855.5 | 1.513 | 15.19 | 78.94 | 90.84 | 143.4 / 296.2 |
| KosmicKrisp / GPU | On | 009 | 1852.7 | 1.516 | 15.15 | 73.28 | 91.08 | 143.4 / 296.2 |

## Portable convolution and shuffle changes after 305dcf2

The command buffer still has 355 dispatches. The old portable GEMM schedule
requested a workgroup for every 1,024 scalar outputs even though each group
computed 4,096. On full tiles, three of every four groups exited immediately.
The corrected launch covers 4,096 values per group with 128 invocations, each
reusing a four-channel weight vector across eight pixels. Aligned FP16
shuffle and shuffle-concat now write four channels per invocation.

A separate seven-call MoltenVK profile with FP16 accumulation showed why
dispatch count alone was misleading. Combining the local gate and spatial
sum reduced the count to 331 but took 17.1 ms in that stage versus 8.1 ms
for the original pair. That experiment was discarded. The shuffle stages
together fell from 3.36 to 1.55 ms in a separate four-channel probe.

For the full run, repeat the two commands above with `305dcf2` replaced by
`lean` in the output paths. The checkpoint, cached MPS reference, three
pages, timing and memory procedures are unchanged. Compare each row with
the same accumulation setting in the preceding table.

Batch-16 throughput rose 5.6–9.0% on MoltenVK and 1.1–1.9% on KosmicKrisp
at default precision settings. With FP16 accumulation enabled, the gains
were 2.4–2.7% and 6.1–6.4%, respectively. Mean batch-1 latency fell
0.9–3.6% on MoltenVK and rose 2.5–6.6% on KosmicKrisp. Each configuration
ran once. All 24 rendered PNGs were byte-identical to their corresponding
305dcf2 results. Raw PSNR, maximum absolute error and SSIMULACRA2 matched
per page. Peak Metal deltas were unchanged to 0.1 MiB.

| Driver / tiler | FP16 accumulation | Batch-16 total s | Median page ms | MPx/s | Mean batch-1 ms | Median page mean ms | PSNR dB | SSIMULACRA2 | Peak MiB (1 / 16) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | Off | 5.253 | 1733.9 | 1.604 | 17.55 | 17.45 | 80.81 | 92.19 | 79.9 / 211.3 |
| MoltenVK / GPU | Off | 5.108 | 1692.5 | 1.649 | 18.47 | 18.55 | 80.81 | 92.19 | 80.4 / 285.6 |
| KosmicKrisp / host | Off | 5.716 | 1909.5 | 1.474 | 16.25 | 16.14 | 80.81 | 92.26 | 153.0 / 284.4 |
| KosmicKrisp / GPU | Off | 5.641 | 1879.5 | 1.493 | 16.56 | 16.57 | 80.81 | 92.26 | 143.4 / 296.2 |
| MoltenVK / host | On | 4.840 | 1610.0 | 1.741 | 18.04 | 17.90 | 75.52 | 91.99 | 79.9 / 211.3 |
| MoltenVK / GPU | On | 4.801 | 1601.6 | 1.754 | 18.39 | 17.96 | 75.52 | 91.99 | 80.4 / 285.6 |
| KosmicKrisp / host | On | 5.329 | 1776.2 | 1.581 | 15.71 | 15.68 | 75.52 | 92.03 | 153.0 / 284.4 |
| KosmicKrisp / GPU | On | 5.240 | 1750.6 | 1.608 | 15.76 | 15.72 | 75.52 | 92.03 | 143.4 / 296.2 |

| Driver / tiler | FP16 accumulation | Page | Batch-16 ms | MPx/s | Mean batch-1 ms | PSNR dB | SSIMULACRA2 | Peak MiB (1 / 16) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MoltenVK / host | Off | 001 | 1695.6 | 1.656 | 17.21 | 80.39 | 94.39 | 79.9 / 211.3 |
| MoltenVK / host | Off | 005 | 1733.9 | 1.619 | 17.45 | 84.39 | 90.75 | 79.9 / 211.3 |
| MoltenVK / host | Off | 009 | 1823.2 | 1.540 | 18.00 | 79.16 | 91.43 | 79.9 / 211.3 |
| MoltenVK / GPU | Off | 001 | 1692.5 | 1.659 | 18.85 | 80.39 | 94.39 | 80.4 / 285.6 |
| MoltenVK / GPU | Off | 005 | 1691.5 | 1.660 | 18.01 | 84.39 | 90.75 | 80.4 / 285.6 |
| MoltenVK / GPU | Off | 009 | 1724.2 | 1.629 | 18.55 | 79.16 | 91.43 | 80.4 / 285.6 |
| KosmicKrisp / host | Off | 001 | 1896.6 | 1.481 | 16.49 | 80.39 | 94.43 | 153.0 / 284.4 |
| KosmicKrisp / host | Off | 005 | 1909.5 | 1.471 | 16.11 | 84.40 | 90.98 | 153.0 / 284.4 |
| KosmicKrisp / host | Off | 009 | 1910.0 | 1.470 | 16.14 | 79.16 | 91.37 | 153.0 / 284.4 |
| KosmicKrisp / GPU | Off | 001 | 1879.5 | 1.494 | 16.84 | 80.39 | 94.43 | 143.4 / 296.2 |
| KosmicKrisp / GPU | Off | 005 | 1876.6 | 1.496 | 16.57 | 84.40 | 90.98 | 143.4 / 296.2 |
| KosmicKrisp / GPU | Off | 009 | 1884.5 | 1.490 | 16.27 | 79.16 | 91.37 | 143.4 / 296.2 |
| MoltenVK / host | On | 001 | 1601.9 | 1.753 | 18.66 | 76.14 | 94.16 | 79.9 / 211.3 |
| MoltenVK / host | On | 005 | 1627.7 | 1.725 | 17.90 | 78.94 | 90.66 | 79.9 / 211.3 |
| MoltenVK / host | On | 009 | 1610.0 | 1.744 | 17.58 | 73.28 | 91.15 | 79.9 / 211.3 |
| MoltenVK / GPU | On | 001 | 1601.6 | 1.753 | 19.25 | 76.14 | 94.16 | 80.4 / 285.6 |
| MoltenVK / GPU | On | 005 | 1603.6 | 1.751 | 17.95 | 78.94 | 90.66 | 80.4 / 285.6 |
| MoltenVK / GPU | On | 009 | 1596.1 | 1.759 | 17.96 | 73.28 | 91.15 | 80.4 / 285.6 |
| KosmicKrisp / host | On | 001 | 1777.7 | 1.580 | 15.76 | 76.14 | 94.16 | 153.0 / 284.4 |
| KosmicKrisp / host | On | 005 | 1775.2 | 1.582 | 15.68 | 78.94 | 90.84 | 153.0 / 284.4 |
| KosmicKrisp / host | On | 009 | 1776.2 | 1.581 | 15.68 | 73.28 | 91.08 | 153.0 / 284.4 |
| KosmicKrisp / GPU | On | 001 | 1738.5 | 1.615 | 15.72 | 76.14 | 94.16 | 143.4 / 296.2 |
| KosmicKrisp / GPU | On | 005 | 1750.6 | 1.604 | 15.83 | 78.94 | 90.84 | 143.4 / 296.2 |
| KosmicKrisp / GPU | On | 009 | 1751.1 | 1.604 | 15.72 | 73.28 | 91.08 | 143.4 / 296.2 |

## Rerun after the NHWC runtime port (c539c72, 2026-12-13)

GateRV3 Vulkan now runs on the shared NHWC runtime. On this M4 the FP16 batch-16
throughput is **10–14% lower** than the last pre-port build (`4b454a9`). Batch-1 latency
is unchanged to 5% slower, and fidelity is unchanged.

Same workload and cached MPS FP32 reference as above. The schema 2 package stores FP32
weights (147 MB, previously 74 MB). The Vulkan Configurator on this machine now forces
`VK_LAYER_LUNARG_api_dump` on for all applications, so every run below set
`XDG_DATA_HOME` to an empty directory to hide that configuration.

### Old against new, same session

`4b454a9` was rebuilt and run in the order old, new, new, old. Host tiler; each value
is the mean of two runs.

| Driver | FP16 accumulation | Old MPx/s | New MPx/s | Change | Old ms/tile | New ms/tile | Old / new PSNR (dB) | Old / new SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MoltenVK | off | 1.665 | 1.445 | -13.2% | 19.27 | 19.23 | 80.81 / 80.80 | 92.19 / 92.26 |
| MoltenVK | on | 1.766 | 1.576 | -10.7% | 19.08 | 19.43 | 75.52 / 75.50 | 91.99 / 92.12 |
| KosmicKrisp | off | 1.505 | 1.290 | -14.3% | 16.48 | 17.28 | 80.81 / 80.80 | 92.26 / 92.24 |
| KosmicKrisp | on | 1.608 | 1.438 | -10.6% | 15.88 | 16.56 | 75.52 / 75.50 | 92.03 / 92.09 |

### All current configurations

One run each. Peak MiB is process Metal allocation above baseline (batch 1 / batch 16).

| Runner | Accumulation | Batch-16 total s | Median page ms | MPx/s | Mean batch-1 ms | Median page mean ms | PSNR dB | SSIMULACRA2 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MoltenVK FP16 / host | off | 5.847 | 1951.0 | 1.441 | 19.50 | 19.52 | 80.80 | 92.26 | 80.4 / 227.6 |
| MoltenVK FP16 / GPU | off | 5.838 | 1943.8 | 1.443 | 19.75 | 19.77 | 80.80 | 92.26 | 80.8 / 301.8 |
| KosmicKrisp FP16 / host | off | 6.503 | 2166.8 | 1.295 | 17.29 | 17.27 | 80.80 | 92.24 | 151.9 / 299.1 |
| KosmicKrisp FP16 / GPU | off | 6.465 | 2153.0 | 1.303 | 17.33 | 17.33 | 80.80 | 92.24 | 141.2 / 311.7 |
| MoltenVK FP16 / host | on | 5.365 | 1789.6 | 1.570 | 18.76 | 19.29 | 75.50 | 92.12 | 80.4 / 227.6 |
| MoltenVK FP16 / GPU | on | 5.333 | 1778.8 | 1.580 | 19.96 | 19.97 | 75.50 | 92.12 | 80.8 / 301.8 |
| KosmicKrisp FP16 / host | on | 5.857 | 1954.0 | 1.438 | 16.40 | 16.39 | 75.50 | 92.09 | 151.9 / 299.1 |
| KosmicKrisp FP16 / GPU | on | 5.774 | 1923.9 | 1.459 | 16.42 | 16.43 | 75.50 | 92.09 | 141.2 / 311.7 |
| MoltenVK mixed / host | off | 6.387 | 2123.9 | 1.319 | 20.33 | 20.08 | 85.77 | 92.34 | 80.6 / 227.8 |
| MoltenVK mixed / GPU | off | 6.270 | 2092.6 | 1.344 | 20.42 | 20.38 | 85.77 | 92.34 | 81.0 / 302.1 |
| MoltenVK FP32 / host | off | failed | — | — | — | — | — | — | — |
| MoltenVK FP32 / GPU | off | failed | — | — | — | — | — | — | — |
| KosmicKrisp mixed / host | off | 6.753 | 2249.8 | 1.247 | 18.04 | 18.05 | 85.79 | 92.37 | 152.3 / 299.5 |
| KosmicKrisp mixed / GPU | off | 6.689 | 2230.7 | 1.259 | 17.96 | 17.95 | 85.79 | 92.37 | 141.6 / 311.9 |
| KosmicKrisp FP32 / host | off | failed | — | — | — | — | — | — | — |
| KosmicKrisp FP32 / GPU | off | failed | — | — | — | — | — | — | — |

| Runner | Accumulation | Page | Batch-16 ms | MPx/s | Mean batch-1 ms | PSNR dB | SSIMULACRA2 | Peak MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MoltenVK FP16 / host | off | 001 | 1940.1 | 1.447 | 19.52 | 80.37 | 94.32 | 80.4 / 227.6 |
| MoltenVK FP16 / host | off | 005 | 1951.0 | 1.439 | 19.30 | 84.39 | 90.90 | 80.4 / 227.6 |
| MoltenVK FP16 / host | off | 009 | 1955.5 | 1.436 | 19.68 | 79.16 | 91.55 | 80.4 / 227.6 |
| MoltenVK FP16 / GPU | off | 001 | 1938.2 | 1.449 | 20.01 | 80.37 | 94.32 | 80.8 / 301.8 |
| MoltenVK FP16 / GPU | off | 005 | 1956.4 | 1.435 | 19.48 | 84.39 | 90.90 | 80.8 / 301.8 |
| MoltenVK FP16 / GPU | off | 009 | 1943.8 | 1.445 | 19.77 | 79.16 | 91.55 | 80.8 / 301.8 |
| KosmicKrisp FP16 / host | off | 001 | 2165.8 | 1.297 | 17.42 | 80.39 | 94.36 | 151.9 / 299.1 |
| KosmicKrisp FP16 / host | off | 005 | 2170.5 | 1.294 | 17.27 | 84.32 | 90.91 | 151.9 / 299.1 |
| KosmicKrisp FP16 / host | off | 009 | 2166.8 | 1.296 | 17.18 | 79.16 | 91.44 | 151.9 / 299.1 |
| KosmicKrisp FP16 / GPU | off | 001 | 2153.0 | 1.304 | 17.33 | 80.39 | 94.36 | 141.2 / 311.7 |
| KosmicKrisp FP16 / GPU | off | 005 | 2165.8 | 1.297 | 17.35 | 84.32 | 90.91 | 141.2 / 311.7 |
| KosmicKrisp FP16 / GPU | off | 009 | 2145.9 | 1.309 | 17.29 | 79.16 | 91.44 | 141.2 / 311.7 |
| MoltenVK FP16 / host | on | 001 | 1783.5 | 1.574 | 17.62 | 76.04 | 94.23 | 80.4 / 227.6 |
| MoltenVK FP16 / host | on | 005 | 1792.2 | 1.567 | 19.38 | 78.87 | 90.81 | 80.4 / 227.6 |
| MoltenVK FP16 / host | on | 009 | 1789.6 | 1.569 | 19.29 | 73.30 | 91.31 | 80.4 / 227.6 |
| MoltenVK FP16 / GPU | on | 001 | 1774.0 | 1.583 | 19.97 | 76.04 | 94.23 | 80.8 / 301.8 |
| MoltenVK FP16 / GPU | on | 005 | 1780.2 | 1.577 | 19.64 | 78.87 | 90.81 | 80.8 / 301.8 |
| MoltenVK FP16 / GPU | on | 009 | 1778.8 | 1.579 | 20.26 | 73.30 | 91.31 | 80.8 / 301.8 |
| KosmicKrisp FP16 / host | on | 001 | 1946.6 | 1.443 | 16.43 | 76.04 | 94.12 | 151.9 / 299.1 |
| KosmicKrisp FP16 / host | on | 005 | 1954.0 | 1.437 | 16.38 | 78.88 | 90.84 | 151.9 / 299.1 |
| KosmicKrisp FP16 / host | on | 009 | 1956.1 | 1.436 | 16.39 | 73.31 | 91.31 | 151.9 / 299.1 |
| KosmicKrisp FP16 / GPU | on | 001 | 1914.3 | 1.467 | 16.43 | 76.04 | 94.12 | 141.2 / 311.7 |
| KosmicKrisp FP16 / GPU | on | 005 | 1923.9 | 1.460 | 16.45 | 78.88 | 90.84 | 141.2 / 311.7 |
| KosmicKrisp FP16 / GPU | on | 009 | 1936.0 | 1.450 | 16.38 | 73.31 | 91.31 | 141.2 / 311.7 |
| MoltenVK mixed / host | off | 001 | 2105.7 | 1.334 | 19.74 | 83.97 | 94.39 | 80.6 / 227.8 |
| MoltenVK mixed / host | off | 005 | 2157.7 | 1.301 | 20.08 | 88.96 | 91.07 | 80.6 / 227.8 |
| MoltenVK mixed / host | off | 009 | 2123.9 | 1.322 | 21.17 | 85.76 | 91.57 | 80.6 / 227.8 |
| MoltenVK mixed / GPU | off | 001 | 2092.7 | 1.342 | 20.52 | 83.97 | 94.39 | 81.0 / 302.1 |
| MoltenVK mixed / GPU | off | 005 | 2092.6 | 1.342 | 20.36 | 88.96 | 91.07 | 81.0 / 302.1 |
| MoltenVK mixed / GPU | off | 009 | 2084.6 | 1.347 | 20.38 | 85.76 | 91.57 | 81.0 / 302.1 |
| KosmicKrisp mixed / host | off | 001 | 2244.7 | 1.251 | 18.05 | 83.96 | 94.43 | 152.3 / 299.5 |
| KosmicKrisp mixed / host | off | 005 | 2258.8 | 1.243 | 18.07 | 89.01 | 91.13 | 152.3 / 299.5 |
| KosmicKrisp mixed / host | off | 009 | 2249.8 | 1.248 | 17.99 | 85.78 | 91.55 | 152.3 / 299.5 |
| KosmicKrisp mixed / GPU | off | 001 | 2225.7 | 1.262 | 17.95 | 83.96 | 94.43 | 141.6 / 311.9 |
| KosmicKrisp mixed / GPU | off | 005 | 2230.7 | 1.259 | 17.98 | 89.01 | 91.13 | 141.6 / 311.9 |
| KosmicKrisp mixed / GPU | off | 009 | 2232.1 | 1.258 | 17.95 | 85.78 | 91.55 | 141.6 / 311.9 |

### Where the time went

MoltenVK, FP16, batch 16, `page-001.jpg`, median of seven calls with GPU timestamps
(`scripts/profile_vulkan.py`).

| Group | Old (ms) | New (ms) |
|---|---:|---:|
| Convolutions (1×1 and 3×3) | 100.7 | 117.9 |
| RMSNorm | 12.7 | 14.0 |
| Local gate | 6.1 | 12.3 |
| Inception gate | 16.9 | 16.6 |
| Attention | 1.8 | 1.8 |
| Other ops and I/O | 10.9 | 10.5 |
| Host time per call | 156.0 | 176.1 |

- Neither driver on the M4 reports cooperative matrices, so the port's cooperative-matrix
  work does not apply. The old runtime used Winograd for eligible 3×3 convolutions; the
  shared runtime's convolution selection (`select_conv` in `kernels/vulkan/nhwc.rs`) has
  no Winograd route and falls back to GEMM. This is the likely cause of the convolution
  gap; restoring Winograd has not been tried.
- The local gate takes about twice as long. The cause has not been investigated.
- FP32 fails on both drivers: the 8-output-channel variant of `common/conv_fp32.comp`
  needs 33,280 bytes of shared memory and Apple's limit is 32,768.

Reports are under `output/gaterv3-mac/nhwc/`: `default/`, `accum/`, `mixed-fp32/` and
`ab/`. The package was exported with `pemulih-gambar-cli export` as `gaterv3-nhwc.ummodel`.
