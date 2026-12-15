# GateRV3 Vulkan backend

The Vulkan backend (`crates/pemulih-gambar-vulkan`, `crates/pemulih-gambar-rt/src/kernels/gaterv3/vulkan.rs`)
runs GateRV3 on any Vulkan 1.2+ GPU with FP16 storage. It targets AMD, Intel, NVIDIA and
macOS through MoltenVK/KosmicKrisp, so it only uses core Vulkan and cross-vendor KHR
extensions. On NVIDIA the CUDA backend stays the faster choice; NVIDIA-only extensions such as
`VK_NV_cooperative_matrix2` are deliberately not used.

Select it with `SessionOptions(backend="vulkan")` in Python (`vulkan_devices()` lists adapters)
or `Backend::Vulkan` in Rust. `backend="auto"` (`Backend::Auto`) tries CUDA first when the
session opens and falls back to Vulkan when CUDA cannot open the model; on macOS it opens
Vulkan directly. `get_backend()` (`InferenceSession::backend` in Rust) tells which one opened. GateRV3 supports `run` and
`run_tiled` with every tiling layout (see [Page tiling](#page-tiling)).
See [Vulkan first pass](vulkan-first-pass.md) for the other model families.

## Building

The compiled SPIR-V is committed in `crates/pemulih-gambar-vulkan/spv/`, so building needs only Rust: no
Vulkan SDK. ash is pinned to a git revision that has the Vulkan 1.4 headers.

After editing anything in `crates/pemulih-gambar-vulkan/shaders/`, or adding a variant to `VARIANTS` in
`scripts/compile_shaders.py`, rebuild and commit the output:

```sh
python scripts/compile_shaders.py          # needs glslc and spirv-val
python scripts/compile_shaders.py --check  # no SDK; CI runs this to catch stale output
```

Both tools come from the LunarG Vulkan SDK; the script looks in `$VULKAN_SDK` and then `PATH`.
Cargo does not compile shaders, so a shader edit has no effect until the script has run.

The backend is the `vulkan` Cargo feature of `pemulih-gambar-rt`, `pemulih-gambar-py` and `pemulih-gambar-cli`, on by
default. Build with `--no-default-features` (for maturin, `maturin build
--no-default-features`) to leave it out. Then `backend="vulkan"` raises an error, `"auto"` uses
only CUDA, and `vulkan_devices()` returns an empty list. macOS has no CUDA, so disabling the
feature there is a compile error.

## Kernel layout

GateRV3 runs on the shared NHWC runtime of the other families
(`crates/pemulih-gambar-rt/src/kernels/vulkan/nhwc.rs`, see [Vulkan first pass](vulkan-first-pass.md)).
The session translates the package schedule into a graph once per padded input shape. Activations
are NHWC in one arena buffer, one command buffer is recorded per shape and replayed with a single
submit. FP32, mixed and FP16 precision are all supported:

| Precision | Activations | Weights | Convolution accumulation |
|---|---|---|---|
| `fp32` | FP32 | FP32 | FP32 |
| `mixed` | FP16 | FP16, FP32 convolution biases | FP32 (cooperative matrices when available) |
| `fp16` | FP16 | FP16 | FP32 by default, FP16 with `fp16_accumulation=1` |

| Op | Kernel | Notes |
|---|---|---|
| Convolutions (1×1, 3×3) | shared `common/conv*.comp` | Cooperative-matrix, halo, GEMM and Winograd kernels as in the other families; SiLU after a conv is fused |
| Pack, Rgb, Span, Add, Silu, Concat, Shuffle, ShuffleConcat, LocalSkip, GlobalSkip, Depthwise, Gate | `gaterv3/ops.comp` | Four channels per invocation; Pack reflects (or replicates) the input to the model alignment and Rgb crops it again |
| RMSNorm, fused LocalSkip/GlobalSkip + RMSNorm | `gaterv3/norm.comp` | Shared-memory reduction, up to 64 lanes per pixel |
| Local gate | `gaterv3/local.comp` | Four channels per invocation |
| Channel scale (mean + projection) | `gaterv3/mean.comp` | FP32 partial sums per 256-pixel chunk, then a projection with four outputs per workgroup |
| Inception gate | `gaterv3/inception.comp` | Identity and band-convolution work in separate workgroups |
| Attention | `gaterv3/attention.comp` | One query per lane, K/V staged in shared memory, online softmax |

FP32 sessions read the package's FP32 weights (schema 2) with the `FLOAT_WEIGHTS` shader
variants; schema 1 packages, which store FP16 weights, still open in every precision, and FP32
sessions then widen their FP16 weights.

The `kernel_options` are the shared NHWC options. An unknown name or a value other than 0 or 1
is an error; an option that cannot apply to the device or precision is ignored:

| Option | Default | Effect |
|---|---|---|
| `reference` | 0 | Scalar reference convolutions only |
| `profile` | 0 | GPU timestamps per op group (see Profiling); ignored without timestamp support |
| `cooperative_matrix` | 1 | Set to 0 to run the path of GPUs without cooperative matrices |
| `fp16_accumulation` | 0 | Faster, slightly less precise: FP16 accumulation in the convolutions at FP16 precision |
| `coopmat_halo` | 1 | Halo 3×3 cooperative-matrix tiles |

The previous GateRV3-only runtime (`shaders/gaterv3/{conv_winograd_reuse,conv_coopmat,norm_quartet,…}.comp`)
was removed with the port. Sections below that record older experiments describe that runtime
and use the option names of their time.

## Profiling

`scripts/profile_vulkan.py --model <package> --batch 16 --precision fp16` prints the host
median and GPU timestamps per op group. Add `--vulkan-option cooperative_matrix=0` to profile
the path used by GPUs without cooperative matrices.

GPU time per group at batch 16 on the RTX 3050 Laptop, IDC, generic path
(`cooperative_matrix=0`), before and after this round:

| Group | First port (ms) | Current (ms) |
|---|---:|---:|
| 3×3 conv | 47.7 | 30.0 |
| 1×1 conv | 23.6 | 22.6 |
| Inception gate | 19.0 | 9.6 |
| Fused residual norm | 9.5 | 5.3 |
| Local gate | 7.4 | 5.3 |
| Span | 3.5 | 1.7 |
| Host time per call | 124.4 | 83.9 |

With cooperative matrices (the default on this GPU) the current host time is 78.7 ms.

## Benchmark

Protocol: `docs/dev/gaterv3-baseline.md` settings (128×128 tiles, batch 16, all three
`samples/input` pages) via `scripts/benchmark_vulkan.py`. The Torch CUDA FP32 model is the
reference. PSNR is raw-float against the FP32 output with peak 1, before PNG quantization.
SSIMULACRA2 compares the rendered PNGs with the FP32 renders. Batch-16 throughput and
batch-1 latency are measured separately; latency is the mean of individually synchronized
batch-1 calls, one per tile.

```powershell
$env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
C:\Python314\python.exe scripts/benchmark_vulkan.py `
  --checkpoint models/1x_umzi_idc_gaterv3.safetensors --model output/vulkan/idc.ummodel `
  --backends vulkan webgpu --vulkan-precision fp16 --webgpu-precision fp16 `
  --webgpu-backend Vulkan --ssimulacra2 C:\Tools\imaging\ssimulacra2.exe `
  --output output/vulkan/round2/idc
```

### RTX 3050 Laptop (driver 610.62)

| Checkpoint | Runner | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Original | ORT WebGPU FP16 (Dawn Vulkan) | 1.098 | 30.71 | 72.43 | 91.96 |
| Original | Vulkan FP16, first port | 1.367 | 13.03 | 80.52 | 92.26 |
| Original | Vulkan FP16, current | 2.277 | 8.76 | 80.52 | 92.21 |
| Original | Torch CUDA FP32 (reference) | 0.861 | 61.30 | — | — |
| IDC | ORT WebGPU FP16 (Dawn Vulkan) | 1.273 | 16.75 | 64.48 | 91.96 |
| IDC | Vulkan FP16, first port | 1.832 | 8.74 | 69.72 | 92.12 |
| IDC | Vulkan FP16, current | 3.042 | 6.48 | 69.72 | 92.07 |
| IDC | Torch CUDA FP32 (reference) | 1.150 | 25.18 | — | — |

Per image, Vulkan FP16 current:

| Checkpoint | Image | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Original | page-001.jpg | 2.200 | 9.00 | 80.12 | 94.29 |
| Original | page-005.jpg | 2.266 | 8.64 | 84.25 | 91.06 |
| Original | page-009.jpg | 2.373 | 8.65 | 78.82 | 91.28 |
| IDC | page-001.jpg | 3.034 | 6.55 | 70.31 | 94.19 |
| IDC | page-005.jpg | 3.039 | 6.16 | 70.07 | 90.89 |
| IDC | page-009.jpg | 3.054 | 6.73 | 68.91 | 91.13 |

Reports with per-tile latency samples: `output/vulkan/round2/{original,idc}/report.json`
(Vulkan) and `output/vulkan/baseline-webgpu/{original,idc}/report.json` (WebGPU).

### Original checkpoint, all runners (RTX 3050 Laptop)

`--backends webgpu vulkan native-cuda --webgpu-backend Vulkan`, output in
`output/vulkan/compare2/original/` (the previous round is in `output/vulkan/compare/original/`).
PSNR and SSIMULACRA2 are against the Torch CUDA FP32 reference. VRAM is the peak NVML device
memory in use above the level measured before the runner opened, in a separate fresh
process. It includes the driver context, weights, activations and allocator caches, and other
GPU processes can perturb it.

| Runner | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 | Batch-16 VRAM (MiB) | Batch-1 VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 (Dawn Vulkan) | 1.076 | 29.79 | 72.43 | 91.96 | 819 | 157 |
| Vulkan FP16 | 2.852 | 8.12 | 80.52 | 92.25 | 217 | 92 |
| CUDA FP16 (native) | 4.763 | 4.83 | 71.59 | 91.93 | 242 | 150 |
| Torch CUDA FP32 (reference) | 0.915 | 44.92 | — | — | 876 | 290 |

The previous round measured Vulkan FP16 at 2.366 MPx/s and 8.79 ms.

| Runner | Image | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| ORT WebGPU FP16 | page-001.jpg | 1.084 | 29.30 | 74.01 | 94.24 |
| ORT WebGPU FP16 | page-005.jpg | 1.087 | 30.58 | 71.97 | 90.61 |
| ORT WebGPU FP16 | page-009.jpg | 1.058 | 29.47 | 71.67 | 91.04 |
| Vulkan FP16 | page-001.jpg | 2.774 | 8.11 | 80.12 | 94.31 |
| Vulkan FP16 | page-005.jpg | 2.894 | 8.11 | 84.26 | 91.07 |
| Vulkan FP16 | page-009.jpg | 2.893 | 8.14 | 78.82 | 91.38 |
| CUDA FP16 | page-001.jpg | 4.880 | 4.67 | 71.83 | 94.11 |
| CUDA FP16 | page-005.jpg | 4.514 | 4.76 | 71.76 | 90.76 |
| CUDA FP16 | page-009.jpg | 4.917 | 5.06 | 71.20 | 90.93 |

### Original checkpoint, host tiler vs GPU tiler (RTX 3050 Laptop, rerun)

All five runs were done one after another in a single invocation:

```powershell
C:\Python314\python.exe scripts/benchmark_vulkan.py `
  --model output/vulkan/original.ummodel --output output/vulkan/compare3/original `
  --reference output/vulkan/compare3/reference --backends webgpu native-cuda vulkan `
  --tiler both --webgpu-precision fp16 --webgpu-backend Vulkan --webgpu-vendor-id 0x10de `
  --vulkan-precision fp16 --ssimulacra2 C:/Tools/imaging/ssimulacra2.exe
```

- **Reference.** Torch CUDA FP32 was not benchmarked again. `--reference` computed its outputs
  once without timing and cached them as `.npy`. Their raw-float SHA-256 hashes match the
  `compare2` reference on all three pages.
- **Host tiler.** It times a CPU NCHW batch to synchronized FP32 output; tiling and rendering
  are excluded.
- **GPU tiler.** It times `run_tiled` from a uint8 page to a synchronized FP32 page, fixed
  layout, overlap 0. Batch-1 tile latency times each tile separately as a 128×128 uint8 page
  in a synchronized `run_tiled(batch_size=1)` call.

| Runner | Tiler | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 | VRAM b16 (MiB) | VRAM b1 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 | host | 1.081 | 29.66 | 72.43 | 91.96 | 819 | 157 |
| CUDA FP16 | host | 4.796 | 4.86 | 71.59 | 91.93 | 242 | 150 |
| CUDA FP16 | GPU | 4.971 | 4.65 | 65.78 | 91.56 | 242 | 150 |
| Vulkan FP16 | host | 2.851 | 8.12 | 80.52 | 92.25 | 217 | 92 |
| Vulkan FP16 | GPU | 2.821 | 8.22 | 66.89 | 91.68 | 257 | 92 |

Per image (batch-16 page time and throughput, average batch-1 tile latency):

| Runner | Tiler | Image | Batch-16 ms | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 | host | page-001.jpg | 2570.6 | 1.092 | 30.25 | 74.01 | 94.24 |
| ORT WebGPU FP16 | host | page-005.jpg | 2573.3 | 1.091 | 29.52 | 71.97 | 90.61 |
| ORT WebGPU FP16 | host | page-009.jpg | 2650.6 | 1.059 | 29.21 | 71.67 | 91.04 |
| CUDA FP16 | host | page-001.jpg | 621.5 | 4.518 | 5.34 | 71.83 | 94.11 |
| CUDA FP16 | host | page-005.jpg | 569.8 | 4.928 | 4.63 | 71.76 | 90.76 |
| CUDA FP16 | host | page-009.jpg | 565.2 | 4.969 | 4.63 | 71.20 | 90.93 |
| CUDA FP16 | GPU | page-001.jpg | 553.9 | 5.069 | 4.50 | 63.06 | 93.23 |
| CUDA FP16 | GPU | page-005.jpg | 592.1 | 4.742 | 4.48 | 68.50 | 90.63 |
| CUDA FP16 | GPU | page-009.jpg | 548.6 | 5.118 | 4.98 | 68.05 | 90.82 |
| Vulkan FP16 | host | page-001.jpg | 1008.1 | 2.786 | 8.12 | 80.12 | 94.31 |
| Vulkan FP16 | host | page-005.jpg | 970.7 | 2.893 | 8.10 | 84.26 | 91.07 |
| Vulkan FP16 | host | page-009.jpg | 976.4 | 2.876 | 8.13 | 78.82 | 91.38 |
| Vulkan FP16 | GPU | page-001.jpg | 981.3 | 2.861 | 8.10 | 63.55 | 93.24 |
| Vulkan FP16 | GPU | page-005.jpg | 973.7 | 2.884 | 8.33 | 71.02 | 90.69 |
| Vulkan FP16 | GPU | page-009.jpg | 1031.3 | 2.723 | 8.23 | 70.28 | 91.10 |

The GPU-tiler PSNR is lower because of edge padding, not precision:

- The pages are 1404×2000, so the last tile column and row extend past the page.
- The host tiler (and the reference) fills those pixels by replicating the border. The GPU
  tiler's fixed layout at overlap 0 fills them with the background colour (white). CUDA and
  Vulkan do the same.
- Restricted to the 1280×1920 region of whole tiles, the GPU tiler matches the host-tiler
  numbers:
  - CUDA: 71.70, 71.74 and 71.17 dB.
  - Vulkan: 79.86, 84.35 and 78.69 dB.

At batch 16 the GPU tiler is about as fast as the host tiler on both backends. The host
timing excludes tiling, the GPU timing includes it, and the remaining differences are within
run-to-run noise. The Vulkan GPU tiler adds about 40 MiB of VRAM at batch 16 for its page
buffers.

### Original checkpoint after the occupancy round (RTX 3050 Laptop)

This uses the same command and reference as the previous table, with output in
`output/vulkan/compare4/original/`. CUDA and WebGPU are unchanged, and were re-run in the same
session for comparison. Vulkan changes since the previous table:

- **32-channel convolutions.** These layers now run on cooperative-matrix tiles of
  128 pixels × 32 channels (`coopmat_narrow`) instead of Winograd.
- **Coopmat occupancy.** Accumulators start at the bias. They are rounded to FP16 in registers
  and stored into the image tile, so there is no FP32 result tile. This cuts shared memory
  from about 27 KB to about 14 KB per workgroup: deep layers go from 27.7 to 19.7 ms per
  batch-16 pass.
- **One-quartet Inception bands.** These bands stage 16 × 16 tiles and halos in shared memory
  (`tiled_inception`, bit-identical).

Per batch-16 pass, summed GPU dispatch time went from 78.0 to 69.1 ms.

| Runner | Tiler | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 | VRAM b16 (MiB) | VRAM b1 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 | host | 1.069 | 29.83 | 72.43 | 91.96 | 815 | 157 |
| CUDA FP16 | host | 4.740 | 4.87 | 71.59 | 91.93 | 242 | 150 |
| CUDA FP16 | GPU | 4.921 | 4.71 | 65.78 | 91.56 | 242 | 150 |
| Vulkan FP16 | host | 3.374 | 7.55 | 80.55 | 92.23 | 217 | 92 |
| Vulkan FP16 | GPU | 3.332 | 7.62 | 66.89 | 91.65 | 257 | 92 |

| Runner | Tiler | Image | Batch-16 ms | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---|---:|---:|---:|---:|---:|
| Vulkan FP16 | host | page-001.jpg | 843.5 | 3.329 | 7.69 | 80.14 | 94.36 |
| Vulkan FP16 | host | page-005.jpg | 826.2 | 3.399 | 7.47 | 84.31 | 90.97 |
| Vulkan FP16 | host | page-009.jpg | 827.3 | 3.394 | 7.49 | 78.84 | 91.36 |
| Vulkan FP16 | GPU | page-001.jpg | 830.7 | 3.380 | 7.46 | 63.55 | 93.28 |
| Vulkan FP16 | GPU | page-005.jpg | 825.1 | 3.403 | 7.45 | 71.02 | 90.60 |
| Vulkan FP16 | GPU | page-009.jpg | 872.3 | 3.219 | 7.96 | 70.28 | 91.08 |

Tried and dropped:

- A halo-staged 3×3 coopmat kernel was no faster than the narrow tiles. Those convolutions
  already reach about 8 TFLOPS, near the FP32-accumulate tensor-core rate.
- Double-buffered coopmat tiles were 20% slower, because the extra shared memory lowers
  occupancy.
- Coopmat for 32-deep 1×1 layers made no difference; they are memory-bound.
- Staging local-gate weights in shared memory gave about 0.2 ms, within noise.
- FP16 accumulation alone in the existing cooperative-matrix kernels: the first benchmark
  (`output/vulkan/compare6/`) showed no gain, because the 3×3 kernels are limited by staging
  and barriers. Alternating timing later showed it does help the 1×1 and deep layers; see
  the next section, where it is combined with restructured kernels.

### Opt-in FP16 accumulation and Span fusion (RTX 3050 Laptop)

This compares the defaults with `--vulkan-option full_fp16_accumulation=1 --vulkan-option
fuse_conv_span=1`, run twice in alternating order (output in `output/vulkan/compare5/`). The
benchmark now edge-pads pages before GPU tiling, so the GPU tiler's PSNR matches the host
tiler's.

| Config | Tiler | Batch-16 MPx/s (run 1 / run 2) | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Default | host | 3.397 / 3.397 | 7.35 / 7.35 | 80.55 | 92.23 |
| Default | GPU | 3.115 / 3.286 | 7.61 / 7.44 | 80.55 | 92.23 |
| Both options | host | 3.348 / 3.341 | 7.51 / 7.36 | 77.06 | 92.12 |
| Both options | GPU | 3.375 / 3.407 | 7.45 / 7.52 | 77.06 | 92.12 |

On this device every 3×3 convolution of 32 channels or more takes a cooperative-matrix
route, so Span fusion has no Winograd convolution to fuse. FP16 accumulation reaches only
the three 128×128 GEMM convolutions with 8–32 output channels, about 2 ms of a 69 ms batch.
The speed differences are within run-to-run noise, but PSNR drops 3.5 dB, so keep both
options off on GPUs with cooperative-matrix support.

### Opt-in FP16 tensor-core accumulation and halo tiles (RTX 3050 Laptop)

Three options are **off by default**. They need cooperative-matrix support, and FP16
accumulation also needs a device that reports FP16×FP16→FP16 16×16×16 subgroup matrices:

- `coopmat_fp16_accumulation=1` makes the cooperative-matrix convolutions accumulate in
  FP16 instead of FP32.
- `coopmat_halo=1` runs 3×3 convolutions whose input depth is a multiple of 32 on
  `conv_coopmat_halo.comp`. Each workgroup stages an 8 × 16-pixel tile plus a one-pixel
  halo once per 32-channel chunk, and weights one kernel row at a time; all nine taps then
  read shifted fragments from the same tile. The image is staged 1.4× instead of 9×, with
  6 barriers per chunk instead of 18.
- `coopmat_tall=1` gives each subgroup 4 × 2 accumulators instead of 2 × 2 in the
  64-channel cooperative-matrix tiles (128 × 64 per workgroup), halving weight staging per
  output. It is slower with FP32 accumulators.

On their own, FP16 accumulation and halo tiles each save about 3–4 ms per batch-16 pass.
Taller tiles only help with FP16 accumulators and halo tiles. A 16 × 16 halo tile and
32-channel tall tiles were slower (shared memory and occupancy).

Benchmark run in one session, with options first and then the defaults (output in
`output/vulkan/compare7/`):

| Config | Tiler | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 | VRAM b16 / b1 (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Default | host | 3.551 | 6.69 | 80.55 | 92.23 | — |
| Default | GPU | 3.556 | 6.80 | 80.55 | 92.23 | — |
| All three options | host | 4.028 | 6.47 | 80.41 | 92.22 | 217 / 92 |
| All three options | GPU | 4.052 | 6.33 | 80.41 | 92.22 | 258 / 92 |

| Config | Tiler | Image | Batch-16 ms | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---|---:|---:|---:|---:|---:|
| All three options | host | page-001.jpg | 701.9 | 4.001 | 6.30 | 79.94 | 94.35 |
| All three options | host | page-005.jpg | 691.7 | 4.059 | 6.56 | 84.11 | 90.88 |
| All three options | host | page-009.jpg | 698.0 | 4.023 | 6.54 | 78.77 | 91.42 |
| All three options | GPU | page-001.jpg | 698.4 | 4.021 | 6.32 | 79.94 | 94.35 |
| All three options | GPU | page-005.jpg | 690.9 | 4.064 | 6.33 | 84.11 | 90.88 |
| All three options | GPU | page-009.jpg | 689.5 | 4.072 | 6.34 | 78.77 | 91.42 |

Batch-16 throughput is 13–14% higher. The default rows are faster here than in earlier
sections (laptop clocks vary between sessions), so compare only within this table. On 16
mixed tiles against Torch FP32, the options lower PSNR from 83.02 to 82.66 dB on Original
and from 72.56 to 70.86 dB on IDC. Almost all of that comes from FP16 accumulation; halo
and tall tiles alone change only the summation order (max |diff| 1.5e-4).

### Rerun after the option cleanup and GEMM launch change (RTX 3050 Laptop)

One session, at commit `4b454a9`, with the same reference and protocol (output in
`output/vulkan/compare8/`). ORT WebGPU, CUDA and Vulkan defaults ran together; the Vulkan
option runs followed.

| Runner | Options | Tiler | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 | VRAM b16 / b1 (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 | | host | 1.084 | 29.89 | 72.43 | 91.96 | 819 / 158 |
| CUDA FP16 | | host | 4.695 | 4.80 | 71.59 | 91.93 | 242 / 150 |
| CUDA FP16 | | GPU | 4.842 | 4.65 | 71.59 | 91.93 | 242 / 150 |
| Vulkan FP16 | default | host | 3.600 | 6.71 | 80.55 | 92.23 | 218 / 92 |
| Vulkan FP16 | default | GPU | 3.586 | 6.76 | 80.55 | 92.23 | 260 / 94 |
| Vulkan FP16 | `fp16_accumulation=1` | host | 4.086 | 6.29 | 80.41 | 92.22 | 264 / 93 |
| Vulkan FP16 | `fp16_accumulation=1` | GPU | 4.133 | 6.39 | 80.41 | 92.22 | 260 / 94 |
| Vulkan FP16 | `cooperative_matrix=0` | host | 2.298 | 11.12 | 80.46 | 92.25 | 218 / 92 |
| Vulkan FP16 | `cooperative_matrix=0` | GPU | 2.431 | 10.75 | 80.46 | 92.25 | 259 / 93 |
| Vulkan FP16 | `cooperative_matrix=0`, `fp16_accumulation=1` | host | 1.773 | 11.96 | 76.90 | 92.12 | 220 / 94 |
| Vulkan FP16 | `cooperative_matrix=0`, `fp16_accumulation=1` | GPU | 1.731 | 12.04 | 76.90 | 92.12 | 261 / 94 |

The GEMM change gives each invocation 8 × 4 outputs, so it launches fewer workgroups; the
dispatch count is unchanged (361 with cooperative matrices, 355 without). On this GPU it is
neutral: profiling at batch 16 with `cooperative_matrix=0` gives 106.0 ms of GPU time before
and 106.6 ms after. On NVIDIA without cooperative matrices, portable FP16 accumulation is 23%
slower (1.77 vs 2.30 MPx/s). It was faster on Apple, so it stays opt-in. The 264 MiB batch-16
VRAM in the `fp16_accumulation` host-tiler row is one sample; the GPU-tiler row of the same
configuration measured 260.

### Shared NHWC runtime with FP32 mode (RTX 3050 Laptop)

GateRV3 on the shared NHWC runtime, host tiler, same protocol and FP32 reference
(`output/vulkan/compare3/reference` for the original checkpoint, a new
`output/vulkan/nhwc/idc-reference` for IDC). Output in `output/vulkan/nhwc/`. Packages are
schema 2 (FP32 weights). The old-runtime rows are the `compare8` run above.

| Checkpoint | Runner | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|
| Original | CUDA FP16 (native) | 4.585 | 4.86 | 71.59 | 91.93 |
| Original | CUDA mixed (native) | 4.525 | 4.83 | 79.60 | 92.28 |
| Original | CUDA FP32 (native) | 1.389 | 14.02 | 141.20 | 94.41 |
| Original | Vulkan FP16, old runtime | 3.600 | 6.71 | 80.55 | 92.23 |
| Original | Vulkan FP16 `fp16_accumulation=1`, old runtime | 4.086 | 6.29 | 80.41 | 92.22 |
| Original | Vulkan FP16 | 3.587 | 6.72 | 85.78 | 92.34 |
| Original | Vulkan FP16 `fp16_accumulation=1` | 4.053 | 6.40 | 85.36 | 92.29 |
| Original | Vulkan mixed | 3.751 | 6.42 | 85.78 | 92.34 |
| Original | Vulkan FP32 | 1.547 | 13.86 | 149.70 | 95.00 |
| IDC | CUDA FP16 (native) | 5.768 | 3.41 | 63.94 | 91.85 |
| IDC | CUDA mixed (native) | 5.328 | 3.68 | 71.09 | 92.24 |
| IDC | CUDA FP32 (native) | 1.734 | 10.58 | 122.29 | 93.28 |
| IDC | Vulkan FP16 | 4.551 | 4.30 | 71.74 | 92.04 |
| IDC | Vulkan FP16 `fp16_accumulation=1` | 5.149 | 4.19 | 70.94 | 92.07 |
| IDC | Vulkan mixed | 4.691 | 4.45 | 71.74 | 92.04 |
| IDC | Vulkan FP32 | 2.052 | 8.97 | 136.36 | 94.02 |

An earlier run of the same build measured the original checkpoint with FP16 accumulation
at 4.128 MPx/s, so the two runtimes are within run-to-run noise in speed. PSNR is about 5 dB higher than the
old runtime's; the cause was not isolated. Mixed and FP16 give the same output: with FP32 accumulation
the only difference is the bias precision, and the biases are FP16 values in both. FP32 matches
Torch FP32 (TF32 off) to about 150 dB on the original checkpoint and 136 dB on IDC.

CUDA FP32 (`crates/pemulih-gambar-rt/src/kernels/gaterv3/fp32.rs`, kernels in
`crates/pemulih-gambar-cuda/cuda/kernels/gaterv3/fp32.cuh`) runs every op of the schedule without the
FP16 path's fusions, except residual + RMSNorm. 1×1 convolutions use cuBLASLt with
`CUBLAS_COMPUTE_32F` and a bias epilogue, 3×3 convolutions with 32 input and output channels a
custom FMA kernel, and other 3×3 convolutions the timed strict-FP32 cuDNN engines (no TF32 or
down-conversion; the first four heuristic candidates). It is within 10–20% of Vulkan FP32 and
at 141 dB (122 dB on IDC) against Torch FP32. The CUDA rows ran in separate invocations
(`--native-cuda-precision fp32 mixed`, output in `output/vulkan/nhwc/{original,idc}-cuda`). Per-image rows and per-tile latency samples are in each
run's `report.json`.

### Even GPU tiling layout, overlap 0 (RTX 3050 Laptop)

At the time of this run the Vulkan page tiler accepted `tiling="even"` only when the plan had
a single tile shape; [all layouts](#all-tiling-layouts-on-the-gpu-tiler-rtx-3050-laptop) run
now. For these 1404 × 2000 pages, even
tiling at overlap 0 gives 11 × 16 tiles of 128 × 128 (11 full batches), the same grid as
the fixed layout, but it replicates page edges itself. Its output equals fixed tiling of
the edge-padded page bit for bit, on both CUDA and Vulkan.
`scripts/benchmark_vulkan.py --gpu-tiling even` applies it only to the native GPU-tiler
runs; ORT and host-tiled runs are unchanged (output in `output/vulkan/compare9/`):

| Runner | Options | Tiler | Batch-16 MPx/s | Batch-1 ms/tile | Raw PSNR (dB) | SSIMULACRA2 | VRAM b16 / b1 (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| ORT WebGPU FP16 | | host | 1.076 | 30.23 | 72.43 | 91.96 | 819 / 157 |
| CUDA FP16 | | host | 4.723 | 4.75 | 71.59 | 91.93 | 242 / 152 |
| CUDA FP16 | | GPU, even | 4.822 | 4.76 | 71.59 | 91.93 | 242 / 150 |
| Vulkan FP16 | default | host | 3.567 | 6.68 | 80.55 | 92.23 | 218 / 92 |
| Vulkan FP16 | default | GPU, even | 3.569 | 6.81 | 80.55 | 92.23 | 269 / 96 |
| Vulkan FP16 | `fp16_accumulation=1` | host | 4.260 | 5.99 | 80.41 | 92.22 | 219 / 93 |
| Vulkan FP16 | `fp16_accumulation=1` | GPU, even | 4.270 | 5.97 | 80.41 | 92.22 | 259 / 94 |

### All tiling layouts on the GPU tiler (RTX 3050 Laptop)

The Vulkan page tiler now runs every layout: fixed, even, fewest-even and variable, at any
overlap, with tail batches and edge tile shapes. Page time of `run_tiled` on one 1404 × 2000
sample page (Original checkpoint, FP16, tile 128, batch 16, best of 5, 8-bit output):

| Backend | Options | Layout | Overlap 0 (MPx/s) | Overlap 16 (MPx/s) |
|---|---|---|---:|---:|
| Vulkan | default | fixed | 3.657 | 2.678 |
| Vulkan | default | even | 3.647 | 2.738 |
| Vulkan | default | fewest-even | 3.624 | 2.724 |
| Vulkan | default | variable | 3.644 | 2.719 |
| Vulkan | `fp16_accumulation=1` | fixed | 4.089 | 2.988 |
| Vulkan | `fp16_accumulation=1` | even | 4.084 | 3.065 |
| Vulkan | `fp16_accumulation=1` | fewest-even | 4.089 | 3.058 |
| Vulkan | `fp16_accumulation=1` | variable | 4.078 | 3.044 |
| CUDA | | fixed | 5.119 | 3.769 |
| CUDA | | even | 5.154 | 3.838 |
| CUDA | | fewest-even | 5.126 | 3.842 |
| CUDA | | variable | 5.107 | 3.804 |

The layout does not change the speed. Overlap 16 needs 234 tiles instead of 176, which
accounts for most of its cost. These are single-page timings from a script, not the
benchmark protocol; `scripts/benchmark_vulkan.py --gpu-tiling` takes every layout.

### Intel UHD (iGPU, IDC, first port)

| Runner | Batch-16 MPx/s | Batch-1 tile latency (ms) | Raw PSNR (dB) | SSIMULACRA2 |
|---|---:|---:|---:|---:|
| Vulkan FP16 | 0.115 | 140.23 | 68.83 | 92.13 |
| Vulkan mixed | 0.077 | 207.75 | 71.79 | 91.99 |

ORT WebGPU produced no Intel result: FP32 and FP16 both fail pipeline creation on Dawn's
D3D12 backend, and Dawn blocklists the Intel adapter on its Vulkan backend.

## Page tiling

`run_tiled` on Vulkan shares tile planning and walking with the CUDA tiler
(`crates/pemulih-gambar-rt/src/tiling.rs`). `crates/pemulih-gambar-rt/src/vulkan_tiler.rs` records one
command buffer per page:

1. Upload the 8-bit page once.
2. For each batch, extract the tiles into the model input, then run the model's dispatches.
   They are recorded once per tile shape as a secondary command buffer, each with its own
   arena and descriptor set. Then copy or blend the model output.
3. Normalize the page (or ring strip) and download the result once.

The kernels in `crates/pemulih-gambar-vulkan/shaders/tiling.comp` port
`crates/pemulih-gambar-cuda/cuda/tiling/kernels.cu`. The 8-bit page and result buffers need
`storageBuffer8BitAccess`; the device enables it when the adapter supports it.

Every layout runs: fixed, even, fewest-even and variable. Plans with several tile shapes
(edge tiles, tail batches) record one model per shape; models for shapes other than the
session's own are kept for the next page with the same shapes. A tile shape the model does
not take as is (not a multiple of its alignment, as fewest-even often plans) runs on the
model at the aligned shape: extraction pads the tile the way `run` pads host input
(reflect, then replicate), and copy and blend read the output with the aligned stride.

With the profile option, `run_tiled` records its models without timestamps, since a
profiled plan writes them once per submit; profiling still applies to `run`.

Checks (IDC checkpoint, FP16):

- With overlap 0, `run_tiled` output equals `run` on host-extracted tiles bit for bit.
- Every layout at overlap 0 and 16 (centered and linear), 8-bit and FP32 output, on crops of
  361 × 333, 300 × 256 and 37 × 53 pixels, agrees with CUDA `run_tiled` as closely as the
  fixed layout does: 73.7–78.2 dB raw against CUDA mixed with a Vulkan FP32 session, at most
  0.0014 apart. A wrong tile origin, feather or padding would show as a far larger error.
- Against CUDA `run_tiled` at mixed precision, overlap 0 and 16 agree to within one 8-bit
  level (about 63 dB). Overlap 16 is no worse than overlap 0, so blending adds no error
  beyond the two backends' model differences.

Whole-page time, `page-001.jpg` (1404×2000), Original checkpoint, FP16, 128-pixel tiles,
batch 16, RTX 3050 Laptop, best of 5:

| Runner | Overlap | Page time (ms) | MPx/s |
|---|---:|---:|---:|
| Vulkan host tiling + `run` per batch | 0 | 1082.9 | 2.593 |
| Vulkan `run_tiled` | 0 | 964.8 | 2.910 |
| Vulkan `run_tiled` | 16 | 1319.8 | 2.128 |
| CUDA `run_tiled` | 0 | 534.2 | 5.256 |
| CUDA `run_tiled` | 16 | 734.2 | 3.825 |

At overlap 0 the page takes about as long as its 11 batch-16 model passes. Overlap 16 needs
234 tiles instead of 176, which accounts for its extra time.

## ORT WebGPU notes

- On Windows, Dawn's D3D12 backend fails FP16 (and on Intel, FP32) GateRV3 pipelines with
  `DXC compile failed with error: E_FAIL`. `--webgpu-backend Vulkan` sets `dawnBackendType`.
- Dawn's Vulkan backend reports no adapters unless `%SystemRoot%\System32\vulkan-1.dll` is
  loaded first; `benchmark_vulkan.py` preloads it with ctypes.
