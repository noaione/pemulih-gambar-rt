# GateRV3 HIP prototype

The opt-in `hip` feature adds `Backend::Hip` to the Rust runtime and exposes it
as `backend="hip"` in Python and `--backend hip` in the Rust CLI. The
`pemulih-gambar-hip` crate supplies the HIP kernels and graph replay. The
runtime uses the existing GateRV3 package parser and activation arena planner.
It accepts 1× GateRV3 packages with FP16 weights and activations and FP32 NCHW
host I/O. Page inference supports fixed, variable, even, and fewest-even
layouts with centered or linear overlap feathering, white or black background,
and uint8 or float32 output.

The default build compiles code objects for the generic wave32 targets,
`gfx11-generic`, `gfx12-generic`, and `gfx10-generic`, embeds them in the
extension, and selects the first image the runtime accepts when opening a
session. Because `hipcc` has no single `gfx10-generic` ISA name, the
`gfx10-generic` target expands to `gfx10-1-generic` and `gfx10-3-generic`.
`PGRT_HIP_ARCHES` accepts a space- or comma-separated target list, including
specific targets such as `gfx1200`; the older `PGRT_HIP_ARCH` still selects a
single target, and `PGRT_HIP_ARCHES=none` or `PGRT_SKIP_HIP=1` embeds no
images. The generic images require a ROCm toolchain and runtime that support
generic code objects.
[LLVM's AMDGPU target documentation](https://llvm.org/docs/AMDGPUUsage.html#generic-processors)
lists the processors covered by each target.

The build script resolves `hipcc` from `HIPCXX`, then `PGRT_HIP_ROOT`,
`ROCM_PATH`, `HIP_PATH`, or `ROCM_HOME` (`bin/hipcc`), then `PATH`.

The source tree mirrors the CUDA layout. `hip/kernels/gaterv3/` holds the model
kernels (`common.hpp` is shared by both variants and independent of CUDA), `hip/common/` holds shared device code, and `hip/tiling/` includes the
shared CUDA tiling kernels. The HIP crate dynamically loads the runtime and exposes Rust types for modules, buffers, streams, and
graphs. The GateRV3 runner in `pemulih-gambar-rt` resolves kernel symbols,
binds arguments, and captures and replays the graph in Rust.

`gfx10-*` targets compile `kernels_gfx10.hip`, a no-matrix-core variant that
uses the shared tiled GEMM fallback and Winograd F(2×2,3×3) path in
`hip/common/non_matmul.hpp`, plus scalar FP32-accumulating spatial attention,
instead of WMMA. The fallback tiles 128×32 outputs per block with 256 threads,
64-channel shared-memory K tiles, conflict-free odd shared strides, and
`v_dot2_f32_f16` fused half-pair dot products; narrow 8-channel output kernels
avoid padded work. 32→32 3×3 convolutions use pre-transformed weights,
half2 input transforms, and vectorized weight loads with FP32 accumulation.
The 32-channel inception-bands kernel stages haloed input and gate channels in
shared memory for one 16×16 spatial tile per block. Future model kernels can
reuse the common convolute and Winograd helpers with their own kernel entry
points and epilogues. It shares the non-conv kernels from `kernels.cu` (with
the WMMA attention excluded) and the same non-conv HIP helpers. Set
`PGRT_HIP_VARIANT=no-matmul` to force this variant on other targets for
testing.

On the RX 9060 XT with the variant forced, warmed tiled pages measured about
464 ms (original) and 357 ms (IDC), faster than the 498/394 ms for Vulkan with
`cooperative_matrix=0, fp16_accumulation=0` (FP32 accumulation) and
489/389 ms with `fp16_accumulation=1`, versus 553/432 ms for the earlier
Winograd path and 585/466 ms before Winograd. The WMMA HIP path measured
328/262 ms and the initial naive scalar fallback 8,492/5,426 ms. Raw output
matched the WMMA path at 96–99 dB PSNR (original) and 73–75 dB (IDC).

Convolution and fixed-size spatial attention use FP16 WMMA operands and
accumulate in FP32.
The RDNA3 implementation replicates its operands between the two half-waves
and handles its interleaved accumulator rows before storing the result. The
RDNA4 implementation uses half-wave operand slices and contiguous accumulator
rows. [AMD's WMMA guide for RDNA3](https://gpuopen.com/learn/wmma_on_rdna3/)
describes the lane layout.

RMSNorm, the channel-scale reduction, spatial-attention softmax, and the final
RGB residual use FP32 math. Attention stores its intermediate probabilities in
FP16. The runner caches two shape-specific HIP graphs so the full and tail
batches of an Even page can share one weight upload.

## Build and run on Linux

The run used a Radeon RX 9060 XT with 16 GiB VRAM, Ubuntu 26.04.1, Linux
7.0.0-48-generic, the ROCm 10.2.0 SDK from `../rocm-sdk`, and Mesa RADV
26.0.8-1ubuntu0.3 with cooperative matrices active. PyTorch
2.15.0+rocm10.2.0 and Resselt 1.4.1 provided the GPU FP32 reference.
SSIMULACRA2 came from the system `libjxl-devtools` package.

```bash
export VIRTUAL_ENV="$(realpath ../rocm-sdk)"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export ROCM_PATH="$VIRTUAL_ENV/lib/python3.14/site-packages/_rocm_sdk_devel"
export HIPCXX="$VIRTUAL_ENV/bin/hipcc"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PGRT_SKIP_NVRTC=1

cargo build --release -p pemulih-gambar-cli --features hip
mkdir -p output/hip
target/release/pemulih-gambar-cli export \
  models/1x_umzi_digital_decompress_gaterv3_1.pth \
  --kernel gaterv3 --output output/hip/original.ummodel

maturin develop --release --features hip --skip-install
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/benchmark_hip.py torch
python scripts/benchmark_hip.py vulkan
python scripts/benchmark_hip.py hip
python scripts/benchmark_hip.py hip --precision fp32
```

The optional `--precision fp32` runs the same workload through the HIP FP32
reference path and writes to `output/hip/hip-fp32/` (see `hip-fp32.md`).

Use `SessionOptions(backend="hip", precision="fp16")` with the exported
package. Tensor input and output are contiguous float32 arrays. For a page,
call `run_tiled(image, tile_size=128, batch_size=16, overlap=0, tiling="even")`.
HIP loads `libamdhip64.so.7` when the HIP session opens. Set
`PGRT_HIP_LIBRARY` to a full library path if the runtime is outside the
dynamic loader's search path.

## Workload

The original checkpoint SHA-256 is
`3e2c315094669301fdf0860276cd15e43dce91ee5f9851534d83fd340d30fd91`.
Resselt loaded it as GateRV3 with a 32-channel base, a 512-channel latent stage,
12 spatial-attention blocks, and 1× output. The exported schema-2 schedule
contains 400 operations.

The three 1,404×2,000 pages in `samples/input/` each use 176 tiles of 128×128
with Even tiling and overlap 0. The benchmark replicates pixels at the page
edges, then crops the stitched float32 page. It times synchronized host tensor
I/O for 11 batch-16 calls per image. JPEG decoding, tile extraction, graph
setup, warmup, stitching, and quality metrics are outside that timing. Each
tile also runs in a separate synchronized batch-1 call. Its image name, index,
coordinates, and elapsed time are in the JSON report.

The FP32 reference uses the existing GateRV3 reference loader with PyTorch
on ROCm. CUDA and TensorRT-RTX measurements come from the historical
[GateRV3 baseline](gaterv3-baseline.md). That run used an RTX 3050 Laptop GPU
and recorded 3.103 MPx/s and 6.454 ms per batch-1 tile for TensorRT-RTX FP16.

Raw PSNR uses peak 1 and the stitched float output before clipping or PNG
quantization. SSIMULACRA2 compares the rendered PNGs. Device-wide VRAM comes
from AMDGPU sysfs, sampled every 5 ms during batch-16 calls. It includes driver
and backend allocations and may include the batch-1 graph retained from a
previous page. The reports record the background before opening each backend.

## First measurements and tuning

The initial rocWMMA convolution implementation reached 4.531 MPx/s and
7.224 ms per batch-1 tile. Direct RDNA4 WMMA with vector loads and stores raised
throughput to 7.248 MPx/s and brought latency to 5.453 ms. Fusing residual RMSNorm
and the top-resolution local gate with its spatial mean reduced latency
further. Splitting Inception by filter branch and fusing eligible 3×3
convolutions with their SiLU or Span epilogue also reduced launch or memory
overhead. The first prototype used the shared CUDA channel-attention kernel
when the package contained legacy temperatures. The FP32 reference and Vulkan
execute spatial attention, and the final HIP path matches that behavior.

## Final tensor benchmark

HIP and Vulkan each ran three times in fresh processes, in the order HIP,
Vulkan, Vulkan, HIP, HIP, Vulkan. The timing columns use the median of the
three runs. Each run contains 528 individually timed batch-1 calls. FP32
reference timing is from one run.

| Backend | Batch-16 total (ms) | Batch-16 median image (ms) | Batch-16 MPx/s | Batch-1 mean tile (ms) | Raw PSNR (dB) | SSIMULACRA2 mean / min | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch ROCm FP32 | 4,481.79 | 1,487.27 | 1.880 | 33.376 | Reference | — | 1,356.8 |
| Vulkan FP16 | 1,265.74 | 428.23 | 6.655 | 4.921 | 85.786 | 92.329 / 91.064 | 286.9 |
| HIP FP16 | 1,148.19 | 382.78 | 7.337 | 4.788 | 85.771 | 92.333 / 91.043 | 475.1 |

HIP ran 10.2% faster at batch 16 and used 2.7% less time per tile at batch 1.
Across the three runs, HIP measured 7.302–7.411 MPx/s and 4.735–4.788 ms per
tile. Vulkan measured 6.467–6.666 MPx/s and 4.831–4.962 ms per tile. Device
memory before opening each runner was 57.1 MiB. The median per-image batch-1
mean was 4.787 ms for HIP, 4.957 ms for Vulkan, and 30.625 ms for Torch.

| Backend | Image | Batch-16 inference (ms) | Batch-16 MPx/s | Batch-1 mean tile (ms) | Raw PSNR (dB) | SSIMULACRA2 | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HIP | page-001.jpg | 381.48 | 7.361 | 4.776 | 83.965 | 94.395 | 452.2 |
| HIP | page-005.jpg | 381.82 | 7.354 | 4.787 | 88.957 | 91.043 | 475.1 |
| HIP | page-009.jpg | 382.78 | 7.336 | 4.785 | 85.752 | 91.560 | 475.1 |
| Vulkan | page-001.jpg | 433.84 | 6.473 | 4.973 | 83.962 | 94.443 | 286.9 |
| Vulkan | page-005.jpg | 428.23 | 6.557 | 4.957 | 89.011 | 91.064 | 286.8 |
| Vulkan | page-009.jpg | 404.22 | 6.947 | 4.832 | 85.777 | 91.480 | 286.8 |
| Torch FP32 | page-001.jpg | 1,515.48 | 1.853 | 39.865 | — | — | 1,323.9 |
| Torch FP32 | page-005.jpg | 1,487.27 | 1.888 | 29.636 | — | — | 1,356.7 |
| Torch FP32 | page-009.jpg | 1,479.05 | 1.899 | 30.625 | — | — | 1,356.8 |

Full reports are `output/hip/{hip,vulkan}-final-{1,2,3}.json` and
`output/hip/torch/report.json`. Each runner directory contains its three
rendered PNGs and raw float32 `.npy` pages. The initial measurements and
kernel traces are in `output/hip/hip-initial.json` and `output/hip/trace/`.

## Page API check

The initial `run_tiled` pass used host tile extraction and assembly with page
upload and float32 page readback. It used one warmup and five timed calls per
page at batch 16. HIP averaged 7.265 MPx/s across the three page medians, and
Vulkan averaged 7.104 MPx/s. Both produced float32 pages bit-for-bit equal to
their host-tensor outputs. The same check also exercised HIP tensor padding
with a 79×167 input and uint8 Even page output with a 273×259 input. The page
timing record is `output/hip/page-api.json`.

## GPU page tiling

Page inference now runs the shared `PageWalk` with the CUDA tiling kernels
compiled into the HIP code object. A decoded page is uploaded once into a
reusable session page arena, extraction, model inference, direct copy or
feathered blending, and ring-strip finalization run on the session stream, and
the finished page is downloaded once through reusable pinned staging. Raw
float32 overlap normalizes in place over the sums. Model tile graphs share the
session stream and activation arena; a shape change captures a new graph,
evicts the least-recently-used one, and drains the stream before replacing an
arena or evicting a graph. The cached page arena and pinned staging add
42.1 MiB of device memory for a float32 1,404×2,000 page (8.4 MiB for uint8).
Reusing them matters: allocating and freeing the 32 MiB pinned result staging
with `hipHostMalloc`/`hipHostFree` alone cost 16.7 ms per page call.

The RX 9060 XT verification compared the GPU page output with the previous host
page output on all three `samples/input/` pages at Even tiling, overlap 0:
float32 output was bit-identical. A 273×259 random page at batch 4, tile 128,
black background, and all fixed, variable, even, and fewest-even layouts with
overlap 0 and 19 and centered and linear feathering matched Vulkan within
81.1–81.7 dB raw PSNR; uint8 output was within one level of rounding the
float32 result. The full log is `output/hip/verify-page-port.log`.

The warmed page benchmark used the same three pages with five timed calls per
page after one warmup, at Even tiling, overlap 0, batch 16, and float32 readback:

| Page timing run | Page-001 median (ms) | Page-005 median (ms) | Page-009 median (ms) | MPx/s | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous host tiling | 367.45 | 367.22 | 368.10 | 7.639 | 452.2 |
| GPU page tiling | 361.04 | 361.36 | 360.82 | 7.777 | 494.2 |

The GPU path was 1.8% faster than the host page path while retaining the
42.1 MiB page arena and pinned staging for reuse. Device-wide background
before opening the session was 57.1 MiB. The reports are
`output/hip/page-host-shared.json` and `output/hip/page-gpu-shared.json`.

## Optimization log pass 1 (WMMA fusion and dynamic halo)

- Enabled concat->1x1 fusion in HIP fp16 via a new `concat_conv1x1_32_32`-style
  WMMA kernel (`concat_conv1x1_32`) and `resolve_with(..., fuse = true,
  inplace = false)`: fused concat outputs are no longer allocated and concat
  launches are folded into their following 1x1 projection. In-place Inception
  aliasing remains CUDA-only for now because the HIP Inception kernels are not
  in-place safe; the new resolve flag allows testing them independently.
- Generalized the 32x2 spatial-tile halo convolution to arbitrary `(h, w)` and
  wired non-128x128 32->32 3x3 convolutions to it (static 128x128 halo retained
  for the page tiles). The dynamic fusion variants use a corrected tile-count
  grid; the initial grid omitted tiles in the fused Silu/Span variants.
- Measured with `scripts/benchmark_hip.py hip` on the three 1404x2000 pages
  (batch 16, 128x128 tiles, 176 tiles/page), against the FP32 reference npy:
  - original GateRV3: batch-16 total **1,012.1 ms** (median image 337.3 ms),
    **8.323 MPx/s**, batch-1 **3.967 ms/tile**, peak device VRAM **446.7 MiB
    (468.3 MB)**, raw PSNR **85.771 dB**, SSIMULACRA2 92.314 / 91.064. Baseline
    from `output/hip/hip/report.json` was 1,153.7 ms total, 7.302 MPx/s,
    4.788 ms/tile, 498.2 MB peak VRAM, 85.771 dB oriented quality.
  - IDC (`output/hip/idc.ummodel`): batch-16 total **801.1 ms** (median
    268.3 ms), **10.515 MPx/s**, batch-1 **2.503 ms/tile**, peak VRAM
    **384.5 MiB (403.1 MB)**, raw PSNR 71.823 dB, SSIMULACRA2 92.036 / 90.914;
    baseline `output/hip/idc/hip/report.json` was 831.4 ms, 10.133 MPx/s,
    2.561 ms/tile, 411.3 MB. Outputs match the previous HIP path bit-for-bit
    on pages, and random tensor checks against Vulkan are 71-82 dB for the
    tested shapes. Reports: `output/hip/gaterv3-p1-orig/report.json`,
    `output/hip/gaterv3-p1-idc/report.json`; also copied as
    `output/hip/hip/report.json`-compatible entries where needed.
  - Deferred: in-place Inception aliasing (saves a further ~64-88 MiB at batch
    16) needs an in-place-safe Inception kernel; the WMMA `inception_bands`
    and legacy attention paths were left unchanged in this pass.

## IDC variant check

`models/1x_umzi_idc_gaterv3.safetensors` (SHA-256
`6856db3dc48c3aa793a7032d4799fb2dad6706573032d7b961a43bf49e04876d`) was
exported to `output/hip/idc.ummodel` with
`pemulih-gambar-cli export ... --kernel gaterv3`. Its GateRV3 package reports
1× scale, 0 context, and 8-pixel alignment, so the 273×259 stress page plans a
96×96 tile while the 1,404×2,000 pages still plan 128×128 at batch 16.

The GPU page output on the three `samples/input/` pages at Even tiling,
overlap 0, batch 16 matched the previous host tiling path bit for bit in
float32. Against Vulkan, those three pages measured 74.224, 72.921, and
72.326 dB raw PSNR. A 273×259 stress page at batch 4, tile 128, black
background covered all fixed, variable, even, and fewest-even layouts with
overlap 0, 19, and 40 and centered and linear feathering; all 24 combinations
were finite and measured 73.397–75.213 dB raw PSNR against Vulkan, with uint8
output within one level of rounding the float32 output. Tiny, odd, and repeated
shape-switch pages also passed. Logs are `output/hip/verify-idc.log` and the
host reference pages in `output/hip/idc-host/`.

The tensor benchmark on the same three pages measured:

| Backend | Batch-16 total (ms) | Batch-16 MPx/s | Batch-1 mean tile (ms) | Raw PSNR (dB) | SSIMULACRA2 mean / min | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch ROCm FP32 | 3,650.12 | 2.308 | 16.558 | Reference | — | 1,092.7 |
| Vulkan FP16 | 1,036.69 | 8.126 | 2.433 | 71.748 | 92.067 / 91.018 | 226.3 |
| HIP FP16 | 831.36 | 10.133 | 2.561 | 71.822 | 92.009 / 90.861 | 392.3 |

Per-page `run_tiled` timings with Even tiling, overlap 0, batch 16, and
float32 output after one warmup and five timed calls were 274.90, 274.74, and
274.69 ms for HIP (10.219 MPx/s, 432.2 MiB peak) versus 323.76, 319.91, and
319.53 ms for Vulkan (8.746 MPx/s, 266.6 MiB peak). Device background was
57.1 MiB. The reports are `output/hip/idc/{torch,vulkan,hip}/report.json`,
`output/hip/page-idc-hip.json`, and `output/hip/page-idc-vulkan.json`.

## Rust runner and RDNA3 verification

The earlier ROCm 10.2.0 run produced a specific-target default bundle and a
single-target `PGRT_HIP_ARCH=gfx11-generic` bundle. The generic `gfx11-generic`
code object reports wavefront size 32 and FP32-accumulating WMMA instructions.
The local RX 9060 XT exercised the RDNA4 image. An RDNA3 GPU is still needed
to execute the generic `gfx11-generic` image; the current RX 9060 XT default
build selects `gfx12-generic` and matched the previous specific `gfx1200`
outputs bit for bit in the page verification.

With the Rust runner, the RX 9060 XT produced float32 outputs bit-for-bit equal
to the original HIP prototype on all three pages. A repeat of the tensor
benchmark measured 7.335 MPx/s at batch 16 and 4.794 ms mean batch-1 tile
latency. The full report is `output/hip/rust-runner/hip/report.json`. Vulkan
also opened successfully with the HIP runtime path set to a missing file.

## Kernel tuning on RX 9060 XT

The comparisons below use the same three Even-tiled pages and FP32 reference
as the tensor benchmark above. The per-kernel timings sum GPU dispatch
durations from four warmed calls using `rocprofv3`; they exclude the gaps
between dispatches.

Splitting the batch-1 channel-scale projection into four outputs per
workgroup reduced its summed GPU time from 0.611 to 0.192 ms. Mean batch-1
tile latency dropped from 4.820 to 4.423 ms across all 528 calls. The batch-16
projection kept its original workgroup layout and its measured GPU time was
0.572 ms versus 0.575 ms before the change. The three batch-16 float32 pages
and a separate batch-1 tile matched the original HIP outputs bit for bit.
Reports and traces are in `output/hip/tune-baseline/` and `output/hip/tune-mean/`.

The CUDA GateRV3 backend now uses the same split-output projection for both
batch sizes (`mean_project16_split` / `mean_project_split`), with 128-thread
blocks and grid `batch * ceil(channels/4)`; see
[gaterv3-native-optimization.md](gaterv3-native-optimization.md) and
[cuda-sm89-blackwell-tuning.md](cuda-sm89-blackwell-tuning.md) for the CUDA
RTX 4090 measurements (FP16 batch-1 -15.0%, batch-16 -4.0%, mixed batch-1
-12.6%, bit-identical).

The 32-to-96 pointwise projection now computes all six 16-channel WMMA
output tiles in one wave, reusing its two input fragments. Across the four
full-resolution sites, summed GPU time was 0.854 ms at batch 16 versus
1.806 ms after the channel-projection change. Page throughput rose from
7.331 to 7.481 MPx/s and the three float32 outputs remained bit-identical.
The report and trace are in `output/hip/tune-conv96/`.

For the 512-to-2,560 latent projection, four waves share each 128-channel
weight panel in LDS. Across the 12 sites, summed GPU time fell from 1.690
to 1.364 ms at batch 16 and from 0.260 to 0.241 ms at batch 1. Page
throughput was 7.572 MPx/s and the float32 pages remained bit-identical.
The report and trace are in `output/hip/tune-latent-lds/`.

The 128×128 3×3 convolutions with 32 input and 32 output channels now load
a 34×4 halo into LDS for each 32×2 output block. Four waves reuse that
halo across the filter taps. The plain, SiLU, and Span variants preserve
their existing epilogues. Other shapes continue to use the direct kernel.
Across the full-resolution sites, GPU time fell from 2.999 to 2.319 ms at
batch 16 and from 0.374 to 0.171 ms at batch 1. The report and trace are in
`output/hip/tune-halo/`.

| RX 9060 XT run | Batch-16 MPx/s | Batch-1 mean tile (ms) |
| --- | ---: | ---: |
| Before tuning | 7.156 | 4.820 |
| Split batch-1 projection | 7.331 | 4.423 |
| Reuse 32-to-96 input fragments | 7.481 | 4.405 |
| Share 512-to-2,560 weight panels | 7.572 | 4.407 |
| Share the full-resolution 3×3 halo | 7.686 | 4.206 |

The final float32 batch-16 pages, a batch-1 tile, and the float32 output from
the Even page API matched the originals bit for bit. The tuning run's bundle
compiled for `gfx11-generic`, `gfx1200`, and `gfx1201`; execution and timing
were verified on `gfx1200`. The build script now defaults to the generic
`gfx11-generic` and `gfx12-generic` code objects described above.

## HIP-native kernel tuning

Further HIP-specific kernel work kept the float32 outputs bit-identical to the
previous HIP pages on both the original and IDC checkpoints:

- `conv1x1_32_lds` shares 128-channel weight panels across four waves in LDS.
  Padding each 32-byte staged weight row to 48 bytes removed LDS bank conflicts;
  the combined `conv1x1_32` time fell from 44.43 to 35.86 ms in the profile.
  The same padding applied to `conv1x1_512_2560_lds` reduced it from 8.20 to
  7.94 ms.
- Flattening spatial 16-pixel tiles in `convolute_rdna` removed the half-waste
  on 8×8 latent shapes while masking neighbor reads branchlessly so WMMA stays
  warp-uniform. `conv3x3_32` fell from 17.71 to 14.53 ms.
- HIP-native half2 `depthwise_hip` and `mean_partial_dynamic_hip` kernels replaced
  the shared scalar CUDA versions. `depthwise` fell from 4.39 to about 2.3 ms.
- Several variants regressed or showed no gain and were reverted: 2-pixel
  register tiling in pointwise convolutions, 256-thread weight-sharing blocks,
  small LDS panel variants, per-tap 3×3 LDS weights, static channel-count 3×3
  instantiations, a four-pixel `gate_pool32` hoist, paired inception outputs,
  LDS halo padding, and an LDS `conv1x1_32_96` kernel.

The warmed batch-16 tensor benchmark improved from 7.645 to 8.396 MPx/s
(+9.8%) on the original checkpoint and from 10.165 to 10.578 MPx/s (+4.1%) on
IDC. Batch-1 mean tile latency dropped from 4.223 to 3.911 ms and from 2.554
to 2.445 ms, respectively, with unchanged raw PSNR and SSIMULACRA2. Tiled page
throughput at Even overlap 0, batch 16 improved from 7.793 to 8.553 MPx/s
(+9.8%) on the original checkpoint and from 10.219 to 10.721 MPx/s (+4.9%) on
IDC. The GPU profile total fell from 173.31 to 158.30 ms (−8.7%). Reports are
in `output/hip/opt-final-*`, `output/hip/page-final-*`, and
`output/hip/profile-final/`.

## Pass 4 completion update (unified page tiler, dead kernel purge)

- GateRV3 now implements the shared `HipTilerSession` and uses
  `hip_page::run`; the duplicate `gaterv3/hip/page.rs` (-231 LOC) is deleted.
  Tiling kernels load from the standalone tiling module and the five handles
  are cached once per session; ring-strip D2H uses the shared second stream.
- HIP builds no longer include CUDA `fp16.cuh` or the unused `*16`/normal16
  CUDA-only kernels; shared tiling/FP32 modules reduce gfx1200 HSACO total
  4.12 -> 0.699 MB (global kernels 627 -> 431).
- Tiled even/overlap/ring-strip pages and direct runs finite; tiled eval output
  bit-identical old vs new.

## Optimization log pass 2 (RDNA3/RDNA4 2D LDS tiling, Inception & gate-pool halos)

- **Split `mean_project` at all batch sizes** (`mean_project_split_hip` with 4
  outputs/block at `batch == 1` and `mean_project_split8_hip` with 8
  outputs/block at `batch > 1`): replaces the 1-block-per-image batch-16
  launch so wide GPUs (such as 96-CU RDNA3) keep high CU occupancy across all 24
  channel-scale projections.
- **Unified single-pass LDS-tiled `inception_bands32` (16×16) and
  `inception_bands64` (8×16)**: loads the 5-pixel spatial halo into odd-padded
  LDS once, computes all three depthwise branches in registers, and writes all
  hidden channels in one coalesced pass (`inception_bands32` fell from 4.369 to
  1.430 ms at batch 16; `inception_bands64` fell from 0.728 to 0.502 ms).
- **2D A+B double-buffered LDS 1×1 GEMMs & small-`cin` pointwise kernels**:
  added `conv1x1_64x128_lds` (64×128, 256 threads) and `conv1x1_64x64_lds`
  (64×64, 128 threads) with XOR-swizzled `pgrt_wmma::panel_store`/`panel_load`
  double-buffering of both input and weight panels for high-grid shapes,
  `conv1x1_32_64` (4 output tiles/wave), `conv1x1_48_32_lds` (weights in LDS),
  and LDS weight staging in `concat_conv1x1_32`.
- **8×8 halo + double-buffered weight-LDS 3×3 convolution**: added
  `conv3x3_halo8x8_128` (256 threads) and `conv3x3_halo8x8_64` (128 threads) for
  32-aligned non-32→32 3×3 encoder/decoder layers (`conv3x3_32` fell from
  2.522 ms to 0.841 ms in `conv3x3_halo8x8_128`). A 16×16 weight-LDS variant
  for 128×128 32→32 (`convolve_halo_128_16x16`) regressed against the existing
  32×2 halo kernel and was reverted.
- **LDS-halo-tiled `gate_pool32_hip`**: stages the 10×10 64-channel input
  halo (`in_tile[10][10][33]`), weights, and bias in LDS for each 8×8 output
  block (`gate_pool32` fell from 0.956 to 0.869 ms).
- **Code object check (`gfx11-generic` and `gfx12-generic`)**: `llvm-readobj`
  confirmed `0` VGPR spills and `0` scratch bytes on every GateRV3 kernel across
  both architectures (`conv1x1_64x128_lds` 92/82 VGPRs, `conv1x1_64x64_lds`
  105/88, `conv3x3_halo8x8_128` 132/99, `gate_pool32_hip` 94/94,
  `inception_bands32` 19/19, `inception_bands64` 24/24).

Measured on RX 9060 XT (`output/hip/opt-v2/`, median of 3 runs vs baseline at
`a218ade`, using the FP32 Torch reference in `output/hip/vulkan-compare/`):

| Checkpoint | Before b16 (ms / MPx/s) | After b16 (ms / MPx/s) | Before b1 (ms) | After b1 (ms) | Raw PSNR (dB) | SSIMULACRA2 mean / min | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original GateRV3 | 1,013.54 / 8.311 | **741.44 / 11.362 (+36.7%)** | 3.963 | **3.789 (−4.4%)** | 85.773 | 92.340 / 91.062 | 446.4 |
| IDC GateRV3 | 800.42 / 10.524 | **587.12 / 14.348 (+36.3%)** | 2.504 | **2.321 (−7.3%)** | 71.825 | 91.980 / 90.719 | 384.2 |

In `rocprofv3` on original GateRV3, a single warmed batch-16 pass dropped from
27.908 ms summed kernel time (29.570 ms GPU wall) to **20.084 ms** (**21.772 ms**
GPU wall), and batch-1 dropped from 3.233 ms (4.892 ms wall) to **3.030 ms**
(**4.695 ms** wall). Warmed GPU `run_tiled` (Even, overlap 0, batch 16, float32
output) reached **11.786 MPx/s** (714.72 ms across 3 pages) on original and
**14.801 MPx/s** (569.14 ms) on IDC; odd-shape (`79×167`) and overlap (`273×259`,
overlap 0/19) checks against Vulkan measured 81.06–81.40 dB (original) and
73.35–73.88 dB (IDC).

## Optimization log pass 3 (RDNA3 VGPR cleanup and dispatch-reducing fusions)

Targeted the actionable RDNA3 occupancy cliffs and fixed-gap dispatch overhead in
[the HIP kernel source](../../crates/pemulih-gambar-hip/hip/kernels/gaterv3/kernels.hip)
and [its forward dispatcher](../../crates/pemulih-gambar-rt/src/kernels/gaterv3/hip/forward.rs):

- **RDNA3 (`gfx11-generic`) VGPR/occupancy fix**: Added `#if defined(__GFX11__) #pragma unroll 1 #else #pragma unroll #endif`
  on the two-iteration `part` accumulation loop in `conv1x1_gemm_lds` and
  `conv3x3_halo8x8_lds`. In `llvm-readobj` on `gaterv3-0-gfx11-generic.hsaco`,
  `conv3x3_halo8x8_128` and `conv3x3_halo8x8_64` dropped from **132** to
  **103** VGPRs (back under RDNA3's 128-VGPR 2-wave threshold, `0` spills),
  `conv1x1_64x128_lds` dropped from **92** to **90** VGPRs, and
  `conv1x1_64x64_lds` dropped from **105** to **102** VGPRs (`0` spills /
  `0` scratch across all kernels on both `gfx11-generic` and `gfx12-generic`).
- **Fused `gate_pool{64,128,256}_hip` (−20 dispatches)**: Templated
  `gate_pool_hip<C, W, Chunk>` (`31–32` VGPRs, `2,048` B LDS, `0` spills) to
  fuse `local_gate{64,128,256}` with `mean_partial_dynamic_hip` using matching
  pixel chunk sizes (`64` for `C=32/64`, `32` for `C=128`, `16` for `C=256`).
- **Fused `depthwise_attention_hip` (−12 dispatches)**: Loaded the 8×8 QKV
  latent slice into a shared-memory union (`ScoresOrIn`, `36,864` B LDS, `79`
  VGPRs on `gfx11-generic`, `48` VGPRs on `gfx12-generic`, `0` spills) to run
  3×3 depthwise convolution directly before WMMA attention without a 1,536-channel
  global round-trip.
- **Fused `conv1x1_*_gate` (−12 dispatches) & `conv1x1_*_gskip` (−8 dispatches on original)**:
  Added `Epilogue::Gate` and `Epilogue::GlobalSkip` to `store_conv` across
  `conv1x1_64x128_lds`, `conv1x1_64x64_lds`, `conv1x1_32_lds`, and
  `conv1x1_48_32_lds` when consumer/overlap guards hold.

Measured medians across 3 `scripts/benchmark_hip.py hip` runs on the full-arch
build (`gfx10-1`, `gfx10-3`, `gfx11`, `gfx12`; `cargo test -p pemulih-gambar-rt --features hip`
19 passed, 0 failed):

| Checkpoint | Baseline b16 (ms / MPx/s) | Pass 2 b16 (ms / MPx/s) | Pass 3 b16 (ms / MPx/s) | Pass 3 b1 (ms) | Raw PSNR (dB) | SSIMULACRA2 mean / min | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original GateRV3 | 1,013.54 / 8.311 | 741.44 / 11.362 | **720.66 / 11.689 (+40.6% vs base)** | **3.433 (−13.4% vs base)** | 85.772 | 92.312 / 90.958 | 446.5 |
| IDC GateRV3 | 800.42 / 10.524 | 587.12 / 14.348 | **571.92 / 14.729 (+39.9% vs base)** | **2.158 (−13.8% vs base)** | 71.825 | 91.984 / 90.765 | 384.3 |

In warmed `rocprofv3` traces on original GateRV3, dispatches per pass dropped
from **351** to **299** (**−52 dispatches**):

- **Batch-16**: `19.029 ms` summed kernel time (`20.448 ms` GPU wall, `1.420 ms`
  gap) on the final pass, with a last-10-run median of `19.356 ms` kernel /
  `20.788 ms` wall / `1.432 ms` gap (vs `20.084 ms` / `21.772 ms` / `1.688 ms`
  in Pass 2).
- **Batch-1**: `2.791 ms` summed kernel time (`4.204 ms` GPU wall, `1.413 ms`
  gap) on the final pass, with a last-10-run median of `2.793 ms` kernel /
  `4.208 ms` wall / `1.415 ms` gap (vs `3.030 ms` / `4.695 ms` / `1.665 ms` in
  Pass 2).
- **Tiled & odd-shape parity vs Vulkan**: Warmed GPU `run_tiled` (Even,
  overlap 0, batch 16, float32 output) reached **12.054 MPx/s** (`698.84 ms`
  across 3 pages) on original and **14.946 MPx/s** (`563.65 ms`) on IDC;
  odd-shape (`79×167`) and overlap (`273×259`, overlap 0/19) raw PSNRs against
  Vulkan measured `81.24–81.50 dB` (original) and `73.42–74.15 dB` (IDC).

### RDNA3 / wide-GPU headwinds and next candidates

Pass 3 resolved the `conv3x3_halo8x8_{128,64}` RDNA3 128-VGPR cliff and cut the
graph from 351 to **299 dispatches** (`~1.42 ms` fixed gap on Linux ROCm). What
remains open:

1. **Remaining fixed-gap fusions (~1.42 ms across 299 dispatches, potentially higher on Windows WDDM):**
   - Fuse remaining `local_norm{32,64,128,256}` / `mean_project_split8_hip`
     consumers, the remaining standalone `global_skip` (after `add`/`conv3x3`),
     and `global_skip` → `rms` pairs where aliasing/bounds permit.
2. **Remaining RDNA3 (`gfx11-generic`) VGPR/load pressure (needs 7900 XTX for wall-clock confirmation):**
   - `conv1x1_64x64_lds` is now **102 VGPRs** on `gfx11-generic` (down from 105,
     still in the 97–120 VGPR allocation bucket vs 96 for `conv1x1_64x128_lds` at
     90 VGPRs).
   - `conv3x3_32_32_halo*` (`112` VGPRs on `gfx11-generic` vs `92` on
     `gfx12-generic`) issues 75 `global_load`s vs 39 on `gfx12-generic`; a 7900
     XTX profile is needed to tell whether the 96 MB Infinity Cache hides those
     weight reads or if a 32×2 kernel with lightweight weight staging helps on
     `gfx11`.
3. **Wide-GPU (96-CU) grid thresholds and Windows WDDM vs Linux ROCm (requires a 7900 XTX):**
   - Routing thresholds in `crates/pemulih-gambar-rt/src/kernels/gaterv3/hip/forward.rs`
     (`>= 96` blocks for `conv1x1_64x128_lds`, `>= 48` for `conv1x1_64x64_lds`,
     `>= 64` for `conv3x3_halo8x8_128`) were tuned on 32 CUs. On 96 CUs,
     64-block or 128-block grids can leave tail waves underutilized and should
     be retuned against 7900 XTX `rocprofv3` traces (alongside Linux ROCm vs
     Windows WDDM comparisons to isolate kernel time from submit overhead).
