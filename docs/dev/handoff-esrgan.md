# ESRGAN (RRDBNet) handoff

Status: export, the CUDA runtime in `fp32`, `mixed` and `fp16`, Python bindings (`EsrganModel`), and the benchmarks are done. Vulkan is done too (2026-12-17): [Vulkan port](vulkan-esrgan-span-fdat-dat2.md).

Where things stand:

- `fp16` is faster than TensorRT-RTX FP16 and libaji on all three presets, with higher SSIMULACRA2. See [the interleaved comparison](#interleaved-opt6-best-vs-aji-cuda-fp16--rtx) and [the 768 px sweep](#large-tile-sweep-tile768-overlap6496).
- The VRAM columns in those tables predate the [strip tail](#strip-tail-2026-12-15), which cut the 4x 768 px session from 1,420 to 430 MiB, and the [trunk memory pass](#trunk-memory-2026-12-16).
- The trunk is limited by GPU power, not bandwidth. See [the investigation](#trunk-bottleneck-investigation-2026-12-15) before planning more kernel work.
- User-facing options are in the [quickstart](../quickstart.md#esrgan).

The sections below are in the order the work happened, so early tables and "next step" notes are history.

## Workload

- `2x-1300`: `models/mjn/2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` (SHA-256 `15ca3c0f75f97f7bf52065bf7c9b8d602de94ce9e3b078ac58793855eed18589`), `samples/mscale/` (`lb-page-003.png`, `lb-page-004.png`, `lb-page-005.png`, all 900×1350), batch 1, tile 256, overlap 32, even tiling (`256×256`, 24 tiles/image), centered overlap.
- `4x-1300`: `models/mjn/4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` (SHA-256 `eacf8210543446f3573d4ea1625f6fc11a3b2a5e18b38978873944be146417a8`), `samples/mscale/` (900×1350), batch 1, tile 256, overlap 48, even tiling (16 px bucket → `240×224`, 35 tiles/image), centered overlap.
- `2x-2048`: `models/mjn/2x_MangaJaNai_2048p_V1_ESRGAN_95k.pth` (SHA-256 `146cd009b9589203a8444fe0aa7195709bb5b9fdeaca3808b7fbbd5538f94c41`), `samples/mscale-big/` (`watanare-test.png`, 1500×2138), batch 1, tile 256, overlap 32, even tiling (`256×256`, 70 tiles), centered overlap.
- Targets: beat ORT TensorRT-RTX FP16 on speed and fidelity, and target matching/beating `output/aji` (`aji-cuda-fp16`).

## Checkpoint and architecture

Resselt 1.4.1 loads all three checkpoints as `resselt.archs.esrgan.arch.RRDBNet`:

| Checkpoint | Net scale | Shuffle factor | Internal scale | Blocks (`num_blocks`) | Filters (`nf`) | Growth (`gc`) | Tensors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` | 2 | 2 | 4 | 23 | 64 | 32 | 702 |
| `4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` | 4 | 1 | 4 | 23 | 64 | 32 | 702 |
| `2x_MangaJaNai_2048p_V1_ESRGAN_95k.pth` | 2 | 2 | 4 | 23 | 64 | 32 | 702 |

Each `RRDB` has 3 `ResidualDenseBlock_5C` modules (`conv1..4`: `nf + k*gc -> gc` + `LeakyReLU(0.2)`, `conv5`: `nf + 4*gc -> nf`, residual `0.2 * conv5 + x`) with outer residual `0.2 * RDB3 + x`. The trunk ends with `conv_body` + `fea` shortcut, followed by `upsample_stages` nearest-2× + 3×3 conv + `LeakyReLU(0.2)` stages, `hr_conv0` + `LeakyReLU(0.2)`, and `hr_conv1`. When `shuffle_factor > 1`, input is reflect-padded to a multiple of `shuffle_factor`, pixel-unshuffled to `3 * sf^2` channels, and output is cropped to `H * scale × W * scale`.

## Package and native design

- **Package format:** Family `8` (`esrgan`), schema `1`. Section 1 stores 9 `uint32`s (`input_channels, output_channels, scale, shuffle_factor, num_blocks, num_filters, growth_channels, upsample_stages, flags`). Section 3 stores FP32 OIHW weights and biases on 256-byte boundaries. Section 4 stores the checkpoint SHA-256.
- **Native FP32 (`precision="fp32"`):** NCHW layout, strict FP32 cuDNN plans, FP32 pointwise kernels and I/O.
- **Native mixed (`precision="mixed"`):** NHWC FP16 activations and weights, FP32 biases, FP32 pointwise residuals (`* 0.2 + x`), and FP32 RGB I/O. Every convolution accumulates in FP32 by default. `direct_rdb=2` and `direct_c5=2` switch the fused trunk kernels to FP16 accumulation; see [Accumulation in `mixed`](#accumulation-in-mixed-2026-12-15).
- **Native FP16 (`precision="fp16"`):** NHWC FP16 activations and weights with FP16 convolution accumulation (`fp16_compute=true`, per-shape fallback to FP32 accumulation only if no FP16-compute plan exists), FP16 bias for fused cuDNN plans (`float_bias=false`), FP32 pointwise residuals (`rdb_residual_nhwc`, `rrdb_residual_nhwc`, `body_shortcut_nhwc`, `unpack_rgb_nhwc`), and FP16 RGB I/O.
- **Zero-copy RDB (`strided-xy fused`):** `CudnnConvGraph::new_strided` runs `conv1..4` with fused `Conv + Bias + LeakyReLU(0.2)` (`SiluFusion::LeakyReluWithBias`) reading directly from and writing directly into the `[N, hb, wb, nf + 4*gc]` (`stride_w = 192`) NHWC concatenation buffer, eliminating all dense concatenation copies. `rdb_mode` option supports `0` (auto/strided-xy), `1` (strided-x + copy), `2` (packed). `workspace_mib` (default 512) and disk plan caching (`esrgan_<key>.umplan`, `plan_schema=1`) are active.

## Initial measurements (Pass 1, before optimization)

Measured on NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB, driver 610.62), Python 3.14.5, Torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26 (`92600`), Resselt 1.4.1, ONNX 1.23.2, ONNX Runtime 1.31.1, `onnxruntime-ep-nv-tensorrt-rtx` 0.5.0. All ORT TensorRT-RTX runs disabled telemetry and fallback, registered the provider via EP device API, and verified exclusive `NvTensorRTRTXExecutionProvider` placement. Reports and renders live in `output/esrgan-baselines/<preset>/batch-1/`.

Note: `aji-cuda-fp16` and `native-*-tiled` time the whole GPU-tiled page (`aji_img_upscale` / `InferenceSession.run_tiled` with uint8 host I/O); the remaining backends time per-tile forward passes (`batch_inference_seconds`, excluding host page tiling; `native-mixed`/`native-fp16` include per-tile NumPy host transfers).

### `2x-1300` (`samples/mscale`, 3 images, 72 × `256×256` tiles total)

| Backend | Total s | Median ms/img | Avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` (reference) | 12.166 | 4025.8 | 168.97 | 0.300 | — | — | 2049.4 (+272.0) |
| `inductor` (FP16) | 6.043 | 2018.7 | 83.94 | 0.603 | 66.20 | 90.01 / 89.58 | 1763.1 |
| `rtx` (TRT-RTX FP16) | 3.685 | 1232.1 | 51.18 | 0.989 | 53.73 | 88.42 / 87.51 | 1873.3 (+234.0) |
| `aji-cuda-fp16` (GPU tiled) | 3.271 | 1089.2 | — | 1.114 | — | 89.38 / 88.83 | 1771.3 (+118.0) |
| `native-mixed` | 4.377 | 1456.7 | 60.79 | 0.833 | **68.51** | **90.12 / 89.69** | 1066.0 (+110.0) |
| `native-mixed-tiled` | 4.600 | 1585.3 | — | 0.792 | — | 90.10 / 89.70 | 1066.2 (+110.0) |
| `native-fp16` | 3.315 | 1089.7 | **46.04** | 1.100 | 55.79 | 89.29 / 88.63 | 1062.0 (+106.0) |
| `native-fp16-tiled` | 3.293 | **1085.1** | — | 1.107 | — | 89.24 / 88.65 | 1062.2 (+106.0) |

### `4x-1300` (`samples/mscale`, 3 images, 105 × `240×224` tiles total)

| Backend | Total s | Median ms/img | Avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` (reference) | 64.531 | 21293.1 | 614.58 | 0.056 | — | — | 2725.4 (+948.0) |
| `inductor` (FP16) | 25.492 | 8518.0 | 242.78 | 0.143 | 58.71 | 87.09 / 86.60 | 2115.3 (+476.0) |
| `rtx` (TRT-RTX FP16) | 14.915 | 4976.1 | 142.05 | 0.244 | 51.82 | 84.77 / 83.87 | 2039.3 (+400.0) |
| `aji-cuda-fp16` (GPU tiled) | 14.629 | 4869.4 | — | 0.249 | — | 85.84 / 85.35 | 1156.8 (+388.1) |
| `native-mixed` | 19.156 | 6384.9 | 182.44 | 0.190 | **58.96** | **87.12 / 86.53** | 1218.0 (+262.0) |
| `native-mixed-tiled` | 19.204 | 6381.2 | — | 0.190 | — | 87.09 / 86.52 | 1218.2 (+262.0) |
| `native-fp16` | 15.148 | 5044.2 | 144.27 | 0.241 | 52.16 | 85.78 / 85.32 | 1214.1 (+258.1) |
| `native-fp16-tiled` | 15.329 | 5111.7 | — | 0.238 | — | 85.86 / 85.37 | 1214.2 (+258.0) |

### `2x-2048` (`samples/mscale-big`, 1 image, 70 × `256×256` tiles)

| Backend | Total s | Avg ms/tile | Input MPx/s | PSNR (dB) | SSIMULACRA2 | Device peak MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` (reference) | 12.417 | 177.39 | 0.258 | — | — | 2049.4 (+272.0) |
| `inductor` (FP16) | 5.541 | 79.16 | 0.579 | 67.01 | 88.90 | 1781.3 (+142.0) |
| `rtx` (TRT-RTX FP16) | 3.498 | 49.98 | 0.917 | 55.08 | 87.29 | 1873.3 (+234.0) |
| `aji-cuda-fp16` (GPU tiled) | 3.029 | — | 1.059 | — | 88.14 | 940.8 (+132.0) |
| `native-mixed` | 4.174 | 59.62 | 0.768 | **69.33** | 88.85 | 1080.1 (+124.0) |
| `native-mixed-tiled` | 4.147 | — | 0.773 | — | 88.83 | 1066.2 (+110.0) |
| `native-fp16` | 3.198 | 45.69 | 1.003 | 57.87 | 87.80 | 1076.1 (+120.0) |
| `native-fp16-tiled` | 3.135 | — | 1.023 | — | 87.77 | 1062.2 (+106.0) |

## Verification commands

```powershell
# Export .ummodel packages
.\target\release\pemulih-gambar-cli.exe export models/mjn/2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth -o output/native/mjn_2x_1300.ummodel --kernel esrgan
.\target\release\pemulih-gambar-cli.exe export models/mjn/4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth -o output/native/mjn_4x_1300.ummodel --kernel esrgan
.\target\release\pemulih-gambar-cli.exe export models/mjn/2x_MangaJaNai_2048p_V1_ESRGAN_95k.pth -o output/native/mjn_2x_2048.ummodel --kernel esrgan

# Run baselines and native benchmarks
C:\Python314\python.exe scripts/benchmark_esrgan.py 2x-1300 native-fp16 --gpu-tiled --native-model output/native/mjn_2x_1300.ummodel --native-cache-dir output/esrgan-cache/fp16
C:\Python314\python.exe scripts/benchmark_esrgan.py 4x-1300 native-fp16 --gpu-tiled --native-model output/native/mjn_4x_1300.ummodel --native-cache-dir output/esrgan-cache/fp16
C:\Python314\python.exe scripts/benchmark_esrgan.py 2x-2048 native-fp16 --gpu-tiled --native-model output/native/mjn_2x_2048.ummodel --native-cache-dir output/esrgan-cache/fp16
```

## Optimization log

### Step 1 (`uint4` vectorized pointwise/residual kernels + `CUDNN_HEUR_MODE_B` tuning)

- Probed `rdb_mode=0/1/2` (`mjn_2x_1300` `256×256`: `44.32 ms` / `49.00 ms` / `63.85 ms`; `mjn_4x_1300` `240×224`: `145.64 ms` / `151.37 ms` / `183.05 ms`), confirming zero-copy `strided-xy fused` (`rdb_mode=0`) avoids massive concat copy overhead even though cuDNN `CONV_FORWARD` (`eid=47`) is faster per conv when packed (`0.0487 ms` vs `0.0683 ms` on `2x c1`, `0.1413 ms` vs `0.1882 ms` on `4x c1`).
- Stage CUDA-event breakdown (`mjn_4x_1300` `240×224`) showed `69× RDB` convs take ~85% of runtime (`~118 ms`, with `conv1..4` using implicit GEMM `eid=7` instead of Winograd), residuals ~7% (`~10 ms`), and tail ~7% (`~9.9 ms`).
- Vectorized `add_bias_nhwc`, `bias_leakyrelu_nhwc`, `rdb_residual_nhwc`, `rrdb_residual_nhwc`, `body_shortcut_nhwc` (`uint4` + `float4`) and `unpack_rgb_nhwc_*` (1 thread/pixel `uint2`), and enabled `CUDNN_HEUR_MODE_B` co-search in `plan.rs` (`PLAN_SCHEMA = 2`).
- Result (`--tag opt1` vs `rtx` / `aji-cuda-fp16` / Pass-1):
  - `2x-1300`: `native-fp16-opt1` `46.63 ms/tile`, `1.086 MPx/s`, PSNR `56.17 dB`, SSIM2 `89.25`; `native-fp16-tiled-opt1` `3.434 s` (`1.062 MPx/s`) vs `aji-cuda-fp16` `3.271 s`, `rtx` `51.18 ms/tile` (`0.989 MPx/s`, `53.73 dB`).
  - `4x-1300`: `native-fp16-opt1` `145.31 ms/tile`, `0.239 MPx/s`, PSNR `51.60 dB`, SSIM2 `85.72`; `native-fp16-tiled-opt1` `15.349 s` (`0.237 MPx/s`) vs `aji-cuda-fp16` `14.629 s`, `rtx` `142.05 ms/tile` (`0.244 MPx/s`, `51.82 dB`).
  - `2x-2048`: `native-fp16-opt1` `50.01 ms/tile`, `0.916 MPx/s`, PSNR `58.14 dB`, SSIM2 `87.79`; `native-fp16-tiled-opt1` `3.271 s` (`0.981 MPx/s`) vs `aji-cuda-fp16` `3.029 s`, `rtx` `49.98 ms/tile` (`0.917 MPx/s`, `55.08 dB`).
- Takeaway: `CUDNN_HEUR_MODE_B` tuning selected unstable/slower engines under load and `85%` of time remains cuDNN non-Winograd `conv1..4` (`eid=7`) + `conv5` + `tail`. Next step: revert `MODE_B` and implement custom Winograd `F(2×2, 3×3)` Tensor Core kernels supporting strided-xy RDB + fused residuals + fused tail.

### Optimization Step 2 (`opt2`: revert `MODE_B`, `volatile` `ldmatrix` fix, opt-in Winograd `F(2×2, 3×3)` prototype)
- Added `volatile` + `"memory"` clobber to `load_matrix_x4`/`load_matrix_x2` in `crates/pemulih-gambar-cuda/cuda/common/tensor_core.cuh` (fixed NVRTC/ptxas hoisting `ldmatrix` across `__syncthreads()`).
- Added opt-in (`winograd=1`, default `0`) Winograd `F(2×2, 3×3)` Tensor Core prototype (`crates/pemulih-gambar-cuda/cuda/kernels/esrgan/winograd.cuh`); verified synthetic parity (`786432/786432` finite), but prototype (`K_STEP=16`, 4 barriers/K) measured slower (`73.06 ms` 2x, `248.76 ms` 4x) and lower FP16 PSNR (`14.57 dB` vs `22.70 dB` on sawtooth), so kept disabled by default.
- Reverted `plan.rs` to `[MODE_A, FALLBACK]` (`PLAN_SCHEMA = 4`).
- `opt2` (`winograd=0`) benchmark results (with cache-miss tuning heat, then isolated cool `4x-1300` cache-hit):
  - `2x-1300` (`native-fp16-opt2`): `1.326s / 1.251s / 1.231s` (`52.89 ms/tile` avg, PSNR `54.79–57.82 dB`, SSIM2 `88.63–90.01`), `tiled-opt2`: `1.166s / 1.199s / 1.198s` (`3.563s`, `1.014–1.042 MPx/s`).
  - `4x-1300` (`native-fp16-opt2`): `5.248s / 5.522s / 5.771s` (`157.5 ms/tile` avg), `tiled-opt2`: `16.606s`, `tiled-opt2-cool` (cache hit): `5.130s / 5.253s / 5.201s` (`15.584s`, `0.231–0.237 MPx/s`, SSIM2 `85.21–86.72`).
  - `2x-2048` (`native-fp16-opt2`): `3.482s` (`49.75 ms/tile`), `tiled-opt2`: `3.455s` (`0.928 MPx/s`, PSNR `58.14 dB`, SSIM2 `87.79`).
- Root causes identified:
  1. `select_fastest_cudnn_plan` timing noise intermittently picked `eid=1` instead of `eid=7` on `2x` (`128×128`) RDB `conv1..4`, hurting `2x-1300` and `2x-2048`.
  2. Chained cache-miss `28s` plan tuning heats the GPU into power/thermal throttling during subsequent inference (`4x` drifted `140ms -> 165ms`).
  3. Notice `weights.rs` currently allocates Winograd weights even when `winograd=0` (`33.5 MB` -> `92.9 MB` on `2x-2048`).

### Optimization Step 3 (`opt3`: gate Winograd weight alloc, stabilize `time_cudnn_backend_plan`, stage sweep)
- `network.rs` / `mod.rs`: gated Winograd weight layout behind `with_winograd`, restoring `device_model` weight VRAM from `92.9 MB` back to `33.6 MB` when `winograd=0`.
- `cudnn_graph.rs`: warmed up candidates twice before probing and scaled repeats (`25` for `<0.25ms`, `12` for `<1ms`, `5` otherwise across `5` samples, median) + bumped `PLAN_SCHEMA = 5`.
- Stage candidate sweep (`profile_esrgan_stages`):
  - `up0`, `up1`, `hr0` cuDNN `FusedLeaky` (`eid=1`) beats `Unfused` (`eid=51`) + separate `bias_leakyrelu_nhwc` (`4x` `hr0`: `3.23ms` vs `3.29 + 1.34 = 4.63ms`).
  - `res` (`46×rdb + 23×rrdb`) takes `10.59ms` (`4x`) / `3.14–4.69ms` (`2x`), and `tail` takes `10.13ms` (`4x`, incl. `n2x=1.04ms`, `hr1=1.92ms`).
- `opt3` benchmark results (pre-warmed caches, GPU cool at `62°C` start):
  - `2x-1300`: `tiled-opt3` `1.219s / 1.216s / 1.215s` (`3.650s`, `~1.00 MPx/s`, SSIM2 `88.65–89.89`); `native-fp16-opt3` `1.325s / 1.270s / 1.326s` (`54.45 ms/tile` avg, PSNR `54.79–57.82 dB`).
  - `4x-1300`: `tiled-opt3` `5.440s / 5.499s / 5.464s` (`16.403s`, `0.221–0.223 MPx/s`, SSIM2 `85.21–86.72`); `native-fp16-opt3` `5.368s / 5.592s / 5.249s` (`154.37 ms/tile` avg, PSNR `49.17–55.79 dB`).
  - `2x-2048`: `tiled-opt3` `3.339s` (`0.960 MPx/s`, SSIM2 `87.77`, down from `3.455s`); `native-fp16-opt3` `3.503s` (`50.04 ms/tile`, PSNR `57.87 dB`, SSIM2 `87.80`).
- Next step (`opt4`): fuse `Nearest2x + upconv` into a folded `2×2` LR Tensor Core kernel + fuse `hr_conv1 (64->3) + UnpackRGB`, and measure `PageTiler` per-stage overhead (`graph_ms` `137ms` vs `tiled` `146–155ms`).

### Optimization Step 4 (`opt4`: fused Tensor Core `upconv_nearest2x_leaky_f16` + `hr_conv1_unpack_f16`/`f32`)
- Added `crates/pemulih-gambar-cuda/cuda/kernels/esrgan/tail.cuh` and wired via `network.rs`, `weights.rs`, `memory.rs`, `forward.rs`, `mod.rs` (`fast_tail=1` default, `PLAN_SCHEMA = 6`, skipping 3 cuDNN tail plans `up0`, `up1`, `hr1`):
  - `upconv_nearest2x_leaky_f16`: folds `Nearest2x + Conv3x3(64->64) + Bias + LeakyReLU(0.2)` in FP64 weights at pack time into 4 quadrants × 4 `2×2` LR taps using `m16n8k16.f32` (`swizzle32` + `cp.async`), eliminating intermediate `nearest2x_nhwc` DRAM traffic and reducing MACs 2.25×.
  - `hr_conv1_unpack_f16` / `f32`: fuses `hr_conv1(64->3)` + bias + planar NCHW crop/unpack using `m16n8k16.f32`, eliminating `tail_a` intermediate write and `unpack_rgb_nhwc`.
- Parity & stage timing (`profile_esrgan_stages`):
  - `2x-1300`: `fast vs cudnn = 60.98 dB`, `fast_tail vs fp32 = 22.70 dB`. `up+n2x`: `1.445ms -> 0.892ms`; `hr1`: `0.570ms (+ unpack) -> 0.254ms`; `tail_sum`: `2.944ms -> 2.063ms`.
  - `4x-1300`: `fast vs cudnn = 61.65 dB`, `fast_tail vs fp32 = 15.34 dB`. `up+n2x`: `4.789ms -> 3.043ms`; `hr1`: `1.778ms (+ unpack) -> 0.918ms`; `tail_sum`: `9.670ms -> 7.360ms`.
- `opt4` benchmark results (vs saved `rtx` / `aji-cuda-fp16`):
  - `2x-1300`: `tiled-opt4` `1.205s / 1.175s / 1.219s` (`3.599s`, `1.00–1.034 MPx/s`, SSIM2 `89.48–90.46`); `native-fp16-opt4` `1.229s / 1.234s / 1.236s` (`51.38 ms/tile`, PSNR `57.18–61.09 dB`, SSIM2 `89.55–90.37` — beats both `rtx` `88.42` and `aji` `89.38`!).
  - `4x-1300`: `tiled-opt4` `5.378s / 5.367s / 5.384s` (`16.129s`, `0.226 MPx/s`, SSIM2 `85.43–87.26`); `native-fp16-opt4` `5.283s / 5.468s / 4.990s` (`149.91 ms/tile`, best page `142.56 ms/tile`, PSNR `49.59–57.93 dB`, SSIM2 `85.32–87.27` — beats `rtx` `84.77` and `aji` `85.84`!).
  - `2x-2048`: `tiled-opt4` `3.087s` (`1.039 MPx/s`, SSIM2 `88.50`, down from `3.339s` `opt3`); `native-fp16-opt4` `3.103s` (`44.33 ms/tile`, PSNR `60.78 dB`, SSIM2 `88.59` — beats `rtx` `49.98 ms`/`87.29` & `aji` SSIM2 `88.14`, within `58 ms` of `aji`'s `3.029s`!).
- Next step (`opt5`): close the remaining gap & overtake `aji-cuda-fp16` across all 3 presets by attacking:
  1. `res` (`10.6 ms` on `4x`, `3.2–4.7 ms` on `2x`) + `conv5` (`38 ms` on `4x`, `12.5 ms` on `2x`) and/or `conv1..4` (`81 ms` on `4x`, `29 ms` on `2x`) — check `PageTiler` overhead AND test custom `F(4×4, 3×3)` / `m16n8k16.f16` / cuDNN `BinaryAdd` fusion / `HalfAccumulate` tuning!

### Optimization Step 5 (`opt5`: 2D-halo Direct `3×3` `StridedXyLeaky` `m16n8k16.f16` RDB `conv1..4`)
- Added `crates/pemulih-gambar-cuda/cuda/kernels/esrgan/trunk.cuh` (`direct_3x3_strided_xy_leaky_f32` / `_f16`) using a `4×16` 2D SMEM halo (`K_STEP=32` double-buffered `cp.async`), eliminating 9× redundant global reads of `cat_buf` and half-utilized `N=64` tiles for `cout=32`, and reducing startup tuned cuDNN plans from 8 to 4.
- Enabled `direct_rdb=2` (`m16n8k16.f16` accumulator) by default (`direct_rdb=0/1/2` selectable).
- Stage timings (`profile_esrgan_stages`):
  - `2x-1300`: `graph_ms = 48.51ms (cuDNN) -> 46.50ms (f32 acc) -> 39.97ms (f16 acc)` (`69×(c1..4)`: `27.56ms -> 19.82ms`; synthetic parity `23.98 dB` vs cuDNN `22.70 dB`).
  - `4x-1300`: `graph_ms = 143.41ms (cuDNN) -> 148.21ms (f32 acc) -> 128.19ms (f16 acc)` (`69×(c1..4)`: `85.81ms -> 66.78ms`; synthetic parity `15.01 dB` vs cuDNN `15.97 dB`).
- `opt5` benchmark results (vs saved `rtx` / `aji-cuda-fp16`):
  - `2x-2048`: **`tiled-opt5` `2.667s` (`1.202 MPx/s`, SSIM2 `88.40`) — 12% faster than `aji-cuda-fp16` (`3.029s`, `1.059 MPx/s`, SSIM2 `88.14`) and beats `rtx` (`49.98ms`, SSIM2 `87.29`)!** (`native-fp16-opt5`: `3.485s`, `49.78 ms/tile`, PSNR `60.78 dB`, SSIM2 `88.43` under thermal boost drop).
  - `4x-1300`: `tiled-opt5` `5.425s / 4.574s / 4.659s` (`14.658s`, best page **`4.574s` / `0.266 MPx/s`**, SSIM2 `85.22–87.27`); `native-fp16-opt5` `4.703s / 4.574s / 5.260s` (**`14.537s` total, beats `aji-cuda-fp16` `14.629s` and `rtx` `142.05 ms/tile`!** `lb-page-004` `130.68 ms/tile`, PSNR `49.62–57.90 dB`, SSIM2 `85.25–87.30`).
  - `2x-1300`: `tiled-opt5` `1.189s / 1.178s / 1.229s` (`3.596s`, SSIM2 `89.52–90.37`); `native-fp16-opt5` `1.216s / 1.177s / 1.167s` (`49.45 ms/tile`, PSNR `57.17–61.09 dB`, SSIM2 `89.56–90.42`, beating `rtx` `51.18 ms` and `aji` SSIM2 `89.38`). Note intermittent laptop thermal/power clock swings (`1725 -> ~1300 MHz`) caused `±25%` page-to-page variance (`2x-2048` `2.667s` vs `3.485s`).
- Next step (`opt6`): widen `trunk.cuh` tile from `4×16` (`M=64`) to `8×16` (`M=128`, 2× pixel reuse of `w_packed`, 17% lower halo overhead), and fuse `conv5 (192->64) + rdb_residual` / `rrdb_residual` to eliminate `conv5_buf` (`950 MB` DRAM) and 69 residual launches so every preset beats `aji-cuda-fp16` decisively even under laptop boost variance!

### Optimization Step 6 (`opt6`: `8×16` `trunk.cuh` + fused `conv64_res_f16` `conv5`/`conv_body` with `cat_buf` ping-pong)
- Upgraded `direct_3x3_strided_xy_leaky_{f32,f16}` in `crates/pemulih-gambar-cuda/cuda/kernels/esrgan/trunk.cuh` to `8×16` tiles (`128` px/CTA, `2` M16 tiles/warp, `1`-tap `smem.w` double buffer -> `3` CTAs/SM, `17%` lower halo factor, `2×` weight SMEM reuse).
- Added fused `conv64_res_{f32,f16}` (`Conv3x3(cin->64) + bias + scale * conv + residual`, optional RRDB update) for `rdb.convs[4]` (`192->64`, `scale=0.2`) and `conv_body` (`64->64`, `scale=1.0`), ping-ponging `cat_cur <-> tmp_gc_buf` with `0` extra activation VRAM and reducing startup cuDNN plans to just `2` (`stem`, `hr0`).
- Enabled `direct_c5=2` (`conv64_res_f16`) by default (`direct_c5=0/1/2` selectable); verified `0.000000` max diff vs `direct_c5=0` (`cuDNN conv5 + RdbResidualNhwc`) on both `2x-1300` and `4x-1300` while dropping `graph_ms` to **`33.41 ms` (`2x`)** and **`106.41 ms` (`4x`)**.
- `opt6` benchmark results (clean sweep across ALL THREE presets — beats `rtx`, Pass-1, AND `aji-cuda-fp16` by ~18.5–19%!):
  - `2x-1300`:
    - `tiled-opt6`: `0.897s / 0.930s / 0.839s` = **`2.666 s` (`1.367 MPx/s`, SSIM2 `89.52–90.37`)** vs `aji` `3.271 s` (`1.114 MPx/s`, SSIM2 `89.38`).
    - `native-fp16-opt6`: `0.877s / 0.887s / 0.966s` = **`2.730 s` (`37.91 ms/tile` mean, PSNR `57.17–61.09 dB`, SSIM2 `89.56–90.42`)** vs `rtx` `51.18 ms/tile`, PSNR `53.73 dB`, SSIM2 `88.42`.
  - `4x-1300`:
    - `tiled-opt6`: `4.128s / 3.883s / 3.890s` = **`11.901 s` (`0.306 MPx/s`, SSIM2 `85.22–87.27`)** vs `aji` `14.629 s` (`0.249 MPx/s`, SSIM2 `85.84`).
    - `native-fp16-opt6`: `4.001s / 4.014s / 4.032s` = **`12.047 s` (`114.74 ms/tile` mean, PSNR `49.62–57.90 dB`, SSIM2 `85.25–87.30`)** vs `rtx` `142.05 ms/tile`, PSNR `51.82 dB`, SSIM2 `84.77`.
  - `2x-2048`:
    - `tiled-opt6`: **`2.467 s` (`1.300 MPx/s`, SSIM2 `88.40`)** vs `aji` `3.029 s` (`1.059 MPx/s`, SSIM2 `88.14`).
    - `native-fp16-opt6`: **`2.420 s` (`34.565 ms/tile`, `1.325 MPx/s`, PSNR `60.78 dB`, SSIM2 `88.43`)** vs `rtx` `49.98 ms/tile`, PSNR `55.08 dB`, SSIM2 `87.29`.

## Interleaved `opt6` (`best`) vs `aji-cuda-fp16` & `rtx`

Interleaved re-runs on the final `opt6` build (`--tag best`, starting at `58°C` GPU temp) paired directly per preset against `aji-cuda-fp16` (`AJI_IMG_CUDA`, `AJI_IMG_LOAD_EVEN_TILES`, `tile=256`, `overlap=32`/`48`, identical `24` / `35` / `70` tiles per image confirmed via `aji_img_progress_fn` and `AJI_IMG_PROFILE=1`), alongside saved `rtx` (ORT TensorRT-RTX FP16) baselines.

| Preset | Backend | Total (s) | Throughput (MPx/s) | Batch-1 Tile Latency (ms/tile) | Raw PSNR (dB) | PNG vs FP32 PNG (dB) | PNG vs FP32 .npy (dB) | SSIMULACRA2 | VRAM Δ (MiB) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`2x-1300`** *(3 imgs, 72 tiles, `256×256` o32)* | **`native-fp16-tiled-best`** | **2.660** | **1.370** | — | — | **59.69** | **60.15** | **89.81** | **136.0** | 1645.7 |
| | **`native-fp16-best`** | **2.608** | **1.398** | **36.220** | **58.52** | **59.69** | **60.15** | **89.85** | **136.0** | 1645.7 |
| | `aji-cuda-fp16` *(C++ `gpu: infer`: 3.230s)* | 3.259 | 1.118 | — | — | 58.47 | 59.31 | 89.38 | 182.5 | **1629.7** |
| | `rtx` *(ORT TRT-RTX FP16, saved)* | 3.685 | 0.989 | 51.183 | 53.81 | 56.48 | 57.05 | 88.42 | 234.0 | 1873.3 |
| **`4x-1300`** *(3 imgs, 105 tiles, `240×224` o48)* | **`native-fp16-tiled-best`** | **12.847** | **0.284** | — | — | **53.63** | **53.74** | **86.24** | 322.8 | **1832.5** |
| | **`native-fp16-best`** | **12.382** | **0.294** | **117.928** | **53.61** | **53.63** | **53.74** | **86.22** | **298.0** | 1866.6 |
| | `aji-cuda-fp16` *(C++ `gpu: infer`: 15.782s)* | 15.887 | 0.229 | — | — | 53.31 | 53.55 | 85.84 | 412.5 | 1859.7 |
| | `rtx` *(ORT TRT-RTX FP16, saved)* | 14.915 | 0.244 | 142.047 | 52.35 | 53.01 | 53.24 | 84.77 | 400.0 | 2039.3 |
| **`2x-2048`** *(1 img, 70 tiles, `256×256` o32)* | **`native-fp16-tiled-best`** | **2.816** | **1.139** | — | — | **60.52** | **60.75** | **88.40** | 155.1 | 1719.7 |
| | **`native-fp16-best`** | **2.426** | **1.322** | **34.661** | **60.78** | **60.52** | **60.75** | **88.43** | **136.0** | 1677.6 |
| | `aji-cuda-fp16` *(C++ `gpu: infer`: 3.196s)* | 3.224 | 0.995 | — | — | 59.41 | 60.08 | 88.14 | 200.9 | **1676.5** |
| | `rtx` *(ORT TRT-RTX FP16, saved)* | 3.498 | 0.917 | 49.978 | 55.08 | 56.85 | 57.29 | 87.29 | 234.0 | 1873.3 |

Measurement notes:
- `Batch-1 Tile Latency` is measured only via synchronized individual batch-1 tile calls (`native-fp16-best`, `rtx`), never estimated by dividing end-to-end tiled runtime.
- `Raw PSNR` compares pre-quantization float outputs against `fp32/*.npy` (peak = `1.0`). Because `aji_img_upscale` only outputs `uint8_t` buffers (`output/aji/aji_image.h`), PNG PSNR against `fp32/*.png` and `fp32/*.npy` is included across all backends.
- Python `ctypes` call overhead for `aji-cuda-fp16` is `<1 ms` (`AJI_IMG_PROFILE=1` `gpu: infer` accounts for ~99% of `aji_img_upscale` time). `native-fp16-tiled-best` beats even AJI's internal `gpu: infer` timer on all three presets (`0.570s` faster on `2x-1300`, `2.935s` faster on `4x-1300`, `0.380s` faster on `2x-2048`), with higher PNG PSNR (`+0.32` to `+1.22 dB`), higher SSIMULACRA2 (`+0.26` to `+0.43`), and lower working-set `VRAM Δ` (`45.8` to `89.7 MiB` less).

## Large-tile sweep (`tile=768`, `overlap=64`/`96`)

Interleaved re-runs (`--tile 768`, proportional `2×` overlap `64` for `2x-*` and `96` for `4x-1300`, outputs under `output/esrgan-baselines-768/`) compared against matching `tile=768` Torch CUDA `fp32` references (important on `2x-*` because `shuffle_factor=2` zero-padded border RF shifts dense-screentone FP32 outputs by `28.4–36.8 dB` between `tile=256` and `tile=768`). (Note: `tile=1024` fits on `2x-1300`/`2x-2048` in `pemulih-gambar-rt` and on all 3 presets in `aji-cuda-fp16`, while `4x-1300` at `tile=1024` exceeded 4 GiB because of two full-resolution `[4H, 4W, 64]` tail buffers. The [strip tail](#strip-tail-2026-12-15) removed those.)

| Preset | Backend | Total (s) | Throughput (MPx/s) | Batch-1 Tile Latency (ms/tile) | Raw PSNR (dB) | PNG vs FP32 PNG (dB) | PNG vs FP32 .npy (dB) | SSIMULACRA2 | VRAM Δ (MiB) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`2x-1300`** *(3 imgs, 12 tiles, `720×496` o64)* | **`native-fp16-tiled-t768`** | **2.251** | **1.619** | — | — | **59.89** | **60.35** | **89.81** | 436.0 | 1148.3 |
| | **`native-fp16-t768`** | **2.155** | **1.691** | **179.581** | **58.84** | **59.89** | **60.35** | **89.81** | 436.0 | 1148.3 |
| | `aji-cuda-fp16-t768` *(C++ `gpu: infer`: 2.827s)* | 2.845 | 1.281 | — | — | 58.36 | 59.20 | 89.35 | **368.5** | **1018.3** |
| | `rtx-t768` *(ORT TRT-RTX FP16)* | 2.843 | 1.282 | 236.882 | 53.75 | 56.43 | 57.01 | 88.44 | 570.0 | 1282.3 |
| **`4x-1300`** *(3 imgs, 12 tiles, `736×512` o96)* | **`native-fp16-tiled-t768`** | **9.376** | **0.389** | — | — | **54.09** | **54.21** | **86.30** | 1584.0 | 2296.3 |
| | **`native-fp16-t768`** | **9.082** | **0.401** | **756.818** | **54.22** | **54.09** | **54.21** | **86.28** | 1584.0 | 2296.3 |
| | `aji-cuda-fp16-t768` *(C++ `gpu: infer`: 12.139s)* | 12.200 | 0.299 | — | — | 53.26 | 53.49 | 85.84 | **1134.5** | **1784.3** |
| | `rtx-t768` *(ORT TRT-RTX FP16)* | — | — | — | — | — | — | — | — | OOM (`570 MB`) |
| **`2x-2048`** *(1 img, 9 tiles, `768×544` o64)* | **`native-fp16-tiled-t768`** | **1.853** | **1.731** | — | — | **60.41** | **60.65** | **88.49** | 494.0 | 1206.3 |
| | **`native-fp16-t768`** | **1.959** | **1.637** | **217.649** | **60.64** | **60.41** | **60.65** | **88.50** | 494.0 | 1206.3 |
| | `aji-cuda-fp16-t768` *(C++ `gpu: infer`: 2.477s)* | 2.492 | 1.287 | — | — | 59.31 | 59.98 | 88.24 | **404.5** | **1054.3** |
| | `rtx-t768` *(ORT TRT-RTX FP16)* | 2.489 | 1.289 | 276.542 | 54.99 | 56.76 | 57.20 | 87.23 | 634.0 | 1346.3 |

Takeaways at `tile=768`:
- `native-fp16-tiled-t768` speeds up **+18% on `2x-1300`** (`2.660s → 2.251s`), **+37% on `4x-1300`** (`12.847s → 9.376s`, cutting `3.47s`), and **+52% on `2x-2048`** (`2.816s → 1.853s`) over `tile=256`.
- `native-fp16-tiled-t768` beats `aji-cuda-fp16-t768` (wall and `gpu: infer`) on every preset (`2.251s` vs `2.827s`, `9.376s` vs `12.139s`, `1.853s` vs `2.477s`), while `rtx` OOMs during engine creation on `4x-1300`.
- `aji-cuda-fp16` uses lower `VRAM Δ` (`1134.5 MiB` vs `1584.0 MiB` on `4x-1300`), which the [strip tail](#strip-tail-2026-12-15) has since addressed.

## Trunk bottleneck investigation (2026-12-15)

No kernel changed. This records why DAT2-style bandwidth work does not transfer, and what does help.

The RTX 3050 Laptop is power-capped in the trunk (clock-limit reason `0x4`, about 72 W). On random data SM clocks fall from about 1,900 to 1,575-1,690 MHz. Benchmark kernels with random data: constant data made `conv5` look 15-20% faster. At 1.6 GHz the 4x `conv5` floor is about 0.45 ms against 0.56 ms measured (about 82% of peak).

Microbenchmarks of `trunk.cuh` at 240x224 and 128x128. Variants marked * were checked bit-identical to the shipped kernels:

| Change | Result |
| --- | --- |
| `(pix >> 1) & 3` smem swizzle (the current `pix & 3` has bank conflicts) | 0-1% |
| 12x16 and 16x16 tiles * | within noise, or slower |
| 3 weight taps per barrier | slower for `conv5`, mixed for `conv1..4` |
| Next-stage pixels loaded across six taps * | about 2% on `conv1..4`, `conv5` 4-6% slower |
| 16x16 tiles + spread loads + `__launch_bounds__(256, 2)` on `conv1..4` * | 2-5%; not adopted, it halves the block count and would idle wide GPUs |
| Three weight buffers | `conv5` about 25% slower |
| One contiguous plane per 32 channels (constant data only, output not checked) | about 7% on the trunk at 240x224, 3% at 128x128 |

### Tile size and overlap

Single-image `run_tiled`, `fp16`, median of 3. PSNR is 8-bit output against a `mixed` run with 768 px (4x) or 1024 px (2x) tiles and 128 px overlap; it is not the FP32 reference. Memory is the session estimate without the tiling arena.

| Preset | Tile / overlap | Time (s) | Speedup | Memory (MiB) | PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `4x-1300` | 256 / 48 (preset) | 3.715 | 1.00x | 279 | 56.69 |
| | 256 / 32 | 3.041 | 1.22x | 326 | 54.71 |
| | 256 / 16 | 2.724 | 1.36x | 294 | 47.01 |
| | 384 / 48 | 2.993 | 1.24x | 580 | 57.41 |
| | 512 / 48 | 2.781 | 1.34x | 1,017 | 57.62 |
| | 768 / 48 | 2.631 | 1.41x | 1,417 | 57.55 |
| `2x-1300` | 256 / 32 (preset) | 0.812 | 1.00x | 130 | 36.80 |
| | 768 / 32 | 0.677 | 1.20x | 404 | 60.35 |
| | 1024 / 32 | 0.636 | 1.28x | 709 | 60.87 |
| `2x-2048` | 256 / 32 (preset) | 2.338 | 1.00x | 130 | 32.38 |
| | 768 / 64 | 1.829 | 1.28x | 484 | 53.32 |
| | 768 / 32 | 1.675 | 1.40x | 632 | 48.51 |

Low 2x PSNR at small tiles is the known dense-screentone shift with tile size, not a precision error.

The memory column predates the strip tail below.

## Strip tail (2026-12-15)

The fused tail (`fast_tail=1`, `nf = 64`, `mixed` and `fp16`) no longer holds full-resolution features. `forward_tail_strips` runs `upconv -> hr_conv0 -> hr_conv1 + unpack` over short windows of body rows.

- The body output overwrites `fea`. Both strip buffers then live in the dead trunk buffers (`rrdb`, `cat`, `tmp`), so the tail normally adds no memory. `MIN_STRIP_ROWS` (32 then, 16 now) can extend the arena for short tiles.
- Every window has the same height and the last one is shifted up to end at the bottom edge. One cuDNN `hr_conv0` plan therefore serves all strips. Windows keep two body rows of halo on each interior side (`tail_strips` in `network.rs`, with a unit test).
- Each image of a batch runs its tail separately, so the strip buffers do not grow with batch size.
- `fp32`, `winograd=1`, `fast_tail=0`, and models with `nf != 64` keep the old full-size tail.

Device memory used by a session after one `run_tiled` page (`fp16`, includes weights, staging, and page buffers):

| Preset | Tile / overlap | Before (MiB) | After (MiB) |
| --- | --- | ---: | ---: |
| `4x-1300` | 256 / 48 | 288 | 132 |
| | 512 / 48 | 1,020 | 326 |
| | 768 / 48 | 1,420 | 430 |
| `2x-1300` | 256 / 32 | 132 | 84 |
| | 768 / 32 | 406 | 162 |
| `2x-2048` | 256 / 32 | 132 | 86 |
| | 768 / 64 | 490 | 182 |

Three interleaved runs per build, median page time: `4x` 3.79 -> 3.86 s at 256 px and 2.71 -> 2.73 s at 768 px; `2x-1300` 0.824 -> 0.837 s and 0.686 -> 0.701 s. A 900x1350 page now also fits as a single 4x tile on the 4 GiB card (2.53 s, 1,410 MiB).

`tile=768` benchmark (`native-fp16-tiled-strips`): SSIMULACRA2 means are unchanged from `native-fp16-tiled-t768` on all three presets (86.30, 89.81, 88.49).

Outputs are bit-identical to the previous build when cuDNN picks the same plan. Plan tuning is timing-based, so a fresh plan cache can select a different engine and change `fp16` and `mixed` outputs at the 55-69 dB level. The previous build does this too: over ten fresh caches per build, both produced the same two outputs. Share one plan cache when comparing builds.

## Accumulation in `mixed` (2026-12-15)

`mixed` defaults to `direct_rdb=1` and `direct_c5=1` (FP32), `fp16` to 2 and 2 (FP16). From Step 5 until this change both modes used 2 / 2, so any `mixed` result from Step 5 on without explicit options had FP16 accumulation in the trunk. Three 256x256 crops of `lb-page-003.png`, median batch-1 call, PSNR against native `fp32`:

| Precision | `direct_rdb` / `direct_c5` | `2x-1300` | `4x-1300` |
| --- | --- | ---: | ---: |
| `fp16` | 2 / 2 (default) | 36.6 ms, 62.39 dB | 127.7 ms, 56.20 dB |
| `fp16` | 1 / 1 | 48.4 ms, 63.36 dB | 184.2 ms, 59.94 dB |
| `mixed` | 2 / 2 | 38.2 ms, 67.68 dB | 132.0 ms, 58.59 dB |
| `mixed` | 1 / 1 (default) | 51.5 ms, 73.09 dB | 186.8 ms, 63.99 dB |

The default matches the other families, where `mixed` means FP32 accumulation, and costs 35-40% more time than 2 / 2. It matters most on the 2x 2048p model: on one 256x256 tile, 1 / 1 gives 53.4 dB against Torch FP32 and 2 / 2 gives 47.8 dB (Torch FP16: 53.1 dB).

All 14 MangaJaNai checkpoints in `models/mjn/` export and run one 256x256 tile in `fp32`, `mixed`, and `fp16`.

## Trunk memory (2026-12-16)

Three changes to the default `fp16` and `mixed` path:

- **One copy of each weight.** Filters packed for the direct kernels no longer also keep the cuDNN copy: 63.9 to 32.1 MiB. `winograd=1` still keeps both.
- **Shared growth channels.** With `direct_c5`, trunk features are planes of 32 channels. Two 64-channel residual buffers take turns and share one set of 128 growth channels. `direct_c5=0` keeps the interleaved 192-channel buffer, because cuDNN reads it.
- **No stored first-layer features.** `fea_buf` is one of the two residual buffers, and `stem` runs again before `conv_body`.

`MIN_STRIP_ROWS` went from 32 to 16, since the old floor set the peak for small 2x tiles.

Session buffers (`buffer_bytes`: weights, activations, staging), batch 1, `fp16`:

| Model | Input | Before (MiB) | After (MiB) |
| --- | --- | ---: | ---: |
| `4x-1300` | 240x224 | 121.6 | 70.2 |
| | 704x480 | 426.7 | 271.2 |
| `2x-1300` | 256x256 | 83.8 | 44.0 |
| | 768x768 | 224.8 | 139.0 |

Speed is unchanged within noise on 256 px tiles. Fastest of four interleaved host-call medians, original build against shared growth: `4x` 704x480 646 -> 628 ms in `fp16` and 942 -> 918 ms in `mixed`. The stem rerun and the shorter strips add no measurable time. The 3-7% from the constant-data plane test did not appear.

Output check for shared growth: eight cases with eight fresh plan caches each, and 61 of 64 outputs were byte-identical to one the original build also produces. The build changes the plan-cache key, so compare sets of outputs rather than single runs. Page-crop PSNR against native `fp32` is 63.28 dB (2x) and 58-59 dB (4x) in both builds. `profile_esrgan_stages` prints only 15-24 dB for `fp16` because of its synthetic input; the original build does the same.

## Future optimization candidates

0. ~~Share the growth channels between the two concat buffers~~: done in the [trunk memory pass](#trunk-memory-2026-12-16).
1. **Replace the last 2 cuDNN plans (`stem`, `hr0`) with native Tensor Core kernels:** Only `conv_first` (`stem`) and `hr_conv0` (`hr0`) still use cuDNN (`plans: 101–158 ms` at startup). Replacing `hr_conv0` (`64→64 + LeakyReLU`) and `conv_first` (`3→64` / `12→64`) with custom `trunk.cuh` / `tail.cuh` kernels removes cuDNN graph tuning/plan-cache state altogether.
2. **Winograd `F(4×4, 3×3)` (or FP32-accumulated `F(2×2, 3×3)`) trunk kernels:** Current `trunk.cuh` executes direct `3×3` convolutions (`9` MMA taps per `K32`). A higher-tile `F(4×4, 3×3)` Winograd kernel with fused transform + strided-xy RDB could reduce trunk arithmetic by `2.25×` once tile reuse amortizes the `__syncthreads()` cost that slowed the Step-2 `winograd.cuh` prototype, while keeping FP32 MMA accumulation where needed to protect FP16 PSNR.
3. ~~Barrier reduction and multi-tap weight staging in `trunk.cuh`~~: tested in the [bottleneck investigation](#trunk-bottleneck-investigation-2026-12-15) and not worth it.
4. **Batched multi-tile scheduling (`batch = 2` / `4`) & dual-stream overlap inside `PageTiler`:** Batch-1 GPU tiling currently leaves a `~390 ms` gap on `2x-2048` (`2.816s` tiled vs `2.426s` per-tile) and `~465 ms` on `4x-1300` (`12.847s` tiled vs `12.382s` per-tile). Given `136–323 MiB` `VRAM Δ` headroom on 4 GiB GPUs, running `batch = 2` / `4` inside `PageTiler` (or overlapping crop/feather/D2H with the next tile batch) can improve SM utilization on `240×224` tiles and shrink end-to-end page overhead.
5. **High-res `4x` tail fusion (`upconv` + `hr0` + `hr1`):** On `4x-1300`, tail output resolution reaches `960×896` (`tail_sum = 7.36 ms/tile` in Step 4). Unrolling/widening `upconv_nearest2x_leaky_f16` across quadrants to cut per-quadrant `cp_async_wait<0>()` + `__syncthreads()` barriers, or fusing `hr_conv0` directly into `hr_conv1_unpack`, targets `4x` tail DRAM bandwidth directly.
6. **Optional selective FP32 accumulation in `conv_body` / `hr_conv0` / `hr_conv1`:** Enabling FP32 accumulation selectively in `conv64_res_f32` for `conv_body` or tail `hr_conv1_unpack_f32` (`direct_rdb=2` + selective tail FP32) is an easy accuracy/speed knob if near-`native-mixed` PSNR (`~59–69 dB`) is wanted without touching `conv1..4` `m16n8k16.f16` throughput.
