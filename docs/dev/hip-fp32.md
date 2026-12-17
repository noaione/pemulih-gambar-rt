# HIP FP32 reference path

Status: implemented and runtime-validated for all 11 HIP model families on the
RX 9060 XT (gfx1200): ESRGAN, SPAN, SMoSR, GateRV3, MoSR (v2/L/T), MoESR,
FiGSR, GFISRv2, FDAT (M 2x/4x, XL 4x), DAT2, and GateRV2. The existing
FP16/mixed paths are unchanged; the CUDA FP32 NCHW/cuDNN/cuBLASLt paths remain
available for CUDA.

## Design

FP32 sessions use FP32 NumPy host I/O (`float32` NCHW RGB) and NHWC FP32
activations throughout. All arithmetic, weights, activations and accumulation
are FP32; there is no TF32/FP16 fallback. Graph capture and the shared HIP page
walker work the same way as in half precision.

Shared helpers in `crates/pemulih-gambar-hip/hip/common/fp32.hpp` provide:

- `pgrt_f32_gemm`: tiled row-major `out = in * weight^T + bias`, with optional
  accumulation and pointwise activation.
- `pgrt_f32_conv_nhwc`: direct same-padding stride-1 NHWC convolution with
  OHWI weights (`[cout][kh*kw][cin/groups]`), support for groups, bias and
  pointwise activation.
- `pgrt_f32_depthwise`: direct depthwise convolution with bias/activation.

Each family includes a `fp32.hip` from both its WMMA `kernels.hip` and its
scalar `kernels_gfx10.hip`, so the FP32 path works with generic gfx11, gfx12
and gfx10 builds as well as `PGRT_HIP_VARIANT=no-matmul` targets. The common
scalar kernels are intentionally reference-quality: exact FP32 activations and
attention, no half intermediate storage, and no precision trade-offs for speed.
`build.rs` recursively watches `hip/` so edits to included `fp32.hip` and
header files trigger recompilation of embedded code objects.

Family specifics:

- **ESRGAN**: `pack_f32_weights` repacks OIHW weights to OHWI FP32 in
  `esrgan/weights.rs`; source (unpadded) package weights are used. Custom
  `esrgan/fp32.hip` kernels cover pack/unpack, copy, residuals, RRDB updates,
  adds and nearest-2x; body convs use the shared FP32 kernels.
- **SPAN**: raw OHWI FP32 weights from `Network::source()` and a 4-byte-lane
  arena (288 channels); `span/fp32.hip` supplies RGB pack, gate, mix and
  shuffle.
- **SMoSR**: requires schema 2 packages (`SMoSR FP32 requires a schema 2
  package`); uses raw FP32 weights and a 312-channel 4-byte arena;
  `smosr/fp32.hip` supplies gate, concat and shuffle kernels.
- **GateRV3**: Flattens graph operations into `#[repr(C)] F32Op` descriptors
  uploaded to device memory; `gaterv3/fp32.hip` ports the CUDA FP32 kernels,
  with conv biases fused in generic conv except for the dedicated 32→32 3×3
  kernel. FP32 weights live at 2× schedule offsets; the arena uses 4-byte
  lanes. Original and IDC packages are supported.
- **MoSR**: `pack_f32_weights` OIHW→OHWI; custom NHWC FP32 arena and
  `mosr/fp32.hip` kernels; `mosr`, `mosr-l` and `mosr-t` all run finite.
- **MoESR**: schema 1 packages store dense convolution weights as FP16, so
  `Network::fp32()` widens them to FP32 (`pack_fp32_weights`); the FP32 path
  therefore hits the same ~85 dB accuracy ceiling as the other schema 1
  backends. `moesr/fp32.hip` supplies the family kernels and generic conv.
  Schema 2 FP32 dense-weight export is not implemented.
- **FiGSR**: uses `source_net.clone()` raw weights, scales feature buffer
  sizes by 4 bytes while keeping FFT buffers FP32/complex; `figsr/fp32.hip`
  supplies pointwise/spectral kernels and generic conv (including grouped
  `fpe`).
- **GFISRv2**: `gfisrv2/fp32.hip` supplies pack, input bias/RMS, expand/split,
  branch depthwise, scale/post-RMS/gate, residual/RMS, SiLU, tail add and RGB
  shuffle; existing f32 spectral kernels `gfisrv2_pack_rms_fft_f32`,
  `gfisrv2_spectral_dw_f32` and `gfisrv2_spectral_proj_unpack_f32` in
  `gfisrv2/common.hpp` are reused. The feature arena uses 4-byte lanes and
  keeps `projected` when fusion is disabled. An intermediate bug where the
  residual/RMS kernel wrote to the norm buffer instead of the projected buffer
  was fixed during bring-up.
- **FDAT**: `layout::Network::pack(..., false)` stores all weights FP32
  (including the four-phase 3×3 form of transposed upsamplers);
  `fdat/fp32.hip` supplies pack/unpack, sums, LayerNorm/RMS residual,
  depthwise, channel map, Gram/softmax/apply, spatial attention and shuffle
  kernels. Generic FP32 conv/GEMM cover the dense layers. The FP32 arena
  allocates separate `up0`/`up0_raw` and `up1`/`up1_raw` buffers.
- **DAT2**: uses `NetworkLayout::build(false)` FP32 weights; dense convs are
  KRSC OHWI, linears are `[cout][cin]`. Interleaved FP32 QKV uses a 576-channel
  stride; spatial attention uses an online-softmax window kernel with shared K
  and V chunks (kept under 64 KiB LDS); SGFN gate uses a 4×8 tile; channel
  Gram/apply, channel map, interaction, depthwise, LayerNorm, shuffle, strip
  upsamplers and unpack kernels live in `dat2/fp32.hip`. Exact GELU avoids the
  tanh-fit accuracy ceiling of the CUDA FP32 path.
- **GateRV2**: package schema 1 already stores every parameter FP32;
  `hip_weights::pack_weights(..., fp32=true)` uploads all transformed
  parameters as FP32 and skips the FP16 buffer. `gaterv2/fp32.hip` supplies
  input/output RGB convolution with reflection padding/crop, pixel norms
  (modes 0–3), local gate, inception gate, attention gate and shuffle-concat;
  existing `pool_project`, `attention_prepare` and `attention_reduce` FP32
  kernels are reused with generic FP32 conv/GEMM. The arena layout is
  parameterized by element size (4 bytes in FP32).

## Validation

Small-input parity against the Torch FP32 reference (TF32 disabled) or stored
Torch FP32 tiles:

- ESRGAN: 129.9 dB vs stored Torch FP32 tile.
- SPAN: 131.2 dB vs stored Torch FP32 tile.
- SMoSR: 130.8 dB vs stored Torch FP32 tile.
- GateRV3: 152.6 dB (original) / 138.2 dB (IDC) vs stored Torch FP32 tiles.
- GFISRv2: 115.8 dB (16×16) / 115.2 dB (17×23) vs Torch FP32.
- FDAT-M 2x: 126.7 dB (16×16) / 126.7 dB (17×23) vs Torch FP32.
- DAT2: 130.6 dB (16×16) / 131.4 dB (17×23) vs Torch FP32.
- GateRV2: 141.5 dB (32×32) / 141.0 dB (45×53) vs Torch FP32.
- ESRGAN, SPAN, SMoSR, GateRV3, MoSR/MoSR-L/MoSR-T, MoESR, FiGSR, GFISRv2,
  FDAT and DAT2 FP32 outputs were all finite; batch-2, odd-shaped inputs and
  `run_tiled` page smoke tests with even/centered overlap passed for FDAT,
  DAT2, GateRV2 and GFISRv2.
- MoESR schema 1 is limited by FP16 dense weights to roughly 85 dB; FiGSR and
  MoSR/HIP mixed comparisons are covered by the official stress runs below.
- The benchmark suite's full stress set (black/gray/white/checkerboard,
  border impulses, noise, sample crops, rectangles) passes with finite outputs
  for each family's FP32 candidate (see per-family reports).

## Benchmarks on RX 9060 XT (gfx1200)

Reference runs are the existing completed Torch ROCm FP32 baselines; candidate
runs use `hip-fp32` with `--tag final` (and `--native-model` for the exported
package), or `scripts/benchmark_hip.py hip --precision fp32` for GateRV3. All
GPU benchmarks were run sequentially. Device background before setup was
57.2 MiB (`57.1` MiB for the original GateRV3 Torch run). Peak VRAM is
device-wide AMDGPU sysfs usage, with memory above background in parentheses.

Reports are under `output/hip/*-baseline/.../hip-fp32-final/report.json`, plus
`output/hip/hip-fp32/report.json` (GateRV3 original) and
`output/hip/idc/hip-fp32/report.json` (GateRV3 IDC).

| Model | Batch | Torch total (s) | Torch MPx/s | Torch ms/tile | Torch VRAM MiB (+bg) | HIP FP32 total (s) | HIP FP32 MPx/s | HIP FP32 ms/tile | Raw PSNR dB | SSIM2 mean / min | HIP FP32 VRAM MiB (+bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| GateRV3 original | 16 | 4.482 | 1.880 | 33.38 | 1,356.8 (1,299.6) | 5.087 | 1.656 | 15.08 | 149.94 | 95.21 / 93.66 | 652.8 (595.6) |
| GateRV3 IDC | 16 | 3.650 | 2.308 | 16.56 | 1,092.7 (1,035.5) | 3.724 | 2.262 | 9.64 | 133.28 | 93.94 / 92.65 | 530.4 (473.3) |
| SPAN 2x | 1 | 2.084 | 6.583 | 7.24 | 578.6 (521.4) | 9.343 | 1.469 | 32.44 | 131.83 | 90.32 / 89.30 | 321.7 (264.5) |
| SMoSR | 1 | 1.897 | 7.233 | 7.84 | 527.4 (470.2) | 8.861 | 1.549 | 36.62 | 130.43 | 90.19 / 89.17 | 331.9 (274.7) |
| ESRGAN 2x-1300 | 1 | 3.406 | 1.070 | 47.31 | 574.3 (517.1) | 20.688 | 0.176 | 287.33 | 127.02 | 91.68 / 91.48 | 474.3 (417.1) |
| ESRGAN 4x-1300 | 1 | 18.159 | 0.201 | 172.94 | 911.9 (854.7) | 99.221 | 0.037 | 944.97 | 122.03 | 88.85 / 88.61 | 844.3 (787.1) |
| ESRGAN 2x-2048 | 1 | 3.322 | 0.965 | 47.45 | 541.3 (484.1) | 20.093 | 0.160 | 287.04 | 127.26 | 90.97 / 90.97 | 474.3 (417.1) |
| MoSR | 1 | 13.226 | 0.367 | 551.08 | 1,771.1 (1,713.9) | 29.510 | 0.165 | 1,229.57 | 135.24 | 89.09 / 87.76 | 1,122.0 (1,064.8) |
| MoSR-L | 1 | 25.657 | 0.189 | 1,069.02 | 1,756.7 (1,699.5) | 59.157 | 0.082 | 2,464.86 | 134.29 | 88.77 / 87.57 | 1,124.0 (1,066.8) |
| MoSR-T | 1 | 2.280 | 2.132 | 94.99 | 1,313.1 (1,255.9) | 4.855 | 1.001 | 202.29 | 127.42 | 91.33 / 90.29 | 847.9 (790.7) |
| MoESR | 2 | 15.439 | 0.236 | 198.87 | 1,180.8 (1,123.6) | 58.397 | 0.062 | 810.50 | 85.59 | 87.45 / 87.25 | 969.3 (912.1) |
| GateRV2 | 16 | 4.413 | 2.093 | 30.10 | 1,237.2 (1,180.0) | 4.638 | 1.991 | 9.55 | 137.84 | 92.32 / 92.29 | 711.0 (653.8) |
| FiGSR | 1 | 13.764 | 0.997 | 56.88 | 638.9 (581.6) | 69.673 | 0.197 | 287.90 | 97.76 | 90.20 / 89.04 | 436.2 (379.0) |
| GFISRv2 | 2 | 7.727 | 0.472 | 95.77 | 1,003.8 (946.5) | 32.380 | 0.113 | 450.98 | 72.66 | 88.02 / 86.80 | 890.5 (833.3) |
| FDAT-M 2x | 1 | 18.929 | 0.725 | 65.73 | 707.1 (649.9) | 22.695 | 0.605 | 78.80 | 137.34 | 90.63 / 89.58 | 412.4 (355.2) |
| FDAT-M 4x | 1 | 27.460 | 0.177 | 286.05 | 1,124.3 (1,067.1) | 30.864 | 0.157 | 321.50 | 116.60 | 88.46 / 86.96 | 816.4 (759.2) |
| FDAT-XL 4x | 1 | 126.597 | 0.038 | 1,318.72 | 1,492.5 (1,435.3) | 168.638 | 0.029 | 1,756.64 | 130.18 | 88.71 / 87.75 | 1,124.8 (1,067.6) |
| DAT2 4x | 1 | 143.492 | 0.034 | 1,494.70 | 2,043.8 (1,986.6) | 93.420 | 0.052 | 973.13 | 131.62 | 88.84 / 87.77 | 1,154.0 (1,096.8) |

Key observations across the full benchmark suite:

- **Fidelity**: Non-spectral FP32-weight families achieve 116.6–149.9 dB pooled raw PSNR against Torch FP32 (e.g. GateRV3 original `149.94 dB` / per-image `150.02`, `151.87`, `148.55 dB`; GateRV2 `137.84 dB`; FDAT-M 2x `137.34 dB`; MoSR `135.24 dB`; DAT2 4x `131.62 dB`), with SSIMULACRA2 mean `88.46–95.21`. MoESR (`85.59 dB`) remains bounded by its schema 1 FP16 dense conv weights.
- **Spectral sensitivity on flat tiles**: GFISRv2 achieves `127.70 dB` (`lb-page-003`) and `122.89 dB` (`lb-page-004`) and `112.9–122.5 dB` on textured stress tiles, but `lb-page-005` drops to `67.89 dB` (`max_abs = 0.011189`, matching the `white` stress tile's `60.29 dB` / `0.011189`), pulling the pooled PSNR to `72.66 dB` (`SSIM2 88.02 / 86.80`). FiGSR similarly scores `111.60` / `114.88 dB` on the first two pages and `93.20 dB` (`max_abs = 0.008802`) on `9798855444216.jpg`. Constant/flat tiles have near-zero energy in AC FFT bins, where tiny FP32 FFT/FMA rounding differences are amplified by spectral RMSNorm (`eps = 1e-6`).
- **Speed and memory**: Peak device VRAM is lower than Torch ROCm FP32 on every single model (e.g. DAT2 `1,154` vs `2,044 MiB`, MoSR `1,122` vs `1,771 MiB`, GateRV3 `653` vs `1,357 MiB`). Despite using unoptimized scalar FP32 conv/GEMM kernels, HIP FP32 beats Torch FP32 in batch-1 tile latency on GateRV3 (`15.08` vs `33.38 ms/tile`, IDC `9.64` vs `16.56`), GateRV2 (`9.55` vs `30.10 ms/tile`), and DAT2 4x (`973.13` vs `1,494.70 ms/tile`, `1.54×` faster overall).

## Pass 3 optimization (shared FP32 sweep)

- Reworked `pgrt_f32_gemm` and `pgrt_f32_conv_nhwc` shared-memory loads to be
  coalesced (`ki = v & 15, mi/ni = v >> 4` so 16 consecutive threads read 16
  contiguous channels), switched thread accumulation to a conflict-free striped
  mapping (`m = tm + i*16`, `n = tn + j*16`), and kept the 64x32 block tile with
  4x2 register accumulators. Depthwise conv now processes four contiguous
  channels per thread with `float4` input/output when alignment permits,
  removing repeated coordinate arithmetic and scalar channel stores.
- FiGSR FP32 grouped `fpe` (groups == cin == cout == 16) now dispatches to the
  shared depthwise kernel instead of `pgrt_f32_conv_nhwc` (previously 1/512
  lane utilization).
- Measured on RX 9060 XT (sequential runs, same pages):
  - SPAN 2x FP32: 32.44 → **24.82 ms/tile** (-23.5%), batch-1 total 9.343 →
    7.149 s, peak VRAM unchanged 264.5 MiB above background.
  - ESRGAN 2x-1300 FP32: 287.33 → **195.69 ms/tile** (-31.9%), batch total
    20.688 → 14.089 s, peak VRAM unchanged 417.1 MiB above background.
  - Reports: `output/hip/span-baseline/span-2x/batch-1/hip-fp32-p3-fp32/report.json`,
    `output/hip/esrgan-baseline/2x-1300/batch-1/hip-fp32-p3-fp32/report.json`.
    Small-input FP32 probes for GateRV3, MoSR, GFISRv2 and FiGSR (including the
    fpe depthwise path) are finite and match previous value ranges.
- Still deferred to Phase 4 (not required for correctness): FP32 arena aliasing
  in FDAT/DAT2/MoSR/SMoSR, MoSR/MoESR gate split, and per-pixel FP32 norms.

## Notes and limitations

- The FP32 path is a reference-quality mode, not an optimized production path.
  Shared direct FP32 conv/GEMM is slower than Torch's optimized GEMM/cuDNN on
  several models (especially MoSR/MoSR-L tiles); speed tuning remains optional.
- FP32 weights double or quadruple arena/weight memory versus half modes on
  many families; MoSR/MoESR/DAT2/FDAT use unfused arenas.
- MoESR schema 2 (FP32 dense weights) export is not implemented; schema 1
  packages keep loading and run at the FP16 dense-weight accuracy ceiling.
- `PGRT_HIP_VARIANT=no-matmul` is irrelevant to FP32 accuracy because the FP32
  kernels are scalar in all variants, but both kernel source variants include
  the FP32 implementation so gfx10-targeted images expose it.
