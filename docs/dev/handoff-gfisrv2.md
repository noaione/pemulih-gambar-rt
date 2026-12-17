# GFISRv2 native tuning handoff

Pickup on `more-archs` at `951db54`. GFISRv2 FP32, FP16, and mixed are
implemented and validated on the RTX 3050 Laptop GPU. The next task is to
measure the current native runner on the matched 128×128 full-page workload,
then optimize the measured bottleneck. Preserve existing worktree changes.
Never auto-commit.

## Target and current evidence

Beat **4.8052 s/page median** from the captured portable ONNX Runtime TensorRT
10 preset with strict NHWC8 and native depthwise convolutions. Its four-round
range was 4.7665–4.9099 s/page, with 292.49 MiB steady peak above idle,
60.4422 dB raw page PSNR against eager FP32, and 87.2950 grayscale
SSIMULACRA2. Record the memory and fidelity tradeoffs next to speed.
[Source matrix](../../../umzi-bench/docs/gfisrv2-trt-experiments.md#four-round-matrix-results)

## Test modes

| Mode | Input | Batch | Input tile | Input overlap | Timing scope |
| --- | --- | ---: | --- | ---: | --- |
| Native tuning | `samples/mscale/lb-page-00{3,4,5}.png` | 2 | 256×256 | 64 px | Synchronized batch-2 throughput and separately measured batch-1 tile latency |
| Matched TRT comparison | `samples/mscale/lb-page-003.png` | 1 | 128×128 | 32 px | Full-page median including tiling, transfers, inference and stitching |

### Single-call 512 px even-layout comparison

One exploratory call per layout on `lb-page-003.png` used the ABI 3 native
runtime, FP16, batch 1, 64 px overlap, CUDA Graphs, and `fused_conv=1`.
Both calls sent six tiles. Even used 496×496 tiles and processed 1,476,096
tile pixels, including 261,096 overlap pixels. Fewest-even used 482×493
tiles and processed 1,425,756 pixels, including 210,756 overlap pixels.

| Layout | Page call (ms) | Source MPx/s | Sampled device peak (MiB) |
| --- | ---: | ---: | ---: |
| Even | 5,802.1 | 0.209 | 2245 |
| Fewest-even | 5,859.0 | 0.207 | 2291 |

The page call includes convolution-plan tuning and first-use shape setup.
This one-call sample is too small to rank steady-state speed. Both 4× RGB
renders are in `output/fewest-even-check/gfisrv2-lb-page-003/`. The raw
timings and runtime diagnostics are in its `report.json`.

Use 64 px as the working overlap for native tuning. It provides a 256 px
blend region at 4× and a 192 px input stride. On each 900×1350 page, the
native grid increases from 24 real tiles at 32 px overlap to 35 at 64 px,
with 36 tiles submitted after filling the last batch. That increases batch
calls from 12 to 18. The best overlap is unmeasured. Compare 32 and 64 px
once on page 003 with the same runner and precision. Inspect seams, text
edges and halftones at fixed page coordinates and compare full-page time.
Use each overlap's own eager FP32 render for precision comparisons. If
the wider overlap gives no visible seam benefit, 32 px is the cheaper
candidate to revisit.

### Archived 256×256 results (32 px overlap)

The table below uses batch 2 and **32 px overlap** (archived prior to the 64 px
tuning baseline and matched 128×128 full-page baseline).

| Native precision | Batch-2 time, all 3 pages (s) | Input MPx/s | Mean batch-1 tile (ms) | Warmed batch-2 VRAM delta (MiB) | Raw PSNR (dB) | Mean SSIMULACRA2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 14.364 | 0.2538 | 202.595 | 362 | ∞ | 100.000 |
| FP16 | 10.785 | 0.3380 | 148.899 | 270 | 60.166 | 86.385 |
| Mixed | 10.950 | 0.3329 | 151.537 | 342 | 63.667 | 86.633 |

### Optimization baselines (2026-11-22, pickup build `658fcc9`)

Rebuilt cleanly into `output/gfisrv2-session/pickup-win/` (`umzi_native.dll`
SHA-256 `b7b4c132499a9d50415af4eb4cd65736bfb7f49c8166f4bea3d8d82d6cbd4fb4`,
package SHA-256 `36e829d2f1e4e334a48bc4295ee14a26283b929d46c841c9446761fc5a74bae1`).
All three smoke validations (`fp32`, `fp16`, `mixed`) passed before timing.

#### Matched 128×128 full-page baseline (`lb-page-003.png`, batch 1, 32 px overlap, 150 tiles)

Four paired forward/reverse rounds in fresh isolated workers with CUDA Graph
replay, NVML 5 ms VRAM sampling in separate workers, and 150 individually timed
synchronized batch-1 tiles. Fresh untouched eager CUDA FP32 reference at the
same tiling (`output/gfisrv2-session/matched-128-ref/`). Reports:
`output/gfisrv2-session/baseline-matched-128/summary.json`.

| Runner | Median s/page | Range (s/page) | Input MPx/s | Mean batch-1 dev / host (ms/tile) | NVML steady peak above idle (MiB) | Buffers / warmed delta (MiB) | Raw PSNR vs FP32 (dB) | Gray / RGB16 SSIMULACRA2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical ORT TRT 10 FP16 (target) | **4.8052** | 4.7665–4.9099 | 0.2529 | — | 292.49 | — | 60.4422 | 87.2950 / — |
| Native FP16 (baseline) | 6.3540 | 5.6458–6.4009 | 0.1912 | 40.655 / 43.239 | **128.49** | 39.7 / 66.0 | 64.4828 | 87.3532 / 87.1839 |
| Native Mixed (baseline) | 6.7572 | 5.9912–6.7869 | 0.1798 | 36.953 / 38.030 | 148.49 | 62.3 / 86.0 | 67.4726 | 87.4351 / 87.3302 |
| Native FP32 (baseline) | 8.6323 | 8.6229–9.1936 | 0.1408 | 48.172 / 49.346 | 144.49 | 59.2 / 82.0 | ∞ | 100.000 / 100.000 |

All three native modes matched CUDA Graph vs direct bit-for-bit on the full
page. Native FP16 uses 2.28× less steady VRAM than the historical TRT 10 runner
(128.49 vs 292.49 MiB) and +4.04 dB higher PSNR, but trails by 32.2% in median
page time (6.3540 vs 4.8052 s/page).

#### 256×256 batch-2 native tuning baseline (64 px overlap, all 3 pages, 105 real tiles)

Fresh eager FP32 reference generated with `--overlap 64` at
`output/architecture-baselines-ov64/gfisrv2/batch-2/fp32/report.json`. Reports:
`output/gfisrv2-session/baseline-ov64-{fp32,fp16,mixed}/report.json`.

| Native precision | Batch-2 time, all 3 pages (s) | Input MPx/s | Mean batch-1 tile (ms) | Batch-1 / Batch-2 buffers (MiB) | Batch-1 / Batch-2 warmed delta (MiB) | Raw PSNR (dB) | Mean / Min SSIMULACRA2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 22.734 | 0.1603 | 212.987 | 184.7 / 352.1 | 186 / 362 | ∞ | 100.000 / 100.000 |
| FP16 | 16.388 | 0.2224 | 153.243 | 133.8 / 259.2 | 138 / 270 | 60.716 | 86.425 / 85.534 |
| Mixed | 17.221 | 0.2117 | 161.076 | 175.8 / 327.2 | 182 / 342 | 63.993 | 86.581 / 85.658 |

#### Baseline kernel profile (`scripts/profile_gfisrv2.py`)

Measured separately with `enable_cuda_graph=False` via CUPTI (`output/gfisrv2-session/baseline-profile-{128,256}.json`):

- **128×128 batch-1 FP16 (50.84 ms GPU kernels; host page 6.99 s = 6.53 s runner + 0.45 s CPU stitch/tile):**
  - cuDNN/GEMM: **29.05 ms (57.2%)** — `expand 48→256` (24×, FP32 acc) 12.80 ms, `project 128→48` (25×, FP32 acc) 7.35 ms, NCHW↔NHWC layout reformat kernels (153×) **6.18 ms**, Fourier 60-ch grouped 3×3 1.91 ms, Fourier 60→60 1×1 0.49 ms.
  - Custom kernels: **17.53 ms (34.5%)** — `add_bias_half` (100×) **7.92 ms**, `gate_half` (24×) 3.59 ms, `rms_norm_half` (72×) 2.12 ms, `residual_half` (24×) 1.63 ms, `depthwise_half` (72×) 1.24 ms, `copy_channels_to_float` 0.49 ms, `add_half_residual` 0.42 ms.
  - cuFFT + pack/unpack/scale: **4.23 ms (8.3%)** — actual FFT kernels ~2.97 ms.
- **128×128 batch-1 Mixed (45.41 ms GPU kernels; host page 6.02 s = 5.71 s runner + 0.31 s CPU):**
  - Same bottleneck hierarchy: `expand` 10.23 ms, `add_bias_half` 5.98 ms, `project` 5.79 ms, NCHW↔NHWC reformat 5.14 ms, `gate_mixed` 2.77 ms, `rms_norm*` 2.99 ms, `residual_mixed` 1.83 ms, Fourier FP32 1×1 1.32 ms, Fourier depthwise 1.23 ms, cuFFT ~3.53 ms.
- **256×256 batch-2 FP16 (284.23 ms GPU kernels):**
  - `expand` 68.23 ms (24.0%), `add_bias_half` 41.44 ms (14.6%), `project` 40.56 ms (14.3%), NCHW↔NHWC reformat **36.23 ms (12.7%)**, `gate_half` 20.11 ms (7.1%), `rms_norm_half` 11.08 ms (3.9%), Fourier grouped 3×3 8.94 ms, `residual_half` 8.86 ms, `depthwise_half` 6.92 ms, cuFFT ~16 ms.

### Optimization pass 1 (2026-11-22)

Build: `output/gfisrv2-session/p1-win` (`--arch sm_86` iteration build).
Switched reduced-precision (`fp16` and `mixed`) to NHWC with canonical block
channel permutation at session open, cuDNN backend timed plans
(`native/kernels/gfisrv2/conv_plan.h`, `CudaPlanCache`, `workspace_mib`, FP16
accumulation in FP16 mode), fused bias/RMSNorm/residual/gate/pack/unpack
kernels, and shared-memory tiled spatial and spectral depthwise kernels. Kept
`precision="fp32"` on its untouched bit-exact NCHW path.

- Same-process alternating A/B probe (`scripts/ab_moesr_builds.py`, random tiles):
  - **128×128 batch 1**: FP16 `42.3 → 22.5 ms/tile` (**1.88×**), Mixed `42.9 → 28.0 ms/tile` (**1.53×**).
  - **256×256 batch 2**: FP16 `273.4 → 150.2 ms` (`75.1 ms/tile`, **1.82×**), Mixed `323.1 → 204.1 ms` (`102.1 ms/tile`, **1.58×**).
- Matched 128×128 full-page (`output/gfisrv2-session/p1-matched-128/summary.json`, 4 rounds):
  - **Pass 1 FP16**: **3.1374 s/page median** (range `3.1302–3.1850 s`, **0.3873 MPx/s**, **19.242 ms/tile** dev / `19.042 ms/tile` host, **116.49 MiB** NVML steady peak VRAM above idle, **59.3372 dB** raw PSNR, **87.1869** gray / `86.9820` RGB16 SSIMULACRA2, graph == direct bit-exact). Already **2.03× faster** than baseline and **1.53× faster** than the 4.8052 s/page TRT 10 target at 2.51× lower VRAM.
- Note caught in Pass 1 smoke check: cuDNN backend selected a TF32 engine (`s1688gemm`) for Mixed's FP32 1×1 spectral projection when Python imported Torch before setting `NVIDIA_TF32_OVERRIDE=0`, causing a Python-vs-CLI mismatch on `mixed`. Pass 2 replaces the spectral 1×1 conv with custom deterministic kernels in both modes.
- Pass 1 CUPTI profile (`output/gfisrv2-session/p1-profile-128.json`, 20.04 ms FP16 / 27.44 ms Mixed):
  - Remaining FP16 bottlenecks: `expand 48→256` 5.43 ms + `gate_plain` 1.13 ms, `project 128→48` 2.88 ms + `residual_rms` 2.82 ms, stride-256 `branch_dw_gate` 1.65 ms, unvectorized `spectral_dw_res` 1.15 ms, cuFFT ~2.21 ms.
  - Remaining Mixed bottlenecks: `expand` (`indexed_wo_smem`) 9.34 ms, `project` 4.30 ms + `residual_rms` 2.86 ms, `spectral_dw_res` 2.05 ms, `gate_plain` 1.68 ms, `branch_dw_gate` 1.41 ms.

### Optimization pass 2 (2026-11-22)

Build: `output/gfisrv2-session/p2-win` (`--arch sm_86` iteration build).
Added custom tensor-core `expand_gate_f16` / `expand_gate_f32` (`48→256` 3×3
fused with 80-ch plain SiLU gate, direct FP32 planar Fourier extraction, and
compact branch/Fourier gate buffers aliased inside the 96-ch `projected` buffer,
eliminating the 256-ch `projected` tensor), `project_res_norm_*` (`128→48` 3×3
fused with bias, SiLU, gamma residual, and quad-shuffle next-block RMSNorm),
compact `branch_dw_gate_compact` & `scale_post_rms_gate_compact`, shared-memory
weight caching in `spectral_dw_res_nhwc_*`, and custom fused
`spectral_proj_gelu_unpack_f16` (FP32-acc tensor-core 64→64 1×1 + bias + GELU +
unpack) and `spectral_proj_gelu_unpack_f32` (pure deterministic FP32 FMA,
fixing the Pass 1 Mixed TF32/CLI mismatch). Only the four bookend convolutions
(`first`, `tail_expand`, `tail_project`, `last`) remain on cuDNN, controlled via
`fused_conv=1` (default).

- All three smoke validations (`fp32`, `fp16`, `mixed`) passed all 18 stress
  cases plus graph/direct, host/device/alternate-stream, and CLI bitwise parity.
- Same-process alternating A/B probe (`base` → `p1` → `p2`):
  - **128×128 batch 1**: FP16 `38.7 → 21.0 → 14.1 ms/tile` (**2.74× vs base**), Mixed `43.0 → 27.7 → 24.0 ms/tile` (**1.79× vs base**).
  - **256×256 batch 2**: FP16 `273.8 → 143.3 → 94.9 ms` (`47.5 ms/tile`, **2.89× vs base**), Mixed `315.3 → 214.2 → 170.5 ms` (`85.2 ms/tile`, **1.85× vs base**).
- Profiled single-page host timing (`output/gfisrv2-session/p2-profile-128.json`):
  - **FP16**: **2.6048 s/page** (`2.261 s` runner + `0.344 s` CPU stitch/tile).
  - **Mixed**: **3.9576 s/page** (`3.593 s` runner + `0.365 s` CPU stitch/tile).
- Remaining Pass 2 bottlenecks (`p2-profile-{128,256}.json`): `expand_gate_f16`
  at `8×16` pixel tile (44.3 ms at 256×256 b2 due to 2× higher weight traffic),
  `spectral_proj_gelu_unpack_f32` at `1×16` micro-tile (27.2 ms at 256×256 b2 /
  3.77 ms at 128×128 b1), and repeated `half→float` conversion in
  `spectral_dw_res_nhwc_f16` (5.95 ms at 256×256 b2). Addressed in Pass 3.

### Optimization pass 3 and final multi-arch validation (2026-11-22)

Final multi-arch build (`sm_86`, `sm_89`, `sm_120`, `compute_86` PTX):
`output/gfisrv2-session/opt-final-win/umzi_native.dll` (SHA-256
`ee5f8a1dfc85e03ff8ce486c3083d1bab1f53f576ec7c070b20d42ad25408744`), package
SHA-256 `36e829d2f1e4e334a48bc4295ee14a26283b929d46c841c9446761fc5a74bae1`.

What changed in Pass 3:

- **Kept — register-tiled `4×8` FP32 `spectral_proj_gelu_unpack_f32`:**
  processes 64 bins × 60 channels per 128-thread block with transposed
  `w[60][64]` and `a[60][64]` shared memory (32 FMAs per 3 `float4` LDS loads,
  pure deterministic FP32 FMA with zero TF32). Cut Mixed spectral 1×1 + GELU +
  unpack by **49%** (`3.768 → 1.688 ms` at 128×128 b1; `27.156 → 13.621 ms` at
  256×256 b2).
- **Kept — 3-store coalesced `branch_dw_gate_compact`:** replaced 9 scalar
  `half2` writes to `gated[110..127]` with one `half2` (`110..111`) plus two
  16-byte aligned `uint4` writes (`112..127`), cutting spatial depthwise branch
  time by **37–43%** (`1.065 → 0.665 ms` at 128×128 b1; `7.186 → 4.074 ms` at
  256×256 b2).
- **Kept — vectorized `float4` weight loads in `spectral_dw_res_nhwc_f16`**
  while keeping `tile_in` in `half` shared memory (12.8 KB, high SM occupancy),
  dropping 128×128 b1 time from `1.034 → 0.742 ms` and 256×256 b2 from
  `5.951 → 4.338 ms`.
- **Dead ends tested and reverted (`p3-win`):**
  - `16×16` 1-tap `expand_gate` (54 barriers in FP16 / 108 in Mixed vs 18
    barriers in Pass 2's `8×16` 3-tap): regressed 128×128 FP16 (`6.18 → 6.79 ms`)
    and 256×256 Mixed (`52.8 → 68.0 ms`). Reverted to Pass 2's `8×16` 3-tap.
  - `float`-shared-memory `spectral_dw_res_nhwc_f16` (25.6 KB vs 12.8 KB):
    halved SM occupancy and regressed (`1.03 → 1.28 ms` at 128×128, `5.95 → 8.10 ms`
    at 256×256). Reverted to `half`-smem.

#### Final matched 128×128 full-page paired comparison (`lb-page-003.png`, 4 alternating rounds)

Report: `output/gfisrv2-session/opt-final-matched-128/summary.json`. All four
runners paired in alternating forward/reverse order in isolated GPU workers
with CUDA Graph replay, separate NVML 5 ms VRAM workers, and 150 individual
synchronized batch-1 tile calls.

| Runner | Median s/page | Range (s/page) | Input MPx/s | Mean batch-1 dev / host (ms/tile) | NVML steady peak above idle (MiB) | Buffers (ws) / warmed delta (MiB) | Raw PSNR vs FP32 (dB) | Gray / RGB16 SSIMULACRA2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical ORT TRT 10 FP16 (target) | **4.8052** | 4.7665–4.9099 | 0.2529 | — | 292.49 | — | 60.4422 | 87.2950 / — |
| Native FP16 baseline (`pickup-win`) | 6.2988 | 5.6658–6.3251 | 0.1929 | 38.805 / 39.860 | 128.49 | 39.7 (9.7) / 66.0 | 64.4828 | 87.3532 / 87.1839 |
| **Native FP16 final (`opt-final-win`)** | **2.4558** | **2.2708–2.5963** | **0.4948** | **13.740 / 14.925** | **106.49** | **27.1 (0.0) / 44.0** | 59.4502 | **87.4620** / 86.9910 |
| Native Mixed baseline (`pickup-win`) | 6.4301 | 6.0144–6.7487 | 0.1890 | 41.302 / 42.199 | 148.49 | 62.3 (9.7) / 86.0 | 67.4726 | 87.4351 / 87.3302 |
| **Native Mixed final (`opt-final-win`)** | **3.4668** | **3.2385–3.6379** | **0.3505** | **20.322 / 22.235** | **118.49** | **33.9 (0.0) / 56.0** | **70.3614** | **87.5083** / 87.2938 |

- **Native FP16** beats the historical 4.8052 s/page ORT TRT 10 FP16 target by
  **1.96×** (`2.4558 s/page`, non-overlapping ranges) and baseline native FP16
  by **2.56×**, at **2.75× lower steady VRAM** than TRT 10 (`106.49` vs
  `292.49 MiB`, 0.0 MiB cuDNN workspace) and higher grayscale SSIMULACRA2
  (`87.4620` vs `87.2950`).
- **Native Mixed** beats the TRT 10 FP16 target by **1.39×** (`3.4668 s/page`)
  and baseline native Mixed by **1.85×**, while **increasing** raw PSNR by
  `+2.89 dB` to **70.3614 dB** (`max_abs 0.0289`, grayscale SSIMULACRA2
  `87.5083`) at **2.47× lower steady VRAM** than TRT 10 (`118.49 MiB`).
- All runners matched CUDA Graph vs direct bit-for-bit on the full page.

#### Final 256×256 batch-2 64 px overlap suite (all 3 pages, 105 real tiles)

Reports: `output/gfisrv2-session/opt-final-ov64-{fp32,fp16,mixed}/report.json`.
All 18 stress cases, graph/direct, host/device/alternate-stream, and CLI checks
passed for all three precisions.

| Precision | Build | Batch-2 time, 3 pages (s) | Input MPx/s | Mean batch-1 tile (ms) | Batch-1 / Batch-2 buffers (ws MiB) | Batch-1 / Batch-2 warmed delta (MiB) | Raw PSNR (dB) | Mean / Min SSIMULACRA2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | Baseline → Final | 22.734 → 22.634 | 0.1603 → 0.1610 | 212.987 → 213.498 | 184.7 / 352.1 (1.2) | 186 / 362 | ∞ (bit-exact) | 100.000 / 100.000 |
| FP16 | Baseline | 16.388 | 0.2224 | 153.243 | 133.8 / 259.2 (76.2) | 138 / 270 | 60.716 | 86.425 / 85.534 |
| **FP16** | **Final (`opt-final-win`)** | **4.989 (3.28×)** | **0.7307** | **48.159 (3.18×)** | **83.7 / 159.2 (0.0)** | **90 / 166 (−39%)** | 56.878 | 86.235 / 85.326 |
| Mixed | Baseline | 17.221 | 0.2117 | 161.076 | 175.8 / 327.2 (76.2) | 182 / 342 | 63.993 | 86.581 / 85.658 |
| **Mixed** | **Final (`opt-final-win`)** | **7.424 (2.32×)** | **0.4910** | **69.631 (2.31×)** | **110.3 / 212.2 (0.0)** | **116 / 220 (−36%)** | **65.798 (+1.81)** | **86.612 / 85.656** |

Per-page 256×256 batch-2 overlap-64 final results:

| Precision | Page | Batch-2 time (s) | Input MPx/s | Mean batch-1 tile (ms) | Raw PSNR (dB) | SSIMULACRA2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | `lb-page-003.png` | 1.672 | 0.7266 | 49.088 | 59.405 | 86.928 |
| FP16 | `lb-page-004.png` | 1.678 | 0.7241 | 48.581 | 55.190 | 86.452 |
| FP16 | `lb-page-005.png` | 1.638 | 0.7416 | 46.807 | 57.026 | 85.326 |
| Mixed | `lb-page-003.png` | 2.479 | 0.4900 | 69.604 | 70.802 | 87.329 |
| Mixed | `lb-page-004.png` | 2.481 | 0.4897 | 69.620 | 65.558 | 86.852 |
| Mixed | `lb-page-005.png` | 2.464 | 0.4932 | 69.668 | 63.684 | 85.656 |

Final same-process alternating A/B probes (`pickup-win` → `opt-final-win`):
- **128×128 batch 1**: FP16 `40.5 → 13.9 ms/tile` (**2.91×**), Mixed `43.1 → 21.5 ms/tile` (**2.00×**).
- **256×256 batch 2**: FP16 `298.1 → 104.2 ms` (`52.1 ms/tile`, **2.86×**), Mixed `296.4 → 140.6 ms` (`70.3 ms/tile`, **2.11×**).

Final CUPTI profiles (`output/gfisrv2-session/opt-final-profile-{128,256}.json`):
- **128×128 b1 FP16 (15.41 ms total GPU kernels):** `expand_gate_f16` 6.02 ms (39.0%), `project_res_norm_f16` 3.20 ms (20.8%), cuFFT 2.21 ms (14.3%), `spectral_proj_gelu_unpack_f16` 0.85 ms, `spectral_dw_res_nhwc_f16` 0.74 ms, `scale_post_rms_gate_compact` 0.68 ms, `branch_dw_gate_compact` 0.67 ms, `pack_rms_fft_nhwc_f16` 0.43 ms.
- **128×128 b1 Mixed (18.49 ms total GPU kernels):** `expand_gate_f32` 6.98 ms (37.7%), `project_res_norm_f32` 4.15 ms (22.4%), cuFFT 2.14 ms (11.6%), `spectral_proj_gelu_unpack_f32` 1.69 ms, `spectral_dw_res_nhwc_f32` 1.12 ms, `scale_post_rms_gate_compact` 0.64 ms, `branch_dw_gate_compact` 0.57 ms, `pack_rms_fft_nhwc_f32` 0.53 ms.
- **256×256 b2 FP16 (96.76 ms total GPU kernels):** `expand_gate_f16` 38.71 ms (40.0%), cuFFT 17.68 ms (18.3%), `project_res_norm_f16` 16.74 ms (17.3%), `scale_post_rms_gate_compact` 4.73 ms, `spectral_dw_res_nhwc_f16` 4.34 ms, `branch_dw_gate_compact` 4.07 ms, `spectral_proj_gelu_unpack_f16` 3.40 ms, `pack_rms_fft_nhwc_f16` 3.38 ms.
- **256×256 b2 Mixed (155.65 ms total GPU kernels):** `expand_gate_f32` 59.20 ms (38.0%), `project_res_norm_f32` 33.98 ms (21.8%), cuFFT 20.37 ms (13.1%), `spectral_proj_gelu_unpack_f32` 13.62 ms, `spectral_dw_res_nhwc_f32` 8.29 ms, `scale_post_rms_gate_compact` 4.93 ms, `pack_rms_fft_nhwc_f32` 4.68 ms, `branch_dw_gate_compact` 4.51 ms.

- FP32 matched all three untouched eager FP32 pages bit for bit.
- FP16 matched eager FP16 on all 72 raw batch-2 page tiles and all three
  rendered pages. Of 18 stress cases, only 1×7, 2×2, and 3×5 differed. The
  worst absolute difference was 0.00977. Use these as the known tiny-shape
  results when checking regressions.
- Mixed keeps FP32 Fourier processing and residuals and uses half storage
  for spatial convolutions. It gained 3.50 dB over FP16 on the three pages
  at similar throughput. Both reduced modes used 76.2 MiB of batch-2
  workspace. These figures justify starting with convolution plans and
  workspace measurement.
- Keep `unexact_erf=0` for controls. Gray is especially sensitive to rounding.
  Check gray renders for blobs and texture alongside raw comparisons.
  Replicate padding removed the visible blobs on one flat tile while
  crosshatching persisted. The native model uses original zero padding.
  Evaluate padding changes independently on seams, text, and halftones.
  [Gray diagnostics](umzi-model-architecture-expansion.md#flat-gray-padding-diagnostic)

[Per-page results and validation details](umzi-model-architecture-expansion.md#native-fp16-and-mixed-precision)
· [Raw FP16 tile parity](../../output/gfisrv2-session/precision-final-fp16/eager-fp16-page-tiles.json)

## 1. Run a short correctness check

Use `C:\Python314\python.exe`. Build into a fresh directory to preserve the
prior DLL, package and reports. The Windows commands use the locally
available CUDA 13.0 NVRTC under `output/nvrtc-13.0/nvidia/cu13`.
The checkpoint is `models/4x_wtp_MangaScale_GfisrV2.pth`. The validator exports
the family-2/schema-1 package and checks its deterministic layout and bad
inputs, FP32/FP16 references, graph/direct parity, host/device dispatch and
CLI output.

```powershell
git status --short --branch
$py = 'C:\Python314\python.exe'
$build = 'output/gfisrv2-session/pickup-win'
& $py scripts/build_native.py --output $build --nvrtc-root output/nvrtc-13.0/nvidia/cu13
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
foreach ($mode in 'fp32', 'fp16', 'mixed') {
    & $py scripts/validate_gfisrv2_session.py --library "$build/umzi_native.dll" --cli "$build/umzi_native.exe" --precision $mode --output "output/gfisrv2-session/pickup-smoke-$mode"
    if ($LASTEXITCODE -ne 0) { throw "GFISRv2 $mode validation failed" }
}
```

Add an explicit overlap setting to `benchmark_architectures.py` and
`validate_gfisrv2_session.py` before running the new three-page suite.
Use it for both eager FP32 reference generation and native validation.
Save the 64 px reference and candidate reports in new directories, and
verify the overlap in the reference report before scoring. The existing
`--pages` command uses 32 px and reads the archived reference in
`output/architecture-baselines/gfisrv2/batch-2/fp32/`.

## 2. Measure the matched full-page baseline

Add a small page benchmark that adapts the native host session to
`umzi-bench`'s `infer_tensor` contract. Use the sibling harness as the
reference for the grid and feather weights.
[Original page harness](../../../umzi-bench/scripts/evaluate_umzi_unified_matrix.py)
· [Grid and stitcher](../../../umzi-bench/src/janai/inference.py)

1. Use `samples/mscale/lb-page-003.png` (900×1350), batch 1, 128×128 tiles,
   32 input pixels overlap, and 4× output. Use two CPU threads and disable
   TF32. Follow the source harness's row-major 96 px grid, replicate edge
   padding, crop and normalized feather stitch. Expect 150 tile calls and a
   3600×5400 output. Compare at this same tiling against fresh untouched eager
   FP32. Generate the 256×256 reference for the tuning suite with 64 px overlap.
2. Benchmark native FP16 and mixed with CUDA Graph replay. Open the model and
   prepare the shape before timing. In each fresh worker, warm one full
   page. Time the next page from the decoded CPU tensor through input
   preparation, transfers, inference, and CPU stitching. Keep setup, file
   decoding, PNG encoding, profiling and scoring outside the interval.
3. Run four paired rounds with forward/reverse runner order and one GPU worker
   at a time. Save every sample, median, range, run order, and output hash.
   If the portable runner and frozen artifacts are available, pair it with
   the native candidate. At pickup, the sibling checkout has the documented
   result and source harness, and its local matrix summary is absent.
   The 4.8052 s/page target is historical until paired again. When ranges
   overlap, repeat the paired run before claiming a reliable win.
4. Measure VRAM in separate workers with NVML as steady peak above idle.
   Keep native session buffers and warmed free-memory deltas as diagnostics.
   Save RGB float outputs before quantization, raw PSNR at peak 1 and max
   error. Use the sibling scorer's grayscale rendering for SSIMULACRA2.
   If reporting batch-1 tile latency, measure each synchronized call
   separately and save image, index and coordinates.
   [Memory sampler](../../../umzi-bench/scripts/umzi_vram.py)
   · [Quality scorer](../../../umzi-bench/scripts/umzi_quality.py)

Record the Git revision, DLL and package hashes, input hash, precision,
kernel options, GPU and CUDA/cuDNN/cuFFT versions with the reports. The
expected page SHA-256 is
`528addf2f7cbe2de28fe1ae8f17135779c96ac7b62e5ed4322c697370c6f50da`.

## 3. Test one optimization at a time

| Order | Experiment | How to check |
| --- | --- | --- |
| 1 | Profile FP16 and mixed at batch 1 and 128×128. Separate cuDNN, FFT, custom kernels, transfers and stitching. Record the selected algorithm and workspace by convolution shape. | Run profiling separately, then reproduce the uninstrumented page timing. Use the profile to choose the next experiment. |
| 2 | Test cuDNN plan selection and workspace limits on the dominant convolutions. Start with expansion and projection if the trace confirms they dominate. | Compare one plan policy at a time using representative tiles. Record workspace, raw parity and warmed wall time. Carry the best candidate to the matched page benchmark. |
| 3 | If the trace shows layout conversions, depthwise, or gate preparation dominating, test a single layout or fusion change. The sibling strict NHWC8/native-depthwise result is a lead. | Check flat gray, checkerboard, noise, real crops, odd shapes and graph/direct parity first. Then repeat the matched page and three-page runs against the unchanged control. |

For a candidate that beats the target, retain the measured binary, the package
and the raw reports. Run GateRV2, GateRV3 (both checkpoints), and MoESR
session checks if changing shared dispatch, loading, or build code. After
Python edits run `ruff format scripts src`, `ruff check scripts src` and
`pyrefly check`. Run `git diff --check` before handing off.

## Code and artifacts

| Path | Use |
| --- | --- |
| [Native runner](../../native/kernels/gfisrv2/runner.cpp) | Precision policies, cuDNN plans, cuFFT and CUDA Graph replay |
| [CUDA kernels](../../native/kernels/gfisrv2/kernels.cu) | Norms, depthwise, Fourier packing, GELU, gates and casts |
| [Package exporter](../../src/umzi_native/exporter/_gfisrv2.py) | Deterministic FP32 weights for all three modes |
| [Session validator](../../scripts/validate_gfisrv2_session.py) | Stress tests, host/device/CLI checks and 256×256 page reports |
| [Device adapter](../../scripts/reference/native_session.py) | Resident native buffers for profiling or tile checks |
| [Prior TRT handoff](../../../umzi-bench/docs/handoff-gfisrv2-trt-performance.md) | Earlier arithmetic and layout experiments |

Local builds and reports are ignored by Git. The current Windows DLL is in
`output/gfisrv2-session/precision-final-win/`. Results are in the sibling
directories `precision-final-fp32/`, `precision-final-fp16/`, and
`precision-final-mixed/` under `output/gfisrv2-session/`.

## Pass 4: 512px Tile=512 Batch=1 Overlap=64 Optimization (`samples/mscale`, `fixed` / `even` / `fewest-even`)

### Goal and Hardware/Software Context

- Target workload: `models/4x_wtp_MangaScale_GfisrV2.pth` at `tile=512`, `batch=1`, `overlap=64`, `FP16` on `samples/mscale` (`lb-page-003.png`, `lb-page-004.png`, `lb-page-005.png`, each `900x1350`).
- Test machine: `NVIDIA GeForce RTX 3050 Laptop GPU` (`sm_86`, 4 GiB), Windows, `C:\Python314\python.exe`, Torch `2.15.0+cu132`, CUDA `13.2`, NVRTC `13.0` (`output/nvrtc-13.0/nvidia/cu13`), `C:\Tools\imaging\ssimulacra2.exe`, baseline commit `de808ec`.
- Multi-arch release DLL: `output/gfisrv2-512-opt/final-win/umzi_native.dll` (embedded `sm_86`, `sm_89`, `sm_120`, `compute_86`).

### Kernel and Runner Changes

- `native/kernels/gfisrv2/kernels.cu` & `native/kernels/gfisrv2/runner.cpp`:
  - **`expand_gate_impl`** (`expand_gate_f16` / `expand_gate_f32`): moved from `8x16` (`N=128`, 2 passes) to `16x16` pixel tiles (`18x18` halo, double-buffered `K=16`), 4 grid blocks per tile (`p64 = 0..3`, `N=64`, 9 barriers), `expand_shared_bytes = 33,024 B`, `__launch_bounds__(256, 3)` on `expand_gate_f16` (3 blocks/SM = 24 warps/SM on `sm_86`), `__launch_bounds__(256, 2)` on `expand_gate_f32`, and updated `pack_swizzle16_expand` to `[4 passes][3 ks][3 dy][3 dx][64 rows][2 chunks][8 halves]`. Cuts `expand_gate_f16` at `512x512` from `~81.5 ms` down to `~71.4–72.5 ms` per forward (`24` calls).
  - **`spectral_dw_res_nhwc_f16`**: upgraded from `8x8` tiles to `16x16` tiles (`18x18` halo, `cp.async`, `44,032 B` smem), cutting `512x512` time from `~9.56 ms` to `~6.8–7.2 ms`.
  - **`scale_post_rms_gate_compact`**: use `__ldg` loads for `scale` and `offset`.
  - **`project_res_norm_f16_acc32` / `project_res_f16_acc32`**: bumped launch bounds from `(128, 2)` to `(128, 3)` (`54.3 ms` vs `60.1 ms` at `512x512`).
  - **SMEM carveout**: set `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = CU_SHAREDMEM_CARVEOUT_MAX_SHARED` on `ExpandGate*`, `ProjectRes*`, and `SpectralDwResF16`.
  - **Fidelity**: enabled FP32 Tensor Core accumulation (`fp16_compute = false`) on the non-residual bookend cuDNN convolutions (`first`, `tail_expand`, `tail_project`, `last`) and bumped `plan_schema` (`4 -> 5`). On a `512x512` crop against eager FP32, this improved PSNR from `59.62 dB -> 62.81 dB` (`+3.19 dB`) at ~1 ms cost while keeping `fp32_project_accum=1` (`65.52 dB`, faster than `eager-fp16` with higher PSNR) and `fp32_accum=1` (`68.75 dB`) available.
- `scripts/benchmark_architectures.py`: allowed `gfisrv2` with `native-*` backends and `--native-cache-dir`.

### Session Validation (`final-win`)

All 18 stress checks, host/device alternate stream parity, and CLI output parity (`umzi_native.exe`) passed across all three precisions (`output/gfisrv2-512-opt/val-{fp32,fp16,mixed}/report.json`):

```powershell
C:\Python314\python.exe scripts/validate_gfisrv2_session.py --library output/gfisrv2-512-opt/final-win/umzi_native.dll --cli output/gfisrv2-512-opt/final-win/umzi_native.exe --output output/gfisrv2-512-opt/val-fp32 --precision fp32
C:\Python314\python.exe scripts/validate_gfisrv2_session.py --library output/gfisrv2-512-opt/final-win/umzi_native.dll --cli output/gfisrv2-512-opt/final-win/umzi_native.exe --output output/gfisrv2-512-opt/val-fp16 --precision fp16
C:\Python314\python.exe scripts/validate_gfisrv2_session.py --library output/gfisrv2-512-opt/final-win/umzi_native.dll --cli output/gfisrv2-512-opt/final-win/umzi_native.exe --output output/gfisrv2-512-opt/val-mixed --precision mixed
```

### Fixed `512x512` Benchmark (`benchmark_architectures.py`, `samples/mscale`, `tile=512`, `batch=1`, `overlap=64`)

Artifacts under `output/gfisrv2-512-baseline/gfisrv2/batch-1/tile-512/` (`inductor` is blocked inside the Windows sandbox due to Triton `tcc.exe` compile `PermissionError`; TensorRT-RTX is skipped for GFISRv2):

| Backend | Total (3 pages) | Median image | Input MPx/s | Avg B1 tile lat | Raw PSNR (vs FP32) | Max abs | SSIMULACRA2 mean (min) | VRAM above bg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (Torch CUDA) | 19.920 s | 6554.2 ms | 0.1830 | 1106.67 ms | ref | ref | ref | +1120.1 MiB |
| `eager-fp16` | 13.208 s | 4420.9 ms | 0.2760 | 733.76 ms | 59.671 dB | 0.05721 | 86.428 (85.545) | +592.0 MiB |
| `native-fp16` (`HEAD` `baseline-win`) | 3.734 s | 1258.6 ms | 0.9761 | 207.45 ms | 54.969 dB | 0.12214 | 86.055 (85.197) | +399.8 MiB |
| `native-fp16` (`final-win`) | **3.647 s** | **1197.5 ms** | **0.9996** | **202.58 ms** | **56.383 dB** | **0.09106** | **86.267 (85.402)** | **+335.4 MiB** |
| `native-mixed` (`final-win`) | 5.537 s | 1852.4 ms | 0.6582 | 307.64 ms | 67.036 dB | 0.02893 | 86.582 (85.650) | +477.3 MiB |

### Full-Page Tiling Comparison: `fixed` vs `even` vs `fewest-even` (`samples/mscale`, `tile=512`, `batch=1`, `overlap=64`)

Measured end-to-end via `InferenceSession.run_tiled` (linear and centered overlap blending) plus synchronized individual batch-1 tile calls (`18` tiles across 3 pages) against matched Torch CUDA FP32 references (`output/gfisrv2-512-opt/mscale-tiling-report.json`):

On `900x1350` at `tile=512, overlap=64`, all three layouts produce 6 tiles per page:
- `fixed`: `512x512` (`ys=[0, 448, 896]`, `xs=[0, 448]`)
- `even`: `496x496` (`ys=[0, 427, 854]`, `xs=[0, 404]`)
- `fewest-even`: `493x482` (`ys=[0, 428, 857]`, `xs=[0, 418]`)

| Layout (Tile) | Variant | Linear total (med page) | Centered total (med page) | Linear ms/tile | Avg B1 tile lat | Raw PSNR | Max abs | SSIMULACRA2 mean (min) | VRAM above bg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` (`512x512`) | `baseline-head-fp16` | 3.936 s (1325.5 ms) | 3.953 s (1325.2 ms) | 218.64 ms | 215.40 ms | 55.284 dB | 0.11413 | 86.104 (85.292) | +198.0 MiB |
| `fixed` (`512x512`) | `final-fp16` | **3.823 s (1262.2 ms)** | **3.818 s (1257.0 ms)** | **212.37 ms** | **206.48 ms** | **56.384 dB** | **0.09106** | **86.201 (85.350)** | +198.0 MiB |
| `fixed` (`512x512`) | `final-fp16-proj32` | 4.195 s (1413.8 ms) | 4.191 s (1392.3 ms) | 233.04 ms | 226.70 ms | 59.365 dB | 0.08520 | 86.419 (85.516) | +198.0 MiB |
| `fixed` (`512x512`) | `final-mixed` | 5.741 s (1916.4 ms) | 5.765 s (1923.6 ms) | 318.96 ms | 316.67 ms | 67.027 dB | 0.02893 | 86.631 (85.759) | +224.0 MiB |
| `even` (`496x496`) | `baseline-head-fp16` | 3.930 s (1294.9 ms) | 3.916 s (1313.3 ms) | 218.34 ms | 212.28 ms | 55.770 dB | 0.10733 | 86.080 (85.112) | +194.0 MiB |
| `even` (`496x496`) | `final-fp16` | **3.820 s (1259.8 ms)** | **3.820 s (1251.1 ms)** | **212.25 ms** | **205.69 ms** | **57.044 dB** | **0.09260** | **86.269 (85.323)** | +194.0 MiB |
| `even` (`496x496`) | `final-fp16-proj32` | 4.130 s (1368.8 ms) | 4.151 s (1377.1 ms) | 229.46 ms | 224.52 ms | 60.025 dB | 0.06182 | 86.332 (85.403) | +194.0 MiB |
| `even` (`496x496`) | `final-mixed` | 5.634 s (1873.5 ms) | 5.632 s (1875.4 ms) | 313.00 ms | 306.91 ms | 67.228 dB | 0.03831 | 86.662 (85.817) | +216.0 MiB |
| `fewest-even` (`493x482`) | `baseline-head-fp16` | 4.417 s (1465.6 ms) | 4.488 s (1500.3 ms) | 245.39 ms | 244.23 ms | 55.610 dB | 0.11697 | 86.110 (85.141) | +192.0 MiB |
| `fewest-even` (`493x482`) | `final-fp16` | **4.387 s (1450.4 ms)** | **4.417 s (1476.9 ms)** | **243.73 ms** | **235.36 ms** | **56.778 dB** | **0.08469** | **86.160 (85.251)** | +192.0 MiB |
| `fewest-even` (`493x482`) | `final-fp16-proj32` | 4.776 s (1605.2 ms) | 4.693 s (1565.6 ms) | 265.35 ms | 254.71 ms | 59.755 dB | 0.07094 | 86.367 (85.497) | +192.0 MiB |
| `fewest-even` (`493x482`) | `final-mixed` | 6.133 s (2043.7 ms) | 6.203 s (2074.4 ms) | 340.73 ms | 339.44 ms | 67.125 dB | 0.04009 | 86.683 (85.785) | +214.0 MiB |

Key finding for tiling choice on GFISRv2 (`900x1350`, `tile=512`, `overlap=64`): **`even` (`496x496`) is faster and higher PSNR than both `fixed` (`512x512`) and `fewest-even` (`493x482`)**, because all three use 6 tiles/page while `fewest-even`'s `493x482` (`482 = 2 * 241`, `493 = 17 * 29`) pushes cuFFT onto Bluestein FFTs (`~+30 ms/tile` slower than `496 = 16 * 31` mixed-radix FFTs). Using `final-fp16-proj32` (`fp32_project_accum=1`) with `even` tiling hits `60.025 dB` PSNR (exceeding `eager-fp16`'s `59.671 dB`) at `224.52 ms` per batch-1 tile (`3.27x` faster than `eager-fp16`).

---

## NHWC Vulkan Porting Handoff (`NhwcSession` + Precompiled SPIR-V)

Pickup at `deaad64` (`vulkanic-rust`). Families `SMoSR` (`a120b69`), `GateRV2` (`56a6739`), `FiGSR` (`c7f1d4e`), `MoESR` (`c3df3df`), and `MoSR` (`be438c5`) are already ported to `NhwcSession` (`crates/pemulih-gambar-rt/src/kernels/vulkan/nhwc.rs`). **GFISRv2 is the last remaining family on the legacy scalar NCHW Vulkan path** (`crates/pemulih-gambar-rt/src/kernels/gfisrv2/vulkan.rs` via `crates/pemulih-gambar-rt/src/kernels/vulkan/legacy.rs`).

### 1. Precompiled SPIR-V Workflow (`scripts/compile_shaders.py`)

Commit `deaad64` removed `crates/pemulih-gambar-vulkan/build.rs`. `crates/pemulih-gambar-vulkan/src/lib.rs` now embeds precompiled SPIR-V via `include!("../spv/shaders.rs")`.

1. Write GLSL compute shaders under `crates/pemulih-gambar-vulkan/shaders/gfisrv2/` (e.g., `common.glsl`, `ops.comp`, `norm.comp`, `spatial_conv.comp`, `fft_stockham.comp`, `fft_rows.comp`, `fft_cols.comp`, `spectral.comp`).
2. Register every variant in `VARIANTS` inside `scripts/compile_shaders.py`:
   - Format: `"GFISRV2_NAME": ("gfisrv2/<file>", V12, "<DEFINES>")` (maps to `crates/pemulih-gambar-vulkan/spv/gfisrv2/<name>.spv` and `pemulih_gambar_vulkan::shaders::GFISRV2_NAME`).
   - Add both FP32 and `HALF_STORAGE` variants (e.g., `GFISRV2_OPS` / `GFISRV2_OPS_HALF`).
3. Compile and validate (requires `glslc` and `spirv-val` from `$VULKAN_SDK` or `PATH`):
   ```powershell
   C:\Python314\python.exe scripts/compile_shaders.py
   ```
4. Verify committed SPIR-V matches shader sources (no SDK required):
   ```powershell
   C:\Python314\python.exe scripts/compile_shaders.py --check
   ```
5. Check both the updated `.comp`/`.glsl` sources, `scripts/compile_shaders.py`, `crates/pemulih-gambar-vulkan/spv/shaders.rs`, and `crates/pemulih-gambar-vulkan/spv/gfisrv2/*.spv` into Git.

### 2. Environment, GPU Rules, and Export

- **Python**: Always use `C:\Python314\python.exe`.
- **Never run on Intel UHD (`device_id=1`)**: Always target RTX 3050 (`device_id=0`, `--vulkan-device 0`, and `--webgpu-backend Vulkan --webgpu-vendor-id 0x10DE` if running WebGPU).
- **Windows sandbox env vars** for Cargo tests (`pemulih-gambar-common` temp tests) and `vulkan`:
  ```powershell
  $env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
  $env:TEMP = "$PWD\target\tmp"
  $env:TMP = "$PWD\target\tmp"
  New-Item -ItemType Directory -Force -Path "$PWD\target\tmp" | Out-Null
  ```
- **Build & sync Python extension**:
  ```powershell
  & C:\Python314\Scripts\maturin.exe build --release --manifest-path crates/pemulih-gambar-py/Cargo.toml --interpreter C:\Python314\python.exe -o target/wheels
  $whl = (Get-ChildItem target/wheels/umzi_native-*.whl | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
  C:\Python314\python.exe -m pip install --force-reinstall --no-deps $whl
  Copy-Item -Force "C:\Python314\Lib\site-packages\pemulih_gambar\_native.pyd" "I:\Work\GitHub\pemulih-gambar-rt\src\pemulih_gambar\_native.pyd"
  ```
- **Export model package** (`models/4x_wtp_MangaScale_GfisrV2.pth`):
  ```powershell
  .\target\release\pemulih-gambar-cli.exe export --kernel gfisrv2 -o target/gfisrv2.ummodel models/4x_wtp_MangaScale_GfisrV2.pth
  ```

### 3. Architecture & Porting Guide (`GFISRv2` vs `FiGSR`)

Reference implementation patterns: `crates/pemulih-gambar-rt/src/kernels/figsr/vulkan.rs` (FFT/Stockham, spectral norms, `rgb[]` FP32 staging) and `crates/pemulih-gambar-rt/src/kernels/moesr/vulkan.rs` (`dispatch_pair` residual + norm fusion).

#### Model constants & weight layout (`crates/pemulih-gambar-rt/src/kernels/gfisrv2/{mod.rs,network.rs,weights.rs,vulkan.rs}`)
- Config header (`CONFIGURATION`): `[3, 3, 4, 48, 24, 128, 30]` (`scale=4`, `CHANNELS=48`, `BLOCKS=24`, `HIDDEN=128`, `FOURIER=30`, `BAND=6`, `FREQ_LANES=64`).
- `Network::host()` (`package.section(3)`) stores **FP32 `OIHW`** weights (`conv`), FP32 `RMSNorm` (`scale[c]`, `offset[c]`), depthwise `bands` (`[BAND, taps]` = `[6, 9]` / `[6, 11]` / `[6, 11]`), `fft.position` (`[60, 9]` depthwise), and `gamma[48]`.
- Validate `package.family == ModelFamily::GFISRv2`, `package.schema == 1`, `CONFIGURATION`, `section(2).is_empty()`, `section(3).len() == net.bytes`, and `section(4).len() == 32`.
- Keep `TilingConstraints { alignment: 1, minimum: 1, internal_border: 0, fixed_spatial_through: 0 }` and shape checks from `gfisrv2/memory.rs::checked_shape`.

#### Graph & kernel design checklist

1. **Input stem & Block-0 norm (`OP_INPUT_CONV_NORM` / `dispatch_pair`)**:
   - `first`: `3 -> 48` (`3×3`, **zero-padded** — verify against legacy `OP_CONV` in `baseline.glsl`, unlike MoESR's reflection pad!).
   - Output `init` (`[N, H, W, 48]`, kept alive until the final tail skip `add(tail_project, init)`) AND block 0 `RMSNorm` (`norm0`) in one pass.
   - Note on `RMSNorm`: legacy `baseline.glsl` computes `den = sqrt(sum(u^2)) * rsqrt(float(C)) + 1e-6` (`fma(v / den, scale, offset)`). Match that exact denominator for all `C ∈ {48, 60, 30}`!

2. **Canonical channel reordering (`block_canon` from `gfisrv2/weights.rs:7-29`)**:
   - In the checkpoint, the 48 branch channels rotate across slots by `(slot + block_idx) % 4`: `kind=0` (Fourier `30`), `kind=1` (`3×3` DW `6`), `kind=2` (`1×11` DW `6`), `kind=3` (`11×1` DW `6`).
   - Permute `b.expand` output channels (`208..256`) and `b.project` input columns (`80..128`) during `pack_weights` into canonical order so every block executes identical offsets:
     - `exp[0..160)`: plain gate pairs (`80` channels = `HIDDEN - CHANNELS`, `% 16 == 0`; interleave `(gate[4], val[4])` or read `exp[0..80)` and `exp[128..208)`).
     - `exp[208..238)`: `30` Fourier channels.
     - `exp[238..244)`: `6` ch `3×3` DW (`bands[0]`).
     - `exp[244..250)`: `6` ch `1×11` DW (`bands[1]`).
     - `exp[250..256)`: `6` ch `11×1` DW (`bands[2]`).
   - **Coopmat alignment**: `CHANNELS = 48`, `HIDDEN = 128`, `2*HIDDEN = 256`, `2*CHANNELS = 96`, `last = 48` (`3*4*4`) are ALL multiples of `16` and `4` (`Halo16_48` / `Halo16_64` work with zero channel padding on all dense `3×3` convolutions!).

3. **Spectral branch (`FOURIER = 30`, critical difference vs `FiGSR`)**:
   - **Why `FiGSR`'s `fft_stockham.comp` cannot be used unchanged**: `FiGSR` had `FOURIER = 8` (`4` complex pairs = `2` `vec4` slots/px -> `264 * 2 = 528` fits in `s_fft[2][528]`). `GFISRv2` has **`FOURIER = 30`** (`15` complex pairs = `8` `vec4` slots/px). Staging all `30` channels at once for `W=256` would need `256 * 8 = 2,048` `vec4`s (`65.5 KB` ping-pong > `48 KB` SMEM).
   - **Recommended fix**: Shard `fft_stockham.comp` over **channel slices** (`4` or `8` real channels = `1` or `2` `vec4` complex slots per workgroup; e.g., `cols = 2` -> `ceil_div(30, 8) = 4` slices for R2C/C2R rows, `ceil_div(30, 4) = 8` slices for C2C cols, covering `N <= 264` in `16.9 KB` SMEM, or `cols = 1` covering `N <= 528`!). Factorize `W` and `H` cleanly via `factor_stockham` and keep chunked direct DFT (`fft_rows.comp` / `fft_cols.comp`) for unfactored/edge dimensions (`rect-65x79`, odd page edges).
   - **Spectral ops (FP32 `rgb[]` staging via `fp32_out = true`)**:
     - `fft.pre`: `RMSNorm` with **`C = 60`** (`rsqrt(60.0)`, not padded `64`!).
     - `fft.position` + residual + `fft.project` + `SpectralGelu`:
       - `fft.position` is a **`60`-ch `3×3` depthwise conv** + residual add (`z + freq`), followed by `fft.project` (`60 -> 60` `1×1` dense conv) and `SpectralGelu`.
       - Note on `fft.project`: `nhwc::Graph::conv` expects NHWC tensors (`data[]`/`quartets[]`), not `rgb[]`. Either pad `60 -> 64` (`FREQ_LANES = 64`) in a `spectral_dw_to_nhwc` op and run `Conv(64 -> 64, 1x1)` (just verify zeroed tail channels `[60..64)`), OR evaluate the `60 -> 60` `1×1` + `SpectralGelu` directly on `rgb[]` in a tiled SMEM/register spectral kernel (`3,600` floats weight fits cleanly in SMEM; test both speed and PSNR against FP32).
     - `irfft2`: zero DC/Nyquist imaginary parts in Hermitian unpacking (see `figsr/fft_stockham.comp`), inverse scaling by `1 / sqrt(H * W)` (`rfft2` ortho normalization = `1 / (H * W)` across forward+inverse), then `fft.post` **`RMSNorm` with `C = 30`**.

4. **Depthwise spatial branches (`bands[0..2]`, `18` channels total)**:
   - Unlike `FiGSR` (dense `4 -> 4` convs), GFISRv2's `bands[0]` (`3×3`), `bands[1]` (`1×11`), and `bands[2]` (`11×1`) are **depthwise `6`-channel convs**.
   - Option: Keep `exp` readable directly or copy `[238..256)` (`18` ch, padded to `24` or packed as three `8`-ch slices) into a tight buffer, run one specialized SMEM-tiled depthwise shader (all `3` kernel shapes or `3` kinds, `16×16` or `32×16` tile) outputting `[N, H, W, 24]` (first `18` valid) or feeding directly into `SiluGate`. Keep branch DW math in FP32 (`load4` -> `fma`) or test `f16vec4` impact on PSNR.

5. **Gate, projection, residual + norm (`SiluGate`, `project`, `ScaledResidual`)**:
   - `SiluGate`: `gate[0..80) = silu(exp[0..80)) * exp[128..208)`, `gate[80..110) = silu(exp[80..110)) * fft_post[0..30)`, `gate[110..128) = silu(exp[110..128)) * dw_branches[0..18)`. All `128` output channels (`HIDDEN`) align cleanly for `project` (`128 -> 48`, `3×3`).
   - `z = Conv(gate, 48, 3x3)`: Note `project` is followed by **`silu(z)`**, then **`ScaledResidual` (`state + z * gamma`)**, then next block's `RMSNorm`!
   - Either reuse `nhwc::Graph::conv_silu` (`silu_kind` on `Graph::new(n, Some(OP_SILU), STAGE_CONV)` if `OP_SILU` is placed in `ops.comp`, saving a separate `silu` pass!) OR compute `silu(z)` inside `norm.comp`'s `NORM_SCALED_RESIDUAL_PAIR` (`dispatch_pair`) alongside `state + silu(z) * gamma` and next block `RMSNorm` (**saves both activation traffic and fusion changes to `nhwc.rs`**!).

6. **Tail & Shuffle (`tail_expand`, `tail_project + init`, `last`, `PixelShuffle`)**:
   - `tail_expand` (`48 -> 96`, `3×3`) -> `OP_SILU` -> `tail_project` (`96 -> 48`, `3×3`) -> `OP_ADD` (`tail_project + init`) -> `last` (`48 -> 48`, `3×3`) -> `OP_SHUFFLE_RGB` (`[N, H, W, 48]` -> planar FP32 `rgb[N, 3, 4*H, 4*W]`).
   - Route `ModelFamily::GFISRv2 => gfisrv2::vulkan::open(package, options)` in `crates/pemulih-gambar-rt/src/kernels/mod.rs` and remove `GFISRv2` from `crates/pemulih-gambar-rt/src/kernels/vulkan/legacy.rs` (cleanup `legacy.rs` only after verifying nothing else uses it).

### 4. Verification & Benchmark Commands

1. **Shader + Rust checks**:
   ```powershell
   C:\Python314\python.exe scripts/compile_shaders.py --check
   cargo fmt --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
2. **`run` vs `run_tiled` parity** (`tile_size=256, batch_size=2, overlap=32`, plus odd shape like `65x79`) across `vulkan-fp32`, `vulkan-mixed`, `vulkan-fp16`, and `vulkan-fp16` (`fp16_accumulation=1`).
3. **Stage profiling (`tile=256, batch=2`)**:
   ```powershell
   $env:PYTHONPATH = 'src;scripts'; $env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
   C:\Python314\python.exe scripts/profile_vulkan.py --model target/gfisrv2.ummodel --image samples/mscale/lb-page-003.png --device 0 --precision fp16 --tile 256 --batch 2
   ```
4. **Full baseline & comparison matrix (`samples/mscale`, `tile=256`, `batch=2`, `overlap=32`)**:
   ```powershell
   $env:PYTHONPATH = 'src;scripts'; $env:VK_LOADER_LAYERS_DISABLE = '~implicit~'
   foreach ($b in 'fp32','native-fp16','native-mixed','inductor','vulkan-fp16','vulkan-mixed','vulkan-fp32') {
       if ($b -like 'vulkan*') {
           C:\Python314\python.exe scripts/benchmark_architectures.py gfisrv2 $b --native-model target/gfisrv2.ummodel --vulkan-device 0
       } elseif ($b -like 'native*') {
           C:\Python314\python.exe scripts/benchmark_architectures.py gfisrv2 $b --native-model target/gfisrv2.ummodel
       } else {
           C:\Python314\python.exe scripts/benchmark_architectures.py gfisrv2 $b
       }
   }
   C:\Python314\python.exe scripts/benchmark_architectures.py gfisrv2 vulkan-fp16 --native-model target/gfisrv2.ummodel --vulkan-device 0 --vulkan-option fp16_accumulation=1 --tag acc16
   C:\Python314\python.exe scripts/benchmark_architectures.py gfisrv2 webgpu-fp16 --webgpu-backend Vulkan --webgpu-vendor-id 0x10DE
   ```
   (For `inductor` on Windows if C++ compile needs OpenMP headers, invoke from VS `vcvars64.bat`; clean up large `output/architecture-baselines/gfisrv2/batch-2/fp32/*.npy` only after comparisons finish.)

### 5. Port status and results (2026-12-13, `vulkanic-rust`)

GFISRv2 now runs on `NhwcSession` (`crates/pemulih-gambar-rt/src/kernels/gfisrv2/vulkan.rs`,
shaders in `crates/pemulih-gambar-vulkan/shaders/gfisrv2/`). The legacy scalar path
(`kernels/vulkan/legacy.rs`, `baseline.glsl`, every `baseline.comp`/`.spv`) is deleted.

Design notes:

- **Expand layout** (both paths): plain `(g, v)` quad pairs `[0, 160)`, branch gates
  `[160, 208)`, branch inputs `[208, 256)` (Fourier `208..238`, then 3×3, 1×11, 11×1).
- **Spectrum**: FP32 `[N, H, bins, 64]` with interleaved `(re, im)` lanes; rows/cols use the
  sliced Stockham FFT (`fft.comp`, direct DFT fallback for unfactorable sizes), and all 16
  complex pairs are processed so the pad lanes stay finite. FP32 tensors and FP32 parameters
  are read through `vec4` views (16-byte aligned offsets).
- **cuFFT C2R quirk**: some cuFFT plans fold the imaginary DC/Nyquist parts into the C2R
  output (`packed_inverse`, measured boundaries). The Vulkan inverse emulates this to match
  the Torch CUDA FP32 reference.
- **Fused FP16 cooperative-matrix block** (`conv.comp`, enabled whenever `coopmat_halo` is
  active): expand writes a 176-channel block tensor `[branch inputs 48 | gate 128]` with
  `silu(g) * v` already applied to the plain part. The gate kernel (kind 1) writes the
  branch gates in place (`Graph::dispatch_in_place`), and project fuses
  `state + silu(z) * gamma` with the next block's RMSNorm. `ExtraPipeline::coopmat` carries
  the FP16-accumulation variant. Without cooperative matrices, the graph uses the common
  convolutions plus `norm.comp` and gate kind 0.

FP32 accuracy against Torch CUDA FP32 (`abl.py`-style direct `run`): 96–120 dB on
`1x7x9`, `1x79x65`, `2x256x256`, `1x128x160` and `1x40x600`.

Stage profile (`tile=256, batch=2`, FP16, GPU ms per call; CUDA FP16 total ≈ 97 ms):

| Build | conv | norm | fft rows | fft cols | spectral | gate | host |
|---|---|---|---|---|---|---|---|
| First NHWC port | 87.5 | 6.8 | 49.1 (both) | — | 34.4 | 20.5 | 207 |
| Interleaved spectrum + `vec4` views | 90 | 7.0 | 10.4 | 12.0 | 17.4 | 20.1 | 175 |
| Fused coopmat block | 108 (incl. norm) | 0 | 10.4 | 12.0 | 17.5 | 11.8 | 162 |
| Fused, `fp16_accumulation=1` | 65 | 0 | 10.0 | 13.5 | 18.5 | 10.8 | 130 |

Page benchmark (`samples/mscale`, tile 256, batch 2, overlap 32, RTX 3050 Laptop, device 0;
PSNR in dB against the FP32 model output; latency is individual batch-1 tile calls):

| Backend | s/page (003 / 004 / 005) | ms/tile (B1 latency) | PSNR pages 003 / 004 / 005 | noise | rect-65x79 |
|---|---|---|---|---|---|
| CUDA native-fp16 | 1.187 / 1.235 / 1.215 | 50.9 / 52.4 / 51.4 | 58.3 / 57.8 / 53.4 | 46.5 | — |
| CUDA native-mixed | ≈1.87 | ≈76 | — | — | — |
| Vulkan fp16 (FP32 accumulation, default) | 1.819 / 1.868 / 1.917 | 79.8 / 78.2 / 77.1 | 66.5 / 66.3 / 62.8 | 55.9 | 55.7 |
| Vulkan fp16 `fp16_accumulation=1` | 1.437 / 1.586 / 1.514 | 61.7 / 67.6 / 62.7 | 57.2 / 56.5 / 53.8 | 46.4 | 46.5 |
| Vulkan mixed (scalar GEMM, before section 6) | 6.143 / 5.963 / 5.965 | 256.9 / 247.5 / 247.4 | — / — / 62.8 | — | 55.7 |
| Vulkan mixed (cooperative matrices, section 6) | 2.024 / 2.098 / 2.095 | 87.5 / 84.6 / 84.8 | 66.5 / 66.2 / 62.8 | 55.8 | 55.7 |
| Vulkan fp32 | 5.370 / 5.570 / 5.414 | 223.1 / 232.7 / 223.2 | — / — / 121.7 | — | 93.7 |

Like CUDA FP16, Vulkan with `fp16_accumulation=1` accumulates in FP16. At matching accuracy it
is 21–28% slower per page than CUDA native-fp16. The default Vulkan FP16 mode keeps FP32
accumulation: it is about 9 dB more accurate and 50–55% slower.

`run` vs `run_tiled`: GFISRv2's Fourier branch is global, so tiler padding changes the
whole tile. Direct `run` and `run_tiled` therefore differ in the same way on CUDA native
and Vulkan (for example, a max difference of 0.94 on a 79×65 crop with both backends).
Tiled parity is covered by the page PSNR above.

Open items:

- With FP32 accumulation, the fused project convolution reaches about 12 TFLOPS. The
  remaining FP16 gap is mostly the convolutions and the spectral kernel (17.5 ms against
  ≈11 ms on CUDA).

### 6. Mixed precision on cooperative matrices (all NHWC families)

Before this change, the shared runtime (`kernels/vulkan/nhwc.rs`) used cooperative matrices
only with FP16 math, so mixed convolutions ran on scalar GEMM at about FP32 speed. Mixed now
uses the cooperative-matrix convolutions (`COMMON_CONV_COOPMAT{,_HALO,_HALO16}_MIXED`): FP16
inputs and weights, FP32 accumulation and FP32 biases. The biases are loaded into an FP32
shared tile that seeds the accumulators exactly. Elementwise shaders are unchanged. MoSR's
mixed output now matches FP16 bit for bit, because its FP16 elementwise shaders already
compute in FP32. GFISRv2's fused block shader stays FP16-only, so its mixed sessions use the
common convolutions.

Each family's default benchmark (`scripts/benchmark_architectures.py <family> vulkan-mixed`,
RTX 3050 Laptop, device 0) was rerun against fresh FP32 references. "Before" and CUDA numbers
come from each family's handoff. Batch time is total batch-size throughput time; latency is
the mean of individual batch-1 tile calls.

| Model | Vulkan mixed before: batch s / ms per tile / PSNR | Vulkan mixed now: batch s / ms per tile / PSNR | CUDA native mixed: batch s / ms per tile | Now vs CUDA |
|---|---|---|---|---|
| SMoSR (b1, 256) | 7.297 / 30.15 / 72.91 | 2.452 / 10.13 / 72.69 | — (FP16 1.988 / 8.21) | — |
| GateRV2 (b16, 128) | 4.135 / 10.45 / 78.15 | 2.243 / 5.33 / 78.15 | 1.878 / 4.09 | +19% |
| FiGSR (b1, 256) | 31.804 / 131.42 / 68.11 | 14.938 / 61.73 / 68.22 | 13.975 / 57.75 | +7% |
| MoESR (b2, 256) | 47.761 / 675.73 / 70.75 | 12.626 / 174.93 / 70.76 | 10.868 / 150.68 | +16% |
| MoSR (b1, 512) | 23.395 / 974.78 / 72.92 | 7.055 / 293.95 / 73.00 | 6.201 / 258.36 | +14% |
| MoSR-L (b1, 512) | 24.220 / 1009.17 / 69.45 | 8.486 / 353.58 / 69.45 | 7.874 / 328.07 | +8% |
| MoSR-T (b1, 512) | 3.971 / 165.44 / 80.49 | 1.271 / 52.97 / 80.82 | 1.243 / 51.80 | +2% |
| GFISRv2 (b2, 256, s/page) | ≈6.0 / ≈250 / 62.8 (page 005) | ≈2.07 / ≈85.6 / 62.8 | ≈1.87 / ≈76 | ≈+10% |

The SSIMULACRA2 means are unchanged within 0.1 points. On 256×256 crops of
`samples/4x-test`, cooperative-matrix mixed scores 0.05–0.08 dB higher PSNR than the old GEMM
mixed path for MoSR, MoSR-T and SMoSR.

## FP32 spectral shared-memory padding (2026-12-17)

`crates/pemulih-gambar-cuda/cuda/kernels/gfisrv2/kernels.cu`: padded the
transposed FP32 `spectral_proj_gelu_unpack_f32` `w/a` buffers and the FP32
`spectral_dw_res_nhwc` tile from 64 to 68 floats (16-byte aligned `float4`
loads, transposed writes go from 32-way to 4-way bank conflicts). Guarded by
`__CUDA_ARCH__ >= 800`: Turing (`sm_75`, 64 KB shared/SM) keeps the original
64-float layout and shared sizes (30,720 B and 28,160 B); `sm_86`/`sm_89`/`sm_120`
use 32,640 B and 29,760 B and keep 3 blocks/SM (verified on RTX 4090 occupancy
API; ptxas sm_75 confirms old sizes). Outputs are bit-identical because FMA
order is unchanged.

RTX 4090 isolated timings (`nvcc -arch=sm_89`): `spectral_proj_gelu_unpack_f32`
improved from 0.0082 to 0.0076 ms (1x bins 1024), 0.0084 to 0.0079 (1x bins
4096), 0.0090 to 0.0086 (2x 4096), and 0.0299 to 0.0227 ms (2x bins 16384,
-24%); `spectral_dw_res_nhwc_f32` improved from 0.0108 to 0.0098 ms (1x 128),
0.0335 to 0.0301 (1x 256), 0.0554 to 0.0494 (2x 256, -11%). End-to-end on
RTX 4090 with cuDNN cached plans (`4x_wtp_MangaScale_GfisrV2`, 1x256x256 mixed,
30 calls, three alternating rounds) the output was bit-identical (`PSNR = inf`)
and median tile latency fell from 8.63 / 8.47 / 9.07 ms to 8.41 / 8.21 / 8.22 ms
(minimum 8.57 / 8.43 / 8.49 to 8.33 / 8.13 / 8.14), about 3-5%. FP16 uses the
F16 spectral kernels and is unchanged. Full-page Torch/SSIMULACRA2 validation
still needs the reference host. See
[CUDA Ada/Blackwell tuning](cuda-sm89-blackwell-tuning.md).
