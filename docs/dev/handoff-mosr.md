# MoSR handoff

Status: Exporter, package schema, native CUDA/C++ runtime (`native/kernels/mosr/`), validation, and baseline benchmarks (`fp32`, `rtx`, `native-fp32`, `native-mixed`, `native-fp16`) are complete across `mosr`, `mosr-l`, and `mosr-t`. TorchInductor FP16 (`inductor`) hit `WinError 623` inside the Windows AppContainer sandbox when Triton launched `tcc.exe` and remains pending outside the sandbox.

## Workload

- Main checkpoint: `models/4x_umzi_digital_art_mosr_v2.pth` (family `mosr`).
- 4x large checkpoint, used for validation: `models/4x_umzi_digital_art_mosr_l.pth`
  (family `mosr-l`).
- 2x checkpoint, checked for inference and baseline parity:
  `models/2x_umzi_digital_art_mosr_t.pth` (family `mosr-t`).
- Images: the four 900×1350 JPEGs in `samples/4x-test`.
- Batch 1, 512×512 input tiles, zero overlap, replicate padding on edge tiles,
  six tiles per image. The renders are cropped to scale × the source size.
- Native targets: mixed, FP16, and FP32. MoSR is the only family in this
  round that targets native FP32.

## Checkpoint and architecture

Resselt 1.4.1 detects all three files as `mosr`. All three store FP32 weights.

| Checkpoint | Scale | Blocks | Dim | Upsampler | Kernel | Expansion | Parameters |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `4x_umzi_digital_art_mosr_v2.pth` | 4 | 24 | 64 | `gps` | 7 | 1.5 | 4,481,472 |
| `4x_umzi_digital_art_mosr_l.pth` | 4 | 24 | 64 | `gps` | 17 | 1.5 | 4,850,112 |
| `2x_umzi_digital_art_mosr_t.pth` | 2 | 5 | 48 | `dys` | 7 | 1.5 | 592,355 |

MoSR L differs from v2 only in the depthwise kernel: 17×17 instead of 7×7. The
native kernel takes `blocks`, `dim`, `hidden`, `kernel_size`, `scale`,
`upsampler` (`ps`, `gps`, `dys`), and `dysample_groups` from package section 1
rather than hardcoding them.

`conv_ratio` is 1.0 and in/out channels are 3 for all three checkpoints. The body
consists of a 3×3 stem, `blocks` `GatedCNNBlock`s (channel LayerNorm, 3×3
expansion to `2 * hidden`, depthwise `K×K` convolution on `dim` channels, Mish
gate, 3×3 projection + Mish, and `shortcut - 0.5` residual), a 3-conv body tail
(`dim -> 2*dim -> dim -> dim`), and a `ConvBlock` global shortcut added as
`gblocks(x) + (shortcut(x) - 0.5)`. The 4x tail `gps` averages 8
geometric-ensemble predictions before pixel shuffle; the 2x tail `dys` uses
DySample (`offset`, `scope`, bilinear `grid_sample`, `end_conv`).

## Package and native design

- **Package format:** Family `7`, schema `1`. Section 1 packs 10 `uint32`s
  (`in_ch, out_ch, scale, blocks, dim, hidden, kernel_size, upsampler, dysample_groups, flags`).
  Section 3 stores all weights and biases in FP32 (OIHW for convolutions) on
  256-byte boundaries. Section 4 stores the source checkpoint SHA-256.
- **Native FP32 (`precision="fp32"`):** NCHW layout, strict FP32 cuDNN plans
  (filtering out Tensor Core and reduced-precision engines), FP32 pointwise
  LayerNorm/Mish/depthwise/upsample kernels, and FP32 RGB I/O.
- **Native mixed (`precision="mixed"`):** NHWC FP16 feature activations and
  weights with FP32 convolution accumulation, FP32 pointwise math/norms/biases,
  and FP32 RGB I/O.
- **Native FP16 (`precision="fp16"`):** NHWC FP16 feature activations and
  weights with FP16 convolution accumulation (per-shape fallback to FP32
  accumulation only if no half-accumulation plan exists), FP32 pointwise math,
  and FP16 RGB I/O.
- **Options and caching:** Supports `fused_gate` (0 or 1, default 1; enables
  Tensor Core fused `expand_gate` / `project_res_norm` and coalesced planar
  depthwise gating for `(dim=64, hidden=96)` or `(dim=48, hidden=72)` with
  `kernel_size=7` or `17` in mixed and FP16), `dw_fp16` (0 or 1, default 1;
  uses packed `half2` `__hfma2` accumulation inside planar depthwise gating
  when running `precision="fp16"` with `fused_gate=1`), `fold_gps` (0 or 1,
  default 0; folds the `8×` GPS ensemble head into a single `dim→48` conv and
  shrinks body scratch, saving `44 MiB` activation memory at `512×512` at a ~3 dB
  FP16 tail PSNR cost), `workspace_mib` (0–4096, default 512), and disk plan
  caching (`mosr_<key>.umplan` under `cache_dir`, `plan_schema=4`). Reports
  diagnostics `timed_plans`, `plan_workspace_bytes`,
  `peak_plan_workspace_bytes`, and `fp16_fallback_plans`.

## Baseline measurements

Measured on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), driver 610.62,
Python 3.14.5, Torch 2.15.0+cu132, cuDNN 9.26, Resselt 1.4.1, ONNX Runtime
TensorRT-RTX provider 0.5.0. Reports, raw-float `.npy` outputs, and PNG renders
are in `output/architecture-baselines/{mosr,mosr-l,mosr-t}/batch-1/`.

### `mosr` (`4x_umzi_digital_art_mosr_v2.pth`, 4x, k=7, `gps`)

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | 23.575 | 5839.16 | 973.19 | 0.206 | Reference | Reference | 1392.16 |
| TensorRT-RTX FP16 | 6.948 | 1738.83 | 289.80 | 0.699 | 63.28 | 87.12 / 86.11 | 500.44 |
| Native FP32 | 16.046 | 4009.04 | 668.17 | 0.303 | 140.29 | 89.43 / 88.05 | 598.00 |
| Native mixed | 8.992 | 2262.65 | 377.11 | 0.541 | 69.74 | 87.40 / 86.22 | 370.00 |
| Native FP16 | 7.213 | 1790.17 | 298.36 | 0.674 | 64.46 | 87.23 / 86.13 | 372.66 |

Native buffer breakdown at `1×3×512×512`:
- FP32: 17.10 MiB weights, 448.00 MiB activations, 2.35 MiB workspace, 51.00 MiB RGB I/O.
- Mixed: 8.73 MiB weights, 224.00 MiB activations, 0 B workspace, 51.00 MiB RGB I/O.
- FP16: 8.73 MiB weights, 224.00 MiB activations, 0 B workspace, 25.50 MiB RGB I/O.

### `mosr-l` (`4x_umzi_digital_art_mosr_l.pth`, 4x, k=17, `gps`)

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | — | 9038.28 | 1506.38 | 0.135 | Reference | Reference | 1316.81 |
| TensorRT-RTX FP16 | 13.409 | 3364.49 | 560.75 | 0.362 | 62.04 | 86.77 / 85.78 | 533.27 |
| Native FP32 | 27.691 | 6902.59 | 1150.43 | 0.176 | 138.64 | 89.15 / 87.76 | 601.34 |
| Native mixed | 16.487 | 4096.14 | 682.69 | 0.295 | 67.65 | 87.00 / 85.90 | 372.00 |
| Native FP16 | 14.806 | 3700.83 | 616.81 | 0.328 | 63.27 | 86.89 / 85.93 | 370.00 |

### `mosr-t` (`2x_umzi_digital_art_mosr_t.pth`, 2x, k=7, `dys`)

In PyTorch FP32, `mosr-t` reserved 4376 MiB and left 0 bytes free on the 4 GiB card due to the DySample tail at 1024×1024. The native session fuses DySample grid-coord calculation and bilinear sampling into a single pass over the activation arena, cutting peak VRAM above background from 2730.57 MiB to 372.00 MiB (FP32) / 207.75 MiB (FP16). TensorRT-RTX FP16 runs DySample grid coordinates in FP16, dropping pooled PSNR to 41.77 dB (`85.36 / 84.48` SSIMULACRA2), while native FP16 keeps coordinates and interpolation in FP32 (`67.00 dB`, `89.67 / 89.09`).

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch CUDA FP32 | 4.012 | 1002.39 | 167.06 | 1.211 | Reference | Reference | 2730.57 |
| TensorRT-RTX FP16 | 1.282 | 315.56 | 52.59 | 3.792 | 41.77 | 85.36 / 84.48 | 495.84 |
| Native FP32 | 3.003 | 759.46 | 126.58 | 1.618 | 128.26 | 91.52 / 90.48 | 372.00 |
| Native mixed | 1.792 | 449.38 | 74.90 | 2.712 | 70.35 | 89.77 / 89.08 | 212.00 |
| Native FP16 | 1.396 | 352.80 | 58.80 | 3.480 | 66.72 | 89.70 / 89.01 | 207.75 |

## Optimization passes

CUPTI profiling on the baseline build (`output/mosr-session/profile_control.json`,
`1×3×512×512`) showed the 24 GatedBlocks dominated runtime across all three
precisions:
- **FP16 (`305.43 ms`):** `dw_gate_nhwc` `141.52 ms` (46.3%, reading 4 of 192
  channels per block in NHWC stride), `64→192` + `96→64` cuDNN convolutions
  `103.27 ms` (33.8%), `layer_norm_nhwc` `19.57 ms` (6.4%),
  `mish_bias_residual_nhwc` `14.94 ms` (4.9%), and `plain_gate_nhwc` `10.95 ms`
  (3.6%).
- **Mixed (`379.89 ms`):** `64→192` + `96→64` cuDNN `176.61 ms` (46.5%),
  `dw_gate_nhwc` `139.15 ms` (36.6%), `layer_norm_nhwc` `16.84 ms` (4.4%),
  `mish_bias_residual_nhwc` `15.31 ms` (4.0%), and `plain_gate_nhwc` `9.14 ms`.
- **FP32 (`676.97 ms`):** cuDNN Winograd `128×128` `449.73 ms` (66.4%),
  `dw_gate_nchw_f32` `126.86 ms` (18.7%), `layer_norm_nchw_f32` `41.43 ms`,
  `mish_bias_residual_nchw_f32` `31.21 ms`, and `plain_gate_nchw_f32` `14.82 ms`.

Four optimization passes were implemented and benchmarked against the untouched
baseline (`control = output/mosr-session/native-win/umzi_native.dll`):

1. **Pass 1 (`p1-win` — unrolled 8-ch DW gate + vectorized plain gate + fused residual/LayerNorm):**
   Specialized `dw_gate_nhwc_8ch_k{7,17}` (`8` channels/block with `uint4` loads/stores),
   vectorized `plain_gate_nhwc_vec8`, fused `bias_norm_{nhwc,nchw_f32}` and
   `mish_residual_norm_{nhwc,nchw_f32}` across consecutive blocks, and added
   unrolled `dw_gate_nchw_f32_k{7,17}` (`16×16` tiles, later upgraded to 2-row
   128-thread tiling). Also serves as the fallback path (`fused_gate=0` and `mosr-t`).
2. **Pass 2 (`p2-win` — Tensor Core `expand_gate` / `project_res_norm` + coalesced planar DW gate):**
   For `dim=64`, `hidden=96`, `kernel_size=7` or `17` in FP16/mixed (controlled
   by `fused_gate`, default `1`):
   - `mosr_expand_gate_{fp16,mixed}` (`8×16` spatial tile, 384 threads, `swizzle16`
     `cp.async` double-buffering, `m16n8k16`) fuses `fc1` (`64→192`) with
     `plain_gate` directly into dense `[N, H, W, 32]` `plain_gated` (`64 B/px`)
     and writes `fc1`-biased depthwise inputs (`dw_v`) and gates (`dw_g`) in
     coalesced planar 8-channel slices (`[8, N*H*W, 8]`) via warp-quad transposes.
   - `mosr_dw_gate_planar_k{7,17}` loads coalesced `uint4` halos into `half[8]`
     shared memory (no global bias re-reads, zero 192-channel NHWC stride waste),
     evaluates two vertically adjacent pixels per thread with `(K+1)` vertical
     reuse, and writes coalesced `[8, N*H*W, 8]` `dw_gated`.
   - `mosr_project_res_norm_{fp16,mixed}` (and final-block `mosr_project_res_*`)
     runs `fc2` (`96→64`) reading both `plain_gated` and `dw_gated` directly into
     `swizzle16`, fuses `fast_mish(x + bias) + (state - 0.5f)` with quad-transposed
     `uint4` `state` I/O, and computes next-block `LayerNorm` via `quad_sum` in
     registers. Eliminates all block cuDNN plans and retains `0 B` workspace in
     `mosr`/`mosr-l` FP16/mixed. Also upgraded FP32 `dw_gate_nchw_f32_k{7,17}` to
     2 vertically adjacent pixels/thread (`128` threads/block).
3. **Pass 3 (`p3-win` — SM86 occupancy carveout + `16×32` `w_smem` planar DW + smem FP32 norm):**
   Set `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = CU_SHAREDMEM_CARVEOUT_MAX_SHARED`
   for Tensor Core and shared-memory kernels, eliminated double-buffered `b_frag`
   register pressure in mixed accumulation, upgraded `mosr_dw_gate_planar_k7` to a
   `16×32` tile (`256` threads) with `[tap][8]` shared weight caching (`~20–23 ms`
   in `mosr`, ~6–7× faster than control's `141.5 ms`), and replaced 64-element
   per-thread FP32 array spills in `mish_residual_norm_nchw_f32` /
   `bias_norm_nchw_f32` with bank-conflict-free warp-strided shared memory.
4. **Pass 4 (`p4-win` — precision-specific fragment prefetch):**
   Restored double-buffered `b_frag[2][4][4]` for FP16 (`HalfAccumulate=true`)
   while keeping single `b_frag[4]` for mixed (`HalfAccumulate=false`).
5. **Pass 5 (`p5-win` — unified `gated_planar` + `mosr-t` `(dim=48, hidden=72)` tensor-core gating):**
   Unified `plain_gated` and `dw_gated` into a single contiguous planar buffer
   `gated_planar[Hidden/8, N*H*W, 8]` (removing the `ks` branch inside
   `project_res_norm`) and parameterized `mosr_expand_gate` /
   `mosr_project_res_norm` for both `(64, 96)` and `(48, 72)` (`mosr-t`). On
   `dim=48, hidden=72`, the `72`-channel input spans 5 `swizzle16` slices (`9`
   planar 8-channel chunks with the 10th chunk zero-filled by `copy_async`) and
   removes all body cuDNN convolutions across `mosr-t` too.
6. **Pass 6–7 (`p7-win` — `16×32` `k=17` DW tiling + `half2` DW math + optional `fold_gps`):**
   - Extended the `16×32` (`256`-thread, `[tap][8]` shared-weight) planar DW
     tiling to `k=17` (`mosr-l`) and added packed `half2` (`__hfma2`) DW
     accumulation (`dw_fp16=1`, default `1` in FP16) with pre-converted `uint4`
     FP16 weights.
   - Added host-side `8×` GPS tail folding (`fold_gps=1`) plus shrunk `fused_gate`
     body activation arena (`44 MiB` saved at `512×512`). Controlled `2×2` crop
     ablation (`1×3×512×512` `image_001.jpg`) showed `fold_gps=1` drops FP16 PSNR
     by `-3.05 to -3.91 dB` (confirmed directly in PyTorch: unfolded FP16
     `mse=4.792e-09` vs folded `8.471e-08` because the 8 GPS heads cancel FP16
     rounding noise), whereas `dw_fp16=1` preserves crop PSNR (`67.03 vs 67.01 dB`
     on `mosr`, `64.35 vs 64.36 dB` on `mosr-l`) while speeding up `mosr-l` by
     `35.8 ms`. Accordingly, `p7-win` defaults to `dw_fp16=1` and `fold_gps=0`.

### Alternating A/B progression (`mosr`, `1×3×512×512`, `scripts/ab_mosr_builds.py`)

Measured in a single process alternating `control` through `p4` (`6 rounds × 3 calls`) and `p4` vs `p5` (`6 rounds × 3 calls`, median ms per batch-1 tile):

| Precision | `control` (ms) | `p1` (ms) | `p2` (ms) | `p3` (ms) | `p4` (ms) | `p5` vs `p4` (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fp16` | 307.90 | 267.35 | 183.51 | 168.95 | 167.21 | **167.54** (`p4`: 171.96) |
| `mixed` | 382.08 | 339.11 | 265.46 | 253.29 | 265.77 | **239.05** (`p4`: 259.31) |
| `fp32` | 697.10 | 675.26 | 640.35 | **629.95** | 630.91 | — |

Alternating `p5` vs `p7` (`6 rounds × 3 calls`, `1×3×512×512`, median ms per batch-1 tile):

| Family | `fp16` `p5` → `p7` (ms) | `mixed` `p5` → `p7` (ms) |
| --- | --- | --- |
| `mosr` | `179.70 → 171.50` (**-4.6%**) | `249.67 → 245.21` |
| `mosr-l` | `263.29 → 225.57` (**-14.3%**) | `348.21 → 314.72` (**-9.6%**) |
| `mosr-t` | `34.84 → 33.71` (**-3.2%**) | `44.24 → 45.87` |

Option parity check (`mosr`, `1×3×64×64`, `p4-win`): `fused_gate=1` vs `fused_gate=0` gives `mse = 1.999e-06` (`max_abs = 8.301e-03`) in FP16 and `mse = 4.753e-07` (`max_abs = 4.700e-03`) in mixed.

## Optimized measurements (`p7-win` / `p5-win` FP32)

Reports and outputs are in `output/architecture-baselines/{mosr,mosr-l,mosr-t}/batch-1/native-*-optimized/` (`native-fp16-optimized` and `native-mixed-optimized` from `p7-win`; `native-fp32-optimized` from `p5-win`).

### `mosr` optimized (`4x_umzi_digital_art_mosr_v2.pth`)

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP32 (`optimized`) | 15.037 | 3750.03 | 625.00 | 0.323 | 140.21 | 89.42 / 88.00 | 602.19 |
| Native mixed (`optimized`) | 6.020 | 1502.18 | 250.36 | 0.807 | 69.85 | 87.37 / 86.12 | 370.00 |
| Native FP16 (`optimized`) | **3.841** | **958.77** | **159.80** | **1.265** | 64.58 | 87.21 / 86.04 | **363.06** |
| Native FP16 (`p6`, `fold_gps=1`) | 3.678 | 917.10 | 152.85 | 1.321 | 61.12 | 86.46 / 85.74 | 320.69 |

Relative to the `control` baseline and TensorRT-RTX FP16:
- **Native FP16:** `298.36 → 159.80 ms/tile` (**1.87×** faster than baseline; **1.81×** faster per-image median than TensorRT-RTX FP16's `289.80 ms/tile` while delivering +1.30 dB higher PSNR and **137 MiB** lower peak VRAM; opt-in `fold_gps=1` reaches `152.85 ms/tile` and `320.69 MiB`).
- **Native mixed:** `377.11 → 250.36 ms/tile` (**1.51×** faster than baseline; **1.16×** faster than TensorRT-RTX FP16 at 69.85 dB PSNR).
- **Native FP32:** `668.17 → 625.00 ms/tile` (**1.07×** full-page, **1.11×** A/B).

### `mosr-l` optimized (`4x_umzi_digital_art_mosr_l.pth`, k=17)

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP32 (`optimized`) | 21.062 | 5261.14 | 876.86 | 0.231 | 138.87 | 89.18 / 87.79 | 605.03 |
| Native mixed (`optimized`) | 7.879 | 1974.47 | 329.08 | 0.617 | 67.91 | 87.02 / 86.04 | 372.00 |
| Native FP16 (`optimized`) | **5.260** | **1316.98** | **219.50** | **0.924** | 62.70 | 86.87 / 85.92 | **372.00** |
| Native FP16 (`p6`, `fold_gps=1`) | 4.958 | 1192.50 | 198.75 | 0.980 | 59.80 | 86.73 / 85.76 | 326.19 |

- **Native FP16:** `616.81 → 219.50 ms/tile` (**2.81×** faster than baseline; **2.55×** faster per-image median than TensorRT-RTX FP16's `560.75 ms/tile`, with +0.66 dB PSNR, +0.10/+0.14 SSIMULACRA2, and **161 MiB** lower peak VRAM).
- **Native mixed:** `682.69 → 329.08 ms/tile` (**2.07×** faster than baseline; **1.70×** faster than TensorRT-RTX FP16 with +5.87 dB PSNR and **161 MiB** lower peak VRAM).
- **Native FP32:** `1150.43 → 876.86 ms/tile` (**1.31×** faster).

### `mosr-t` optimized (`2x_umzi_digital_art_mosr_t.pth`, dim=48, hidden=72, `dys`)

| Backend | Total s | Median ms/image | Median page avg ms/tile | Input MPx/s | Pooled PSNR (dB) | Mean / Min SSIMULACRA2 | Device peak above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP32 (`optimized`) | 2.731 | 684.49 | 114.08 | 1.780 | 128.22 | 91.45 / 90.35 | 372.00 |
| Native mixed (`optimized`) | 1.045 | 265.37 | 44.23 | 4.649 | 70.12 | 89.70 / 89.08 | **196.25** |
| Native FP16 (`optimized`) | **0.685** | **170.85** | **28.48** | **7.099** | 64.91 | **89.63 / 88.98** | 200.00 |

- **Native FP16:** `58.80 → 28.48 ms/tile` (**2.06×** faster full-page vs baseline; **1.85×** faster than TensorRT-RTX FP16's `52.59 ms/tile` while preserving DySample fidelity at **+23.14 dB PSNR**, **89.63 vs 85.36** mean SSIMULACRA2, and **296 MiB** lower peak VRAM).
- **Native mixed:** `74.90 → 44.23 ms/tile` (**1.69×** faster than baseline; **1.19×** faster than TensorRT-RTX FP16 at **70.12 dB** PSNR and **300 MiB** lower peak VRAM).
- **Native FP32:** `126.58 → 114.08 ms/tile` (**1.11×** faster).

## Verification commands

```powershell
$env:PYTHONPATH = 'src;scripts'
$py = 'C:\Python314\python.exe'
& $py scripts/build_native.py --arch sm_86 --nvrtc-root output/nvrtc-13.0/nvidia/cu13 --output output/mosr-session/p7-win
& $py scripts/validate_mosr_session.py --library output/mosr-session/p7-win/umzi_native.dll --cli output/mosr-session/p7-win/umzi_native.exe --output output/mosr-session/val-p7
& $py scripts/ab_mosr_builds.py --model output/mosr-session/val-p7/mosr-l.ummodel --precisions fp16 mixed --cache-dir output/mosr-session/ab-cache p5=output/mosr-session/p5-win/umzi_native.dll p7=output/mosr-session/p7-win/umzi_native.dll
foreach ($f in @('mosr', 'mosr-l', 'mosr-t')) {
    foreach ($b in @('native-mixed', 'native-fp16')) {
        & $py scripts/benchmark_architectures.py $f $b --native-model "output/mosr-session/val-p7/$f.ummodel" --native-library output/mosr-session/p7-win/umzi_native.dll --native-cache-dir output/mosr-session/bench-cache-p7 --tag optimized
    }
}
```

## Next

1. Run TorchInductor FP16 (`benchmark_architectures.py mosr inductor`) outside the Windows sandbox if an updated Inductor baseline is needed.

## NHWC Vulkan Runtime (`NhwcSession`)

MoSR was ported from the legacy scalar NCHW Vulkan path onto `NhwcSession` (`crates/pemulih-gambar-rt/src/kernels/mosr/vulkan.rs`, `crates/pemulih-gambar-vulkan/shaders/mosr/`) supporting FP16, mixed, and FP32 modes across all upsampler variants (`gps`, `ps`, `dys`):

- **Coalesced planar depthwise gating (`gate_split.comp`, `dw_conv.comp`)**: `gate_split` reads `fc1` (`2*hidden`) once with `4` threads/pixel, fuses plain gating (`mish(fc[0..plain]) * fc[hidden..hidden+plain]`) into `plain_gate[plain]`, applies `mish` to branch gates, and packs both `dw_in` and `br_mish` into coalesced 8-channel planar slices (`[2, dim/8, N*H*W, 8]`). `dw_conv` processes `8` channels per workgroup (`32×16` tiles with `2` vertical pixels/thread and specialized `FIXED_K=7` (`14.2 KB` SMEM) / `FIXED_K=17` (`29.2 KB` SMEM) shared-memory staging and `f16vec4` FMA accumulation in `HALF_STORAGE`, and `16×8` FP32 tiles in `!HALF_STORAGE`), eliminates strided `192 B` read-modify-write traffic, and `gate_merge` reassembles `[plain, dw]` contiguously for `fc2`.
- **Fused LayerNorm & shortcut/tail ops (`ops.comp`, `norm.comp`)**: Fused zero-padded `3 -> dim` `stem` + block-0 `LayerNorm` (`OP_INPUT_STEM_NORM`), fused `mish(update) + x - 0.5` + next-block `LayerNorm` (`NORM_SHIFTED_RESIDUAL_PAIR` via `dispatch_pair`), zero-padded `3 -> dim` `sc0 + mish` (`OP_SC0_MISH`), and `OP_TAIL_MERGE_SC11` fusing `tail2 + mish(sc1) + sc11(rgb) - 0.5`.
- **FP32-precise upsamplers (`ops.comp`)**: `OP_ENSEMBLE_SHUFFLE` (`gps`/`ps`) and vectorized `OP_DYSAMPLE` + `OP_DYS_END_RGB` (`dys`, evaluating sampling coordinates, sigmoid modulation, bilinear interpolation, and the final `dim -> 3` 1×1 RGB projection in FP32).

### Vulkan vs CUDA / Inductor / WebGPU Rerun (`samples/4x-test`, `batch = 1`, `tile = 512`, `overlap = 0`, 24 tiles)

All GPU backends ran on RTX 3050 Laptop GPU (`vulkan-device 0`, WebGPU `Vulkan` adapter `0x10DE`). Reports are in `output/architecture-baselines/{mosr,mosr-l,mosr-t}/batch-1/`.

#### `mosr` (`4x_umzi_digital_art_mosr_v2.pth`, k=7, `gps`)

| Backend | Total (s) | Mean ms/tile (Med) | Input MPx/s | PSNR (dB) | SSIMULACRA2 (mean / min) | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch FP32 | 22.796 | 949.85 (948.42) | 0.213 | Reference | — | 2172.75 (1302.00) |
| TorchInductor FP16 | 8.687 | 361.98 (361.54) | 0.559 | 68.09 | 87.36 / 86.09 | 1565.23 (630.00) |
| Native CUDA FP16 | 3.737 | 155.71 (150.29) | 1.301 | 64.72 | 87.27 / 86.14 | 1067.29 (266.00) |
| Native CUDA mixed | 6.201 | 258.36 (245.50) | 0.784 | 69.85 | 87.41 / 86.22 | 1101.41 (300.00) |
| ORT WebGPU FP16 (`Vulkan`) | 35.117 | 1463.22 (1439.76) | 0.138 | 64.03 | 87.22 / 86.05 | 2907.27 (1972.04) |
| **Vulkan FP16 (default)** | **7.289** | **303.70 (297.27)** | **0.667** | **72.87** | **87.41 / 86.24** | **1125.07 (323.66)** |
| **Vulkan FP16 (`fp16_accumulation=1`)** | **5.579** | **232.47 (231.38)** | **0.871** | **66.43** | **87.28 / 86.24** | **1125.07 (323.66)** |
| Vulkan mixed | 23.395 | 974.78 (971.10) | 0.208 | 72.92 | 87.50 / 86.32 | 1123.57 (322.16) |
| Vulkan FP32 | 24.092 | 1003.83 (977.47) | 0.202 | 135.48 | 89.00 / 87.62 | 1388.32 (586.91) |

#### `mosr-l` (`4x_umzi_digital_art_mosr_l.pth`, k=17, `gps`)

| Backend | Total (s) | Mean ms/tile (Med) | Input MPx/s | PSNR (dB) | SSIMULACRA2 (mean / min) | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch FP32 | 36.117 | 1504.86 (1502.29) | 0.135 | Reference | — | 2174.75 (1304.00) |
| TorchInductor FP16 | 112.524 | 4688.52 (4605.75) | 0.043 | 68.62 | 87.01 / 85.94 | 1588.38 (653.15) |
| Native CUDA FP16 | 5.140 | 214.17 (208.59) | 0.946 | 62.70 | 86.87 / 85.92 | 1069.41 (268.00) |
| Native CUDA mixed | 7.874 | 328.07 (325.26) | 0.617 | 67.91 | 86.99 / 85.85 | 1201.85 (400.44) |
| ORT WebGPU FP16 (`Vulkan`) | 40.294 | 1678.92 (1640.95) | 0.121 | 64.73 | 86.89 / 85.84 | 2907.27 (1972.04) |
| **Vulkan FP16 (default)** | **8.656** | **360.67 (360.72)** | **0.561** | **69.39** | **87.06 / 85.94** | **1125.76 (324.35)** |
| **Vulkan FP16 (`fp16_accumulation=1`)** | **6.527** | **271.94 (260.32)** | **0.745** | **63.11** | **86.83 / 85.73** | **1125.76 (324.35)** |
| Vulkan mixed | 24.220 | 1009.17 (987.97) | 0.201 | 69.45 | 87.11 / 85.98 | 1124.26 (322.85) |
| Vulkan FP32 | 33.179 | 1382.45 (1359.61) | 0.146 | 134.02 | 88.69 / 87.42 | 1389.76 (588.35) |

#### `mosr-t` (`2x_umzi_digital_art_mosr_t.pth`, k=7, `dys`)

| Backend | Total (s) | Mean ms/tile (Med) | Input MPx/s | PSNR (dB) | SSIMULACRA2 (mean / min) | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Torch FP32 | 4.092 | 170.51 (170.29) | 1.188 | Reference | — | 3837.52 (2966.77) |
| TorchInductor FP16 | 2.063 | 85.96 (84.19) | 2.356 | 68.97 | 89.74 / 89.11 | 1401.15 (460.52) |
| Native CUDA FP16 | 0.905 | 37.73 (37.80) | 5.368 | 66.68 | 89.67 / 89.05 | 1069.91 (168.00) |
| Native CUDA mixed | 1.243 | 51.80 (50.25) | 3.909 | 70.12 | 89.81 / 89.13 | 1117.23 (182.00) |
| ORT WebGPU FP16 (`Vulkan`) | 7.329 | 305.36 (300.01) | 0.663 | 41.73 | 85.21 / 84.32 | 2214.17 (1273.54) |
| **Vulkan FP16 (default)** | **1.368** | **57.01 (57.27)** | **3.552** | **79.17** | **90.02 / 89.18** | **993.63 (192.22)** |
| **Vulkan FP16 (`fp16_accumulation=1`)** | **1.118** | **46.56 (47.35)** | **4.349** | **75.11** | **89.79 / 89.17** | **993.63 (192.22)** |
| Vulkan mixed | 3.971 | 165.44 (162.14) | 1.224 | 80.49 | 90.02 / 89.32 | 992.13 (190.72) |
| Vulkan FP32 | 3.840 | 159.98 (156.33) | 1.266 | 127.84 | 91.44 / 90.33 | 1161.51 (360.10) |

Note: `run` vs `run_tiled(tile_size=64, overlap=0, batch_size=1)` verified bit-exact after uint8 quantization (`diff = 0`) across `mosr`, `mosr-l`, and `mosr-t` for `vulkan-fp32`, `vulkan-mixed`, `vulkan-fp16`, and `vulkan-fp16` (`fp16_accumulation=1`).

