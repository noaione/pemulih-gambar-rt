# DAT2 handoff

Status: export, the CUDA runtime in `fp32`, `mixed` and `fp16`, Python bindings (`Dat2Model`), parity checks, and the benchmarks are done. Vulkan is done too (2026-12-17): [Vulkan port](vulkan-esrgan-span-fdat-dat2.md).

Where things stand:

- `fp16` renders the four test pages in 22.5–23.6 s at overlap 32 and peaks at 156 MiB of VRAM, against 34.7–35.4 s and 340 MiB for libaji. See [Pass 2](#pass-2-vram-2026-12-16).
- The [full comparison](#full-comparison-samples4x-test-4-images-96--256256-tiles) and its per-image tables are from before optimization. Current numbers, limits, and next candidates are in the [Optimization log](#optimization-log).
- User-facing options are in the [quickstart](../quickstart.md#dat2).

## Overlap 32 against libaji (2026-12-16)

Same checkpoint and images, tile 256, **overlap 32**, batch 1. Each side tiles the page itself on the GPU: `aji_img_upscale` with even tiles, and `run_tiled(tiling="even")`. That is 24 tiles per page for both, the same count as at overlap 0. The reference is Torch FP32 on the same even grid. Three interleaved runs; the totals cover the four pages.

| Backend | Total s per run | Median s | Median s/page | MPx/s | SSIMULACRA2 mean per run | PNG PSNR dB per image | VRAM MiB |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| libaji FP16 | 34.27 / 34.19 / 34.15 | 34.19 | 8.55 | 0.142 | 87.37 / 87.26 / 87.32 | 63.62 / 66.71 / 62.83 / 60.87 | 332 |
| native `fp16` | 23.99 / 23.92 / 24.62 | 23.99 | 5.99 | 0.203 | 87.26 / 87.31 / 87.28 | 63.38 / 66.46 / 62.57 / 60.69 | 390 |

Native `fp16` takes 30% less time at the same SSIMULACRA2. These runs predate [Pass 2](#pass-2-vram-2026-12-16), which is faster and uses less VRAM.

```powershell
C:\Python314\python.exe scripts/benchmark_esrgan.py dat2-4x fp32 --output output/page-baselines
C:\Python314\python.exe scripts/benchmark_esrgan_aji.py dat2-4x --output output/page-baselines
C:\Python314\python.exe scripts/benchmark_esrgan.py dat2-4x native-fp16 --native-model output/native/illustjanai_dat2_4x.ummodel --native-cache-dir output/dat2-cache --gpu-tiled --output output/page-baselines
```

For repeated rounds, save images and scores in the first round only and pass `--timing-only` (with a different `--tag`) to the others.

## Workload

- Checkpoint: `models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors` (SHA-256 `eb9faf6a37de81406765e0c99e76ad7dafe67e4877f32e186085ac277a0e6181`, 139,793,020 bytes).
- Images: `samples/4x-test/` (`image_001.jpg`, `image_002.jpg`, `image_004.jpg`, `image_005.jpg`; all 900×1350), the existing 4× illustration test set.
- Batch 1, tile size 256, overlap 0, scale 4×. Fixed grid: 4×6 = 24 tiles per image, 96 tiles total. Right/bottom edge tiles are white-padded (`255` / `1.0`) to 256×256 and the output is cropped to 3600×5400.
- Every backend receives the same 96 padded 256×256 tiles. Native `run_tiled` uses the matching `tiling="fixed"`, `overlap=0`, `background="white"` layout. The Torch reference and libaji rows are per-tile forward calls over that same grid (see measurement notes for libaji's overlap limitation).
- Reference output: raw float32 NCHW `.npy` (unclipped, peak 1.0) and rendered `.png` under `output/dat2-baselines/batch-1/fp32/`. Reports and rendered outputs for every backend live under `output/dat2-baselines/batch-1/<backend>/`.

## Checkpoint and architecture

Resselt 1.4.1 detects the checkpoint as `resselt.archs.dat.arch.DAT` with 11,212,131 parameters across 2,116 state tensors. Its fixed topology matches the native `DAT2_CONFIG`:

| Field | Value |
| --- | ---: |
| Input / output channels | 3 / 3 |
| Scale | 4× |
| Embed dim | 180 |
| Residual groups × depth | 6 × 6 |
| Heads / head dim | 6 / 30 |
| Spatial split (height × width) | 8 × 32 |
| Spatial shift | 4 × 16 |
| SGFN hidden channels | 360 (expansion 2) |
| Reconstruction feature channels | 64 |
| Residual connection | `1conv` |
| Upsampler | two 2× pixel-shuffle stages |
| RGB mean / `img_range` | `(0.4488, 0.4371, 0.4040)` / `1.0` |

Each residual group alternates spatial (DSTB) and channel (DCTB) dual-aggregation blocks. Shifted spatial blocks are `(group % 2 == 0 && block == 2) || (group % 2 == 1 && (block == 0 || block == 4))`; those blocks carry stale `attn_mask_0` / `attn_mask_1` buffers (`[16, 256, 256]`) in the checkpoint. The exporter consumes those keys, but the runtime recomputes masks for the actual padded tile height and width, as the reference does whenever `_H` / `_W` differ from 64.

## Package and native design

- **Package:** Family `9` (`ModelFamily::DAT2`, name `dat2`), schema 1. Section 1 stores the 44-byte architecture (11 `uint32`s: `3, 3, 4, 180, 6, 6, 6, 8, 32, 360, 64`), section 2 is absent, section 3 stores 50,962,208 bytes of packed FP32 weights on 256-byte boundaries, and section 4 stores the checkpoint SHA-256.
- **Packing (`crates/pemulih-gambar-export/src/packers/dat2.rs`):**
  - Head-slot layout `P(c) = (c / 30) * 32 + c % 30`: 180 logical channels occupy 192 slots (six 32-slot heads with lanes 30/31 as padding). Every 180-channel tensor, linear matrix, and attention buffer uses this layout.
  - Dense convolution filters are packed as padded KRSC for cuDNN NHWC: `conv_first` input 8 (RGB padded to 8) → output 192; body/group convolutions 192 → 192; `conv_before_upsample` 192 → 64; both 2× upsamplers 64 → 256; final convolution 64 → 8.
  - `before_RG`, final norm, and block norms stay as FP32 gamma/beta tables. Block `norm1` is folded into QKV weight/bias, `norm2` into FC1 weight/bias, BatchNorm into the depthwise/channel/spatial first convolutions, and DynamicPosBias MLPs are evaluated into FP32 `[945][3]` tables at export.
  - Each block also stores channel-interaction `w1 [22, 192]`, `b1 [22]`, `w2 [192, 22]`, `b2 [192]` and spatial-interaction `w1 [11, 192]`, `b1 [11]`, `w2 [11]`, `b2 [1]`; SGFN stores `fc1 [384, 192]`, `fc2 [192, 192]` with biases.
- **Native CUDA runtime (`crates/pemulih-gambar-rt/src/kernels/dat2/` and `crates/pemulih-gambar-cuda/cuda/kernels/dat2/kernels.cu`):**
  - 53 NVRTC kernels. The half modes (`mixed`, `fp16`) run each block as: QKV → attention (spatial Tensor Core windows, or Tensor Core channel Gram/softmax/apply) and depthwise branch → `proj_fc1_*` → `gate_half` → `fc2_ln_qkv_*`, which already produces the next block's QKV. Their Q, K and V are separate planes that later stages reuse in place; see [Pass 2](#pass-2-vram-2026-12-16). `fp32` keeps one kernel per step.
  - `proj_fc1_*` fuses branch interaction, projection, residual, LayerNorm, fc1, GELU, and the gate's LayerNorm on x2. `fc2_ln_qkv_*` fuses fc2, residual, LayerNorm, and QKV. Both use 64-token × 192-channel tiles with 384 threads and 48 KiB of shared memory; `__launch_bounds__(384, 2)` keeps two blocks resident per SM.
  - In the half modes `res` holds the group residual for the whole group. The first block reads it and writes `x`, the last `fc2_*` writes the group convolution input directly, and the next group's `ln_qkv_*` adds the convolution output to `res`.
  - Dense convolutions use cuDNN backend plans (`CudnnBackendPlan`); FP32 linears use cuBLASLt plans. Plan choices are stored in `dat2_<key>.umplan` (`PLAN_SCHEMA = 2`); cuDNN candidate collection is capped at 8.
  - `workspace_mib` (default 512, max 4096) bounds cuDNN tuning workspace; diagnostics expose `timed_plans`, `workspace_bytes`, `peak_workspace_bytes`.
  - CUDA graph capture replays all kernel launches and cuDNN/cuBLASLt calls. `Dat2Session::execute` uses staging copies when `enqueue_device` receives pointers different from the captured `stage_in`/`stage_out` regions of the arena (needed by `run_tiled`).
  - `run_tiled` handles fixed 256×256 no-overlap pages with white edge padding; the attention kernels internally pad to multiples of 32 windows for arbitrary input dimensions.

| Mode | cuDNN | Linear layers | Attention / pointwise | I/O | Activation arena at 256×256 |
| --- | --- | --- | --- | --- | ---: |
| `fp32` | FP32 NHWC (`io FLOAT`) | cuBLASLt FP32 | FP32 custom kernels | FP32 NCHW | about 339 MiB, calculated (was 594) |
| `mixed` | FP16 NHWC (`io HALF`, `fp16_compute=false`) | fused half TC, FP32 accumulation, FP32 LN/residual | FP32 custom kernels | FP32 NCHW | 169 MiB (was 297) |
| `fp16` | FP16 NHWC (`io HALF`, `fp16_compute=true`) | fused half TC, FP16 accumulation, FP32 LN, FP16 residual | FP32 custom kernels | FP16 NCHW | 121 MiB (was 297) |

`fp32` also holds the 50,962,208-byte FP32 weight buffer; `mixed`/`fp16` hold one 26,890,016-byte copy with the large matrices in FP16. Runtime plan/session details are saved in each report's `setup.session_info`.

## Parity checks (RTX 3050 Laptop, 4 GiB)

PSNR is raw float32 output versus the matching Torch CUDA FP32 output (peak 1.0, before PNG quantization), with maximum absolute error in parentheses:

| Input | `fp32` | `mixed` | `fp16` |
| --- | --- | --- | --- |
| 64×64 random | 82.32 dB (0.000388) | 76.79 dB (0.000746) | 62.98 dB (0.00510) |
| 48×80 random | 82.55 dB | 76.89 dB | 63.07 dB |
| 32×32 batch 2 | 82.26 dB | 76.58 dB | 63.10 dB |
| 256×256 crop, `run_tiled` | 117.19 dB (0.000020) | 74.88 dB (0.00217) | 63.93 dB (0.00534) |
| 300×400 white-padded grid, `run_tiled` | 118.80 dB (0.000114) | 74.85 dB (0.00152) | 63.37 dB (0.00452) |

Issues found while bringing parity from ~46 dB to these values, all fixed in the current tree:

- LayerNorm variance included the two padding lanes (30/31) per 32-lane head slot; variance now skips them.
- The SpatialGate kernel normalized out-of-image halo lanes to `beta`; halo lanes are now zeroed and excluded from output writes.
- Batch-`n` buffers were indexed by area instead of tokens, and shuffle kernels lacked batch offsets; both now use token counts and batch offsets.
- `Dat2Session::execute` skipped staging copies when replaying a CUDA graph through `enqueue_device`, producing all-zero `run_tiled` output; pointer-mismatch copies are now performed.
- cuDNN backend plan collection at 256×256 could probe dozens of candidates and run for minutes; collection is capped at 8 candidates and cached on disk.

## Full comparison (`samples/4x-test`, 4 images, 96 × `256×256` tiles)

These are the first working measurements, before optimization. Current results are in the [Optimization log](#optimization-log).

Raw PSNR is pooled across the four images; PNG PSNR values are means of the per-image PSNR; SSIMULACRA2 shows mean / min. "Device peak MiB" is the device-wide NVML peak and the parenthesized value subtracts that run's pre-setup background (659.3 MiB for all runs except the final `native-fp32` process, whose background was 756.2 MiB).

| Backend | Total s | Median ms/img | Avg ms/tile | Input MPx/s | Raw PSNR (dB) | PNG vs FP32 PNG mean (dB) | PNG vs FP32 .npy mean (dB) | SSIMULACRA2 mean / min | Device peak MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` (Torch reference) | 262.773 | 65,772.0 | 2,737.2 | 0.0185 | — | — | — | — | 2,580.3 (+1,921.0) |
| `libaji` (FP16, per-tile) | 40.308 | 10,038.3 | 419.9 | 0.1206 | — | 63.12 | 63.48 | 87.29 / 86.27 | 935.3 (+276.0) |
| `native-fp16` | 46.556 | 11,605.9 | 485.0 | 0.1044 | 62.94 | 62.77 | 63.29 | 87.20 / 86.05 | 1,295.3 (+636.0) |
| `native-fp16-tiled` | 46.393 | 11,519.7 | — | 0.1048 | 62.94 | 62.77 | 63.29 | 87.28 / 86.14 | 1,295.3 (+636.0) |
| `native-mixed` | 48.340 | 12,008.2 | 503.5 | 0.1005 | 73.49 | 68.05 | 64.42 | 87.45 / 86.44 | 1,409.3 (+750.0) |
| `native-mixed-tiled` | 48.489 | 12,038.5 | — | 0.1002 | 73.49 | 68.05 | 64.42 | 87.48 / 86.56 | 1,409.1 (+749.8) |
| `native-fp32` | 135.680 | 33,965.1 | 1,413.3 | 0.0358 | 114.84 | 89.77 | 64.57 | 88.16 / 86.88 | 1,871.1 (+1,114.9) |

Trade-off before optimization: `libaji` FP16 was 13.4% faster than native `fp16` (40.308 s vs 46.556 s; 419.9 vs 485.0 ms/tile) with nearly identical SSIMULACRA2 (87.29 vs 87.20 mean) and lower VRAM (276 vs 636 MiB above background). Native `mixed` costs 3.8% more time than native `fp16` and raises raw PSNR from 62.94 to 73.49 dB (+0.25 mean SSIMULACRA2); native `fp32` takes 3.37× libaji's time but reaches 114.84 dB raw PSNR against Torch FP32. All native modes are 1.94×–5.64× faster than the Torch FP32 reference (libaji is 6.52× faster).

### Per-image results

Tiled rows report whole-page `run_tiled` time; their per-tile latency is deliberately not estimated from page runtime. Per-image MPx/s uses the 1.215 Mpx source image; raw PSNR is against the matching raw FP32 `.npy`; SSIMULACRA2 is against the matching FP32 PNG.

| Image | Backend | Total s | Avg ms/tile | Input MPx/s | Raw PSNR (dB) | PNG vs FP32 PNG (dB) | SSIMULACRA2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| image_001.jpg | `fp32` | 65.654 | 2735.6 | 0.0185 | — | — | — |
| image_001.jpg | `libaji` | 10.126 | 421.9 | 0.1200 | — | 63.50 | 87.53 |
| image_001.jpg | `native-fp16` | 11.543 | 481.0 | 0.1053 | 63.34 | 63.18 | 87.50 |
| image_001.jpg | `native-fp16-tiled` | 11.622 | — | 0.1045 | 63.32 | 63.17 | 87.64 |
| image_001.jpg | `native-mixed` | 11.800 | 491.7 | 0.1030 | 73.46 | 67.98 | 87.85 |
| image_001.jpg | `native-mixed-tiled` | 11.867 | — | 0.1024 | 73.46 | 67.97 | 87.70 |
| image_001.jpg | `native-fp32` | 33.256 | 1385.7 | 0.0365 | 115.41 | 88.80 | 88.48 |
| image_002.jpg | `fp32` | 65.890 | 2745.4 | 0.0184 | — | — | — |
| image_002.jpg | `libaji` | 9.842 | 410.1 | 0.1235 | — | 66.22 | 88.99 |
| image_002.jpg | `native-fp16` | 11.801 | 491.7 | 0.1030 | 62.51 | 65.87 | 88.94 |
| image_002.jpg | `native-fp16-tiled` | 11.258 | — | 0.1079 | 62.50 | 65.87 | 88.98 |
| image_002.jpg | `native-mixed` | 12.109 | 504.5 | 0.1003 | 73.74 | 71.70 | 89.01 |
| image_002.jpg | `native-mixed-tiled` | 12.022 | — | 0.1011 | 73.75 | 71.69 | 89.10 |
| image_002.jpg | `native-fp32` | 34.495 | 1437.3 | 0.0352 | 116.45 | 92.68 | 89.64 |
| image_004.jpg | `fp32` | 65.993 | 2749.7 | 0.0184 | — | — | — |
| image_004.jpg | `libaji` | 9.950 | 414.6 | 0.1221 | — | 62.03 | 86.39 |
| image_004.jpg | `native-fp16` | 11.645 | 485.2 | 0.1043 | 62.72 | 61.62 | 86.32 |
| image_004.jpg | `native-fp16-tiled` | 12.096 | — | 0.1004 | 62.72 | 61.62 | 86.36 |
| image_004.jpg | `native-mixed` | 12.523 | 521.8 | 0.0970 | 72.92 | 66.87 | 86.44 |
| image_004.jpg | `native-mixed-tiled` | 12.545 | — | 0.0969 | 72.91 | 66.87 | 86.56 |
| image_004.jpg | `native-fp32` | 33.656 | 1402.3 | 0.0361 | 111.47 | 85.91 | 86.88 |
| image_005.jpg | `fp32` | 65.237 | 2718.2 | 0.0186 | — | — | — |
| image_005.jpg | `libaji` | 10.390 | 432.9 | 0.1169 | — | 60.72 | 86.27 |
| image_005.jpg | `native-fp16` | 11.567 | 482.0 | 0.1050 | 63.27 | 60.42 | 86.05 |
| image_005.jpg | `native-fp16-tiled` | 11.417 | — | 0.1064 | 63.27 | 60.43 | 86.14 |
| image_005.jpg | `native-mixed` | 11.908 | 496.1 | 0.1020 | 73.89 | 65.67 | 86.49 |
| image_005.jpg | `native-mixed-tiled` | 12.055 | — | 0.1008 | 73.89 | 65.67 | 86.57 |
| image_005.jpg | `native-fp32` | 34.274 | 1428.1 | 0.0354 | 120.67 | 91.71 | 87.62 |

## Measurement notes

- Hardware/software: NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB, driver 610.62), Python 3.14.5, Torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26 (`92600`), Resselt 1.4.1, ONNX 1.23.2, NumPy 2.5.5. Torch runs disabled TF32 for matmul and cuDNN. libaji was used through `output/aji/aji.dll` with backend `AJI_IMG_CUDA` (`6`) and a dynamic-shape FP16 ONNX model (`output/dat2-baselines/onnx/dat2-fp16-dyn.onnx`, 29,188,985 bytes).
- Timing regions: model load, `prepare()`/plan tuning, CUDA graph capture, warmup calls, and metric computation are excluded from steady-state timings. Per-tile rows (`fp32`, `libaji`, `native-*`) time each padded 256×256 tile as a synchronized individual batch-1 call; the `native-*` rows include per-tile NumPy conversion inside the session's host/device copies, Torch moves host input to GPU before the timer as in `scripts/benchmark_architectures.py`, and libaji times the full `aji_img_upscale` call (uint8 host buffers and internal conversion included). Tiled rows (`native-*-tiled`) time the complete `InferenceSession.run_tiled(..., tile_size=256, overlap=0, tiling="fixed", background="white", output_dtype=np.float32)` page call with uint8 host page input, including tiling and host/device transfers.
- Per-tile latency: every tile's elapsed time, image name, tile index, top/left coordinates, and input size are stored in each report's `pages[*].batch1_tile_latency`; `average_batch1_tile_latency_ms` is the arithmetic mean of those individual samples. No latency is estimated by dividing a page runtime by the tile count.
- Raw PSNR compares pre-quantization float outputs against the matching raw Torch FP32 `.npy` output (peak 1.0). Native per-tile rows compare the stitched FP32 page (FP16 outputs upcast) against the reference; `native-*-tiled` rows compare `run_tiled`'s raw FP32 output against the same reference. `libaji`'s image API outputs only 8-bit buffers (`aji_image.h`), so raw PSNR is not available for it; its PNG PSNR columns and SSIMULACRA2 are reported instead.
- PNG PSNR compares rendered 8-bit PNGs against the FP32 reference PNG and against the clipped FP32 `.npy`; SSIMULACRA2 uses `C:\Tools\imaging\ssimulacra2.exe` against the matching FP32 reference PNG. SSIMULACRA2 is not PSNR.
- VRAM is the NVML device-wide sampled peak (5 ms interval) during each image run, with the pre-setup background recorded in `report["vram"]["before_backend_setup"]`; reported "(above bg)" values subtract that background. Backend-tracked figures are also in each report (`torch_peak_allocated_bytes` / `torch_peak_reserved_bytes` for Torch, `setup.session_info.buffer_bytes` and `startup_device_used_bytes` for native).
- libaji overlap and ONNX notes: `aji_img_model_params.overlap = 0` maps to libaji's 128 px default (negative values also map to 128). To preserve the requested 256×256 no-overlap grid, each padded 256×256 tile was passed as a single-image `aji_img_upscale` call and stitched in Python, so libaji executed exactly one 256×256 tile per call. Fixed-shape FP16 ONNX at 256×256 was rejected by `AJI_IMG_CUDA` ("native kernels can't run this model (fixed input size)"); the dynamic-shape FP16 ONNX was accepted. Exporting that dynamic graph required keeping the default dtype FP32 during tracing, monkeypatching `Adaptive_Spatial_Attention.calculate_mask` to return half masks for FP16, and exporting under `torch.no_grad()` to avoid retaining autograd buffers.
- `native-*-tiled` and per-tile rows agree closely: `run_tiled` feeds uint8 through its tiling copy kernel while per-tile runs cast NumPy inputs in Python, producing tiny rounding differences (the `tiled_vs_per_tile` comparison is stored in `tiled_pages[*]`; across the four full-workload images the agreement was 64.6–66.2 dB for `fp16` and 78.1–79.8 dB for `mixed`; the smoke FP32 comparison was 141.5 dB).

## Verification commands

```powershell
# Export the native package (CPU only)
.\target\release\pemulih-gambar-cli.exe export models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors -o output/native/illustjanai_dat2_4x.ummodel --kernel dat2

# Run the comparison once (FP32 reference is reused by the other backends)
C:\Python314\python.exe scripts/benchmark_dat2.py fp32 --output output/dat2-baselines
C:\Python314\python.exe scripts/benchmark_dat2.py native-fp16 --output output/dat2-baselines --native-cache-dir output/dat2-cache --tiled
C:\Python314\python.exe scripts/benchmark_dat2.py libaji --output output/dat2-baselines
C:\Python314\python.exe scripts/benchmark_dat2.py native-mixed --output output/dat2-baselines --native-cache-dir output/dat2-cache --tiled
C:\Python314\python.exe scripts/benchmark_dat2.py native-fp32 --output output/dat2-baselines --native-cache-dir output/dat2-cache

# Python checks required by the repository instructions
ruff format scripts src
ruff check scripts src
pyrefly check
```

`benchmark_dat2.py` validates the FP32 reference config against the checkpoint SHA, sample hashes, tile size, overlap, batch, scale, and tiling before running a candidate. Re-running the reference requires `--force`.

## Optimization log

### Pass 1 (2026-12-15)

#### Correctness fix: plan tuning ran on the wrong stream

`prepare()` tuned cuDNN plans before binding the session stream to the cuDNN handle. DAT2 was the only family doing so. Two consequences:

- Tuning convolutions ran on the NULL stream and kept writing into the activation arena while the first inferences executed. After a plan-cache miss the first one to three outputs could be wrong (14–37 dB in `mixed` at sizes such as 45×80 or 96×88) and then recover. `fp32` was not seen to fail.
- The timing events were on the session stream, so they did not time the convolutions. Plans were effectively picked at random.

`PLAN_SCHEMA` is now 2, which discards those plans. 144 cache-miss runs over 16 sizes and an 80-run stress test showed no failure after the fix. `dat2_precision_parity` covers padded sizes and batch 2.

#### Results

Same workload and FP32 reference as above. The laptop was faster today than on the baseline day, so compare against the rows measured in the same session: `control` is the pre-optimization build, and libaji ran before, between, and after the native runs.

| Backend | Total s | Median ms/img | Avg ms/tile | Input MPx/s | Raw PSNR (dB) | PNG vs FP32 PNG (dB) | SSIMULACRA2 mean / min | VRAM above bg (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `libaji` (3 runs) | 34.68 / 35.00 / 36.11 | 8,698 / 8,750 / 9,003 | 361.2 / 364.5 / 376.1 | 0.140 / 0.139 / 0.135 | — | 63.12 | 87.28 / 86.11 | 276–299 |
| `native-fp16` control | 40.673 | 10,117.0 | 423.7 | 0.119 | 62.94 | 62.77 | 87.30 / 86.12 | 642 |
| **`native-fp16`** | **25.219** | 6,287.9 | **262.7** | 0.193 | 62.76 | 62.67 | 87.28 / 86.21 | 411 |
| **`native-fp16-tiled`** | **25.511** | 6,376.9 | — | 0.191 | 62.76 | 62.67 | 87.24 / 86.16 | 411 |
| `native-mixed` control | 41.761 | 10,440.7 | 435.0 | 0.116 | 73.49 | 68.05 | 87.47 / 86.51 | 642 |
| **`native-mixed`** | **29.462** | 7,333.8 | **306.9** | 0.165 | 73.49 | 68.05 | 87.42 / 86.51 | 402 |
| **`native-mixed-tiled`** | **29.367** | 7,353.9 | — | 0.165 | 73.48 | 68.05 | 87.44 / 86.39 | 402 |
| `native-fp32` (no same-day control) | 88.404 | 21,952.7 | 920.9 | 0.055 | 114.95 | 89.99 | 88.16 / 86.94 | 1,013 |

`fp16` is 1.61× faster than the control and 1.40× faster than the libaji mean (35.26 s). `mixed` is 1.42× and 1.20× faster respectively. `fp16` loses 0.18 dB raw PSNR against the control. libaji still uses about 110–135 MiB less VRAM. Per-image and per-tile values are in `output/dat2-baselines/batch-1/{native-*-opt1,native-*-control,libaji-opt1-*}/report.json`.

#### Steps

CUDA graph median at 256×256 from `profile_dat2_stages`:

| Step | `fp16` ms | `mixed` ms |
| --- | ---: | ---: |
| Start | 413 | 424 |
| Tensor Core channel Gram (2.8 → 0.32 ms) and apply (0.75 → 0.33 ms) | 363 | — |
| Fuse interaction + proj + LN + fc1 and fc2 + LN + QKV; move the x2 LayerNorm into fc1 (gate 1.24 → 0.58 ms) | 347 | 359 |
| 64×192 linear tiles, staged row-contiguous output, LayerNorm from shared memory | 261 | 294 |
| Group residual stays in place; no `memcpy`, conversion, or separate residual pass | 255 | 289 |
| Two spatial attention blocks per SM (Q and V share a stage) | 251 | 284 |
| Upsampler buffers alias dead trunk buffers | no change; arena 545 → 297 MiB | same |

#### What limits the kernels

Measured on the RTX 3050 Laptop; use these before planning further kernel work.

- DRAM copy bandwidth is 178 GB/s. Tensor Cores reach 16 TMAC/s with FP16 accumulation and 8 TMAC/s with FP32.
- The linears were never math-bound: removing every MMA from the first fused QKV kernel changed 1.76 ms to 1.74 ms. The cost was scattered 4-byte output stores, residual read-modify-write traffic, and one L2 round trip per 32-channel weight step.
- Taller token tiles (64 → 96) gained nothing. Wider output tiles (64 → 192) did, by cutting serialized weight steps threefold.
- Residency matters: `mixed` first regressed because 94 registers × 384 threads left room for one block per SM.
- `fc2_ln_qkv_fp16` takes 1.7 ms against a DRAM floor of about 1.1 ms.

### Wide-GPU changes (2026-12-15)

Aimed at GPUs with more SMs and more bandwidth per SM. Only the RTX 3050 Laptop was measured; any gain on 40/50-series is an expectation.

- `spatial_attn_fp16*` (`fp16` mode only) accumulates QK^T in FP16, which doubles Tensor Core throughput for that step. Softmax statistics and the output stay FP32. Isolated kernels: 24.8 → 23.0 ms per tile. `mixed` keeps FP32 scores.
- The channel Gram uses 32 token ranges instead of 16, so a batch-1 launch has 192 blocks instead of 96 and can cover every SM of a 170-SM GPU. On the 3050 the kernel goes from 0.303 to 0.324 ms; 64 ranges cost 0.388 ms.

Four interleaved runs per build, median ms per 256×256 tile: `fp16` 256.2–258.6 → 253.7–258.0, `mixed` 289.1–294.6 → 292.7–299.2. This is break-even on the 3050. Full `fp16` benchmark (`native-fp16-opt2`): 24.84 s, 258.7 ms/tile, 62.76 dB raw PSNR, SSIMULACRA2 87.29 / 86.15.

### Pass 2: VRAM (2026-12-16)

At 256×256, batch 1:

| | `fp16` before | `fp16` now | `mixed` before | `mixed` now |
| --- | ---: | ---: | ---: | ---: |
| Activation arena (MiB) | 297 | 121 | 297 | 169 |
| Weights (MiB) | 49 + 24 | 26 | 49 + 24 | 26 |
| I/O staging (MiB) | 6 | in the arena | 13 | in the arena |
| CUDA graph median (ms) | 249 | 228 | 280 | 276–294 |

What changed:

- **Planar Q, K, V in the half modes.** The three are separate `[tokens][192]` planes, and later stages overwrite the dead ones: attention writes Q, the depthwise branch K, the SGFN halves Q and K, the gate V, and the group convolution reads Q and writes K. Every tensor in these planes must keep the same row width and token order, or blocks overwrite tokens that other blocks still read.
- **Strip upsampling.** The last two stages run in 4 strips (`UP_STRIPS`) per batch item with a 2-row halo.
- **Shallow features are recomputed** after the trunk (0.3 ms) instead of held through it.
- **One weight copy.** The half modes store the large matrices only in FP16.
- **FP16 residual stream in `fp16` mode**, scaled by 1/64. 243 → 228 ms; parity against native FP32 at 256×256 went from 68.52 to 68.49 dB. `mixed` keeps FP32.
- `fp32` shares buffers the same way where cuBLASLt's interleaved layout allows. Its arena should be about 339 MiB (was 594) by calculation; its speed was not re-measured.

Page benchmark, same setup as [Overlap 32 against libaji](#overlap-32-against-libaji-2026-12-16), three interleaved rounds:

| Backend | Total s per run | SSIMULACRA2 mean per run | PNG PSNR dB per image | VRAM MiB, lowest run |
| --- | --- | --- | --- | ---: |
| libaji FP16 | 34.67 / 35.16 / 35.44 | 87.33 / 87.34 / 87.33 | 63.61 / 66.27 / 62.15 / 60.56 | 340 |
| native `fp16` before | 24.23 / 24.94 / 25.66 | 87.29 / 87.34 / 87.31 | 63.13 / 65.84 / 61.73 / 60.09 | 416 (390 in warm-up) |
| native `fp16` now | 22.49 / 23.44 / 23.63 | 87.31 / 87.27 / 87.31 | 63.09 / 65.80 / 61.68 / 60.09 | 156 |

VRAM is a device-wide reading, and other programs grew during the session (the same builds read up to 297 and 749 MiB in round 3), so only the lowest run is useful. The Torch reference was regenerated for this run.

#### Tried: 184-channel rows

Reverted because it was slower. It packed every half-mode activation row to 184 channels and converted the weights at load, so packages stayed the same. Parity held and the arena dropped to 116 MiB (`fp16`) and 162 MiB (`mixed`). Best graph times over four interleaved runs: `fp16` 225–229 → 234–253 ms, `mixed` 272–275 → 276–286 ms.

368-byte rows are not sector-aligned, heads no longer load as whole 16-byte chunks, and the cuDNN 184 → 184 convolution is slower than 192 → 192 (2.16 against 1.80 ms). Aligning five of the six head tails, writing outputs contiguously, and keeping linear weights 192 wide did not recover the loss.

### Next candidates

Estimates are unmeasured unless stated. White padding in the fixed grid is expected and stays.

1. **Revisit the 8-candidate cuDNN cap.** It was chosen while tuning ran off-stream. With real timings the early cutoff works, so a wider search may be affordable. Convolutions are about 20 ms (`fp16`) and 31 ms (`mixed`) per tile.
2. **Measure on a wide GPU** (40/50-series): run `profile_dat2_stages`, then tune tile or batch size if SMs sit idle. See [Wide-GPU changes](#wide-gpu-changes-2026-12-15).
3. **Fuse the gate into `fc2_ln_qkv_*`.** Saves about 6–7 ms per tile in `fp16`. It needs 8×8 token tiles for the 3×3 halo, and x2 must move to a plane of its own (+24 MiB), because the kernel would overwrite the plane its neighbours still read.
4. **Lower priority: batching or multi-tile schedules.** The kernels are bound by DRAM and latency, so larger batches should gain little.

DAT2 also runs on Vulkan: [Vulkan port](vulkan-esrgan-span-fdat-dat2.md).

### Profiling and parity tests

```powershell
# cuDNN and the CUDA runtime DLLs must be on PATH
$nv = "C:\Python314\Lib\site-packages\nvidia"
$env:PATH = "$nv\cudnn\bin;$nv\cu13\bin\x86_64;$env:PATH"
cargo test --release -p pemulih-gambar-rt dat2 -- --ignored --nocapture --test-threads=1
```

`scripts/benchmark.py` puts `src/` first on `sys.path`, so the benchmarks use `src/pemulih_gambar/_native.pyd`, not the installed wheel. Rebuild that file before measuring.

## Channel map precomputed sigmoid (2026-12-17)

`crates/pemulih-gambar-cuda/cuda/kernels/dat2/kernels.cu`: `channel_map` now
stores `sigmoid(v)` per batch item, and the FP32 `interaction_impl` and both
half-mode `stage_interaction` paths consume the stored value instead of running
`sigmoid` per token and channel (65,536 tokens x 192 values per 256x256 tile
against only `n * 192` stored values). The same `sigmoid` is applied once to the
same FP32 value, so output is bit-identical; FDAT's channel map already stored
the sigmoid this way. With cuDNN 9 cached plans on the RTX 4090 (`1x256x256`,
three alternating rounds), FP16 median tile latency fell from about 25.00 ms to
24.46-24.58 ms (~2%) and mixed from 29.65-29.75 ms to 29.44-29.49 ms (~0.9%);
end-to-end output differences were at the same-binary run-to-run floor (about
77.5 dB raw PSNR mixed, 62.0 dB FP16). Full-page Torch/SSIMULACRA2 validation
still needs the reference host. See
[CUDA Ada/Blackwell tuning](cuda-sm89-blackwell-tuning.md) for the related
wide-GPU `channel_gram` split observation (192 blocks = 1.5 blocks/SM on a
128-SM RTX 4090) and other findings.
