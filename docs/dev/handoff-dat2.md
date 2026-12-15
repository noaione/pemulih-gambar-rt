# DAT2 handoff

Status: Architecture detection, `.ummodel` export (`crates/umzi-export/src/archs/dat2.rs` and `packers/dat2.rs`), native CUDA runtime (`crates/umzi-infer/src/kernels/dat2/` and `crates/umzi-cuda/cuda/kernels/dat2/kernels.cu`), Python bindings (`Dat2Model`), parity checks, and the first full comparison against Torch CUDA FP32 and `output/aji` FP16 are complete. The native runtime runs in `"fp32"`, `"mixed"`, and `"fp16"`; DAT2 is CUDA-only. Follow-up optimization candidates are listed at the end.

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
- **Packing (`crates/umzi-export/src/packers/dat2.rs`):**
  - Head-slot layout `P(c) = (c / 30) * 32 + c % 30`: 180 logical channels occupy 192 slots (six 32-slot heads with lanes 30/31 as padding). Every 180-channel tensor, linear matrix, and attention buffer uses this layout.
  - Dense convolution filters are packed as padded KRSC for cuDNN NHWC: `conv_first` input 8 (RGB padded to 8) → output 192; body/group convolutions 192 → 192; `conv_before_upsample` 192 → 64; both 2× upsamplers 64 → 256; final convolution 64 → 8.
  - `before_RG`, final norm, and block norms stay as FP32 gamma/beta tables. Block `norm1` is folded into QKV weight/bias, `norm2` into FC1 weight/bias, BatchNorm into the depthwise/channel/spatial first convolutions, and DynamicPosBias MLPs are evaluated into FP32 `[945][3]` tables at export.
  - Each block also stores channel-interaction `w1 [22, 192]`, `b1 [22]`, `w2 [192, 22]`, `b2 [192]` and spatial-interaction `w1 [11, 192]`, `b1 [11]`, `w2 [11]`, `b2 [1]`; SGFN stores `fc1 [384, 192]`, `fc2 [192, 192]` with biases.
- **Native CUDA runtime (`crates/umzi-infer/src/kernels/dat2/` and `crates/umzi-cuda/cuda/kernels/dat2/kernels.cu`):**
  - 49 NVRTC kernels cover input packing, LayerNorm variants, group/body residuals, bias+LeakyReLU, pixel-shuffle, depthwise attention, SpatialGate, channel map, channel/spatial interactions, channel Gram/softmax/apply, spatial attention (FP32 CUDA cores and FP16 tensor-core online softmax with `m16n8k16`), and fused mixed/FP16 tensor-core GEMMs with LayerNorm prologue or residual epilogue.
  - Dense convolutions use cuDNN backend plans (`CudnnBackendPlan`); FP32 linears use cuBLASLt plans; mixed/FP16 linears use the fused tensor-core kernels. Plan choices are stored in `dat2_<key>.umplan` (`PLAN_SCHEMA = 1`); cuDNN candidate collection is capped at 8 to avoid multi-minute tuning at 256×256.
  - `workspace_mib` (default 512, max 4096) bounds cuDNN tuning workspace; diagnostics expose `timed_plans`, `workspace_bytes`, `peak_workspace_bytes`.
  - CUDA graph capture replays all 49 kernel launches and cuDNN/cuBLASLt calls. `Dat2Session::execute` uses staging copies when `enqueue_device` receives pointers different from the captured `stage_in`/`stage_out` buffers (needed by `run_tiled`).
  - `run_tiled` handles fixed 256×256 no-overlap pages with white edge padding; the attention kernels internally pad to multiples of 32 windows for arbitrary input dimensions.

| Mode | cuDNN | Linear layers | Attention / pointwise | I/O | Activation arena at 256×256 |
| --- | --- | --- | --- | --- | ---: |
| `fp32` | FP32 NHWC (`io FLOAT`) | cuBLASLt FP32 | FP32 custom kernels | FP32 NCHW | 1,092,731,488 B |
| `mixed` | FP16 NHWC (`io HALF`, `fp16_compute=false`) | fused half TC, FP32 accumulation, FP32 LN/residual | FP32 custom kernels | FP32 NCHW | 571,589,216 B |
| `fp16` | FP16 NHWC (`io HALF`, `fp16_compute=true`) | fused half TC, FP16 accumulation, FP32 LN/residual | FP32 custom kernels | FP16 NCHW | 571,589,216 B |

All modes also hold the 50,962,208-byte FP32 weight buffer; `mixed`/`fp16` hold an additional FP16-packed weight copy for the fused tensor-core kernels. Runtime plan/session details are saved in each report's `setup.session_info`.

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

Trade-off: `libaji` FP16 is 13.4% faster than native `fp16` (40.308 s vs 46.556 s; 419.9 vs 485.0 ms/tile) with nearly identical SSIMULACRA2 (87.29 vs 87.20 mean) and lower VRAM (276 vs 636 MiB above background). Native `mixed` costs 3.8% more time than native `fp16` and raises raw PSNR from 62.94 to 73.49 dB (+0.25 mean SSIMULACRA2); native `fp32` takes 3.37× libaji's time but reaches 114.84 dB raw PSNR against Torch FP32. All native modes are 1.94×–5.64× faster than the Torch FP32 reference (libaji is 6.52× faster).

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
.\target\release\umzi-cli.exe export models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors -o output/native/illustjanai_dat2_4x.ummodel --kernel dat2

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

## Optimization log and future candidates (Pass 1)

No optimization pass has been applied yet; the native numbers above are the first working implementation. Initial observations and the next places to look:

1. **Aim at the libaji FP16 gap first.** On the full workload libaji totalled 40.308 s (419.9 ms/tile) versus 46.556 s (485.0 ms/tile) for native `fp16` — libaji is 13.4% faster with nearly identical SSIMULACRA2 (87.29 vs 87.20 mean) and lower VRAM (276 vs 636 MiB above background). Start with CUDA-event stage timing around each of the 49 kernel launches, cuDNN calls, and the five dense conv shapes to rank hotspots before changing kernels.
2. **Remove the 192-slot padding overhead.** The six-head slot layout wastes 12 of 192 channels (6.7%) on every 180-channel tensor, linear, and attention buffer. A specialized head-dim-30 layout or packed 180-channel loads/stores would cut arithmetic, VRAM, and traffic; attention kernels currently assume 32-slot heads.
3. **Fuse remaining pointwise and AIM passes.** LayerNorm+QKV, FC1+LayerNorm, and projection+residual are already fused. Candidate next fusions: channel Gram + softmax + apply, spatial/channel interaction maps with their sigmoid multiplies (avoiding separate `cmap`/`sums`/apply reads), `group_residual` with the next LayerNorm, and `conv_before_upsample` with its LeakyReLU or `conv_after_body` with its residual.
4. **Optimize spatial and depthwise attention kernels.** Profile the FP16 tensor-core spatial attention (window 8×32 / 32×8, shift 4×16, online softmax) against the FP32 path; try fusing the two branch windows, cutting mask/indices traffic, and tuning shared-memory layout/occupancy. The gate kernels use 69–77 KiB dynamic shared memory and are worth occupancy checks. Also evaluate FP16 for depthwise/gate/interaction arithmetic (with PSNR/SSIMULACRA2 checks) since libaji runs FP16 throughout.
5. **Reduce activation arena and memory traffic.** `mixed`/`fp16` use 571.6 MB for the 256×256 arena and `fp32` uses 1.09 GB. Alias dead buffers across blocks/groups (for example `qkv`, `hidden`, `up_big`, `up_out` lifetimes do not overlap) and reduce padded channel widths. Lower footprint should open batch-2 or multi-tile scheduling and improve L2 behavior.
6. **Batch or multi-tile schedule inside `run_tiled`.** Per-tile batch-1 execution leaves SM utilization lower than the cuDNN plans can sustain. With the ~571 MB arena at batch 1, batch 2 may fit on the 4 GiB card; test `batch_size=2`/`4`, double-buffer tile extraction with two streams, and overlap the next tile's host/device copy with the current tile's forward pass. Keep a separate fixed batch-1 measurement path for latency reporting.
7. **Edge-tile geometry.** Fixed 256×256 padding processes 96 × 65,536 = 6.29 M input pixels for 4.86 M source pixels (+29%). DAT2 supports arbitrary spatial sizes; a variable-shape or even-grid tiling with unpadded edge tiles (the reference pads attention windows internally) can remove most edge work. This changes the workload, so benchmark it separately against a matching reference/render.
8. **cuDNN plan quality and custom dense convolutions.** The 8-candidate cap kept startup bounded, but may not select the fastest 256×256 plan for all five dense shapes. Revisit candidate selection/co-search offline, and consider custom Tensor Core kernels for the body convs that fuse group residual/bias (or at least `conv_first`/`conv_after_body`/`conv_before_upsample`).
9. **Fidelity/perf modes.** `mixed` buys about +10.5 dB raw PSNR over `fp16` for about 4% more tile time; a selective FP32-accumulation knob for the fused tensor-core GEMMs or attention projections could sit between the two modes. Keep the current three precision modes as the baseline.
10. **Tiled/edge operations.** After the graph staging fix, `run_tiled` is correct and matches per-tile outputs closely. The remaining page overhead is the serial host/device staging and per-tile extraction; overlap that with inference or use a persistent tile queue.
11. **Remaining check:** DAT2 has no Vulkan kernel; `backend="auto"` therefore stays on CUDA for DAT2 packages. Re-run the parity table whenever kernels or packing change, and keep `output/dat2-cache` plan files when benchmarking to separate tuning time from steady-state latency.
