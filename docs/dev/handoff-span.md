# SPAN handoff

Status: export, CUDA `fp32`, `mixed` and `fp16`, Python bindings (`SpanModel`) and the benchmarks are done (2026-12-16). CUDA only; Vulkan comes later. Target: **SPAN-S**, to support IllustrationJaNai.

- `fp16` takes 4.28 ms per 256×256 tile, against 6.68 ms for TensorRT-RTX FP16 and 24.3 ms for Torch FP32.
- On whole pages `fp16` is about 3% faster than libaji (0.951 s against 0.979 s for three pages), after the [second speed pass](#second-speed-pass-2026-12-16). The tile latency table predates that pass.
- The unit test and the ignored GPU parity test in `kernels/span/mod.rs` pass: 73-80 dB for `mixed` and `fp16` against `fp32` on synthetic input.

SPAN is the smaller of the two planned IllustrationJaNai families ([FDAT](handoff-fdat.md) is the other). It is all convolutions and an elementwise gate, and most kernels exist in some form already.

## Workload

Confirmed by the user on 2026-12-16:

- Images: `samples/2x-test/` (two 1733×2600 JPEGs and one 1812×2600).
- **Batch 1, tile 256, overlap 32.** Even tiling with centered overlap, which is what `run_tiled(tiling="even")` and libaji both do. Every page splits into 96 full 256×256 tiles, 288 in total.
- Backends: Torch FP32 (reference), TorchInductor FP16, TensorRT-RTX FP16 and libaji FP16 with its own page tiling.

### Why overlap 32

Each Torch FP32 page was compared with a seam-free page, rendered with 32 px of real context around every crop. Overlapping tiles were joined by cutting the overlap in the middle (`overlap_method="centered"`). This check used fixed tiles with white padding on incomplete ones, so it leaves out the right and bottom 32 input pixels. PSNR is on values clipped to 0–1; the differences are in 8-bit steps.

| Overlap | PSNR dB (per image) | Largest difference | Tiles |
| ---: | ---: | ---: | ---: |
| 0 | 56.25 / 60.54 / 53.89 | 85.6 | 242 |
| 16 | 80.94 / 83.43 / 78.23 | 7.4 | 264 |
| **32** | 113.36 / 116.75 / 113.81 | 0.1 | 288 |
| 48 | identical | 0 | 351 |

Without overlap the error sits within about 24 output pixels of a tile edge. It is hard to see by eye even at the worst spot, but 0.4–0.8% of pixels are off by more than 2. Overlap 32 removes it for 19% more tiles.

## Checkpoint

`models/illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors`, SHA-256 `6b10bd97260ebcf639db9a961121a22c97c4f8807d43ec8a1157f3ef24b18f46`, 8,903,660 bytes.

Resselt 1.4.1 loads it as `SPAN`. Despite the file name, the tensors are FP32 and not exactly representable in FP16, so package FP32 weights.

| Field | Value |
| --- | --- |
| Channels in / out | 3 / 3 |
| Feature channels | 48 |
| Blocks | 6, each with three `Conv3XC` layers |
| Scale | 2× (`upsampler.0` is 48 → 12, then pixel shuffle) |
| Normalization | off (`no_norm` is present), so no mean or range scaling |

## Network

After merging, every `Conv3XC` is one zero-padded 3×3 convolution with bias:

```text
f  = conv_1(x)                                  3 -> 48
block(x): o1 = c1(x); o2 = c2(silu(o1)); o3 = c3(silu(o2))
          return (o3 + x) * (sigmoid(o3) - 0.5)
b1..b6 = six blocks in sequence
out = conv_cat(concat[f, conv_2(b6), b1, silu(block_6.o1)])    1x1, 192 -> 48
y   = pixel_shuffle(conv_up(out), 2)            48 -> 12 -> 3
```

That is 21 3×3 convolutions and one 1×1. The network is purely local with a 21-pixel input radius: the centre of a 128×128 crop matched the 256×256 result exactly. Output more than 21 input pixels from an artificial tile edge is therefore exact, which makes small overlaps effective.

## Traps

1. **Do not export `eval_conv`.** The stored `eval_conv` tensors are not the trained result (48→48 ones peak at 0.048, while the merged weights reach 27.1). Resselt overwrites them at run time from `conv.0`, `conv.1`, `conv.2` and `sk`. Port `Conv3XC.update_params` to the exporter and do the merge in FP32 or higher.
2. **The last concat input is after SiLU.** `SPAB.forward` returns `out1`, but `act1` is `SiLU(inplace=True)`, so the value handed to `conv_cat` is already activated. Checked: it equals `silu(c1_r(x))`, not `c1_r(x)`.
3. **Freeze the merge before timing Torch.** Resselt repeats it on every forward. At 256×256 that costs 34.7 ms against 24.7 ms once frozen, with identical output. Use the frozen model as the baseline and for ONNX export.
4. **`no_norm` changes the input.** Without it, SPAN uses `(x - mean) * img_range`. Neither value can be read from tensor shapes. Reject checkpoints without `no_norm` until one is needed.

## Probe results

One centre tile of the first `samples/2x-test` image, Torch on the RTX 3050 Laptop. These are quick checks, not benchmark results.

| | Batch-1 256×256 ms | PSNR vs FP32 dB |
| --- | ---: | ---: |
| Eager FP32, merge frozen | 24.7 | reference |
| Eager FP16, merge frozen | 16.4 | 70.76 |

FP16 stayed finite, including on a black tile. The largest activation seen was 158.4, after `block_1.c2`.

## Implementation

- **Package:** family 10, schema 1. The architecture section holds `SPAN_CONFIG`, and the weight section holds 22 merged convolutions (`SPAN_FILTERS`) as FP32 OHWI, each followed by its bias. The exporter merges `Conv3XC` in FP64 with the code SMoSR's `ConvNXC` uses, and rejects checkpoints without `no_norm`.
- **`fp32`:** NCHW cuDNN convolutions, with small kernels for bias, SiLU, the gate, the 1×1 `conv_cat` and the pixel shuffle.
- **`mixed` and `fp16`:** NHWC FP16 features and 16×16-pixel Tensor Core tiles. Each convolution is fused with the pointwise work after it (`conv_silu`, `conv_gate`, `conv_tail`). Bias, SiLU and gate math is FP32.
  - `mixed` accumulates in FP32 and has FP32 input and output.
  - `fp16` accumulates in FP16, except in `conv_1` and the tail, and has FP16 input and output.
- **Merged final layer:** `conv_2` and `conv_cat` run as one kernel (`conv_mix`). The part of `conv_cat` that reads `conv_2` folds exactly into the 3×3 weights, and the other three inputs become 1×1 taps. The merge happens when the session opens, so the package is unchanged.
- **Shared code:** `cuda/common/conv48.cuh` holds the 48-channel Tensor Core convolution for SMoSR and SPAN. SMoSR keeps its 8×16 tile. At that tile size the SPAN kernels gave the same bits before and after the header was refactored.

## Results

RTX 3050 Laptop (4 GB), driver 610.62, the workload above. Reports and rendered pages are under `output/page-baselines/span-2x/batch-1/`.

### Tile latency

Each tile is a synchronized batch-1 call. The native rows include host copies; the other rows do not. PSNR is raw float against Torch FP32. VRAM is the sampled device peak above the background before setup.

| Backend | ms/tile per image | Mean | Median | Total s | MPx/s | PSNR dB per image | SSIMULACRA2 per image | VRAM MiB |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| Torch FP32, merge frozen | 24.08 / 24.32 / 24.62 | 24.34 | 23.39 | 7.010 | 1.96 | reference | reference | 208 |
| TorchInductor FP16 | 9.69 / 10.06 / 10.28 | 10.01 | 9.28 | 2.882 | 4.76 | 70.49 / 70.75 / 70.11 | 87.94 / 89.32 / 89.90 | 50 |
| TensorRT-RTX FP16 | 6.69 / 6.60 / 6.74 | 6.68 | 6.29 | 1.923 | 7.14 | 61.22 / 62.09 / 62.76 | 87.58 / 89.20 / 89.76 | 140 |
| native `fp32` | 21.21 / 21.22 / 21.32 | 21.25 | 20.45 | 6.119 | 2.24 | 137.64 / 138.42 / 136.85 | 89.68 / 90.72 / 91.40 | 82 |
| native `mixed` | 6.20 / 6.24 / 6.18 | 6.21 | 5.82 | 1.788 | 7.68 | 75.80 / 75.87 / 75.66 | 88.06 / 89.46 / 89.99 | 38 |
| **native `fp16`** | 4.47 / 4.20 / 4.18 | **4.28** | 4.29 | 1.233 | 11.13 | 70.03 / 70.71 / 68.59 | 87.80 / 89.29 / 89.84 | 36 |

Compare SSIMULACRA2 between backends, not with 100: even `fp32` at 137 dB scores about 90 here.

### Whole pages against libaji

Each side tiles the page itself on the GPU: `aji_img_upscale` with even tiles, and `run_tiled(tiling="even")`. Both use 96 tiles per page. Three interleaved runs; the totals cover the three pages.

| Backend | Total s per run | Median s | MPx/s | SSIMULACRA2 per image | VRAM MiB |
| --- | --- | ---: | ---: | --- | ---: |
| libaji FP16 | 1.024 / 1.028 / 0.997 | 1.024 | 13.40 | 87.78 / 89.14 / 89.74 | 74 |
| native `fp16` | 1.199 / 1.175 / 1.136 | 1.175 | 11.68 | 87.89 / 89.28 / 89.89 | 36 |
| native `mixed` | 1.580 / 1.523 / 1.563 | 1.563 | 8.78 | 88.03 / 89.47 / 89.95 | 38 |

Larger tiles help: `fp16` at tile 512 took 320 ms per page against 376 ms at 256, and the 8-bit output differed by at most 1. libaji was not measured at 512.

## Optimization log

The first working version took 1.230 s for the three pages in `fp16` (median of three runs) and 4.50 ms per tile. Kernel times below are per launch at 256×256 on random data.

| Change | Result |
| --- | --- |
| 16×16 tiles instead of 8×16 | `conv_silu_f16` 0.155 → 0.138 ms; kept |
| `conv_2` and `conv_cat` as one kernel, FP16 accumulation in `fp16` | 0.41 → 0.24 ms; costs about 1.6–2.5 dB raw PSNR in `fp16`; kept |
| 12×16 tiles, or three taps per barrier | slower |
| Fast division, `exp2f`, reading the gate's shortcut early, `__launch_bounds__(256, 2)` | within noise; early shortcut reads slow `conv_gate_f32` by 30% |
| Batch 2 to 8 in `run_tiled` | about 4% faster pages |

## GPU tiler

These changes are in the shared CUDA tiler, so every family gets them. Times are per SPAN page (1733×2600, 96 tiles, 2×).

| Part | Before | After |
| --- | ---: | ---: |
| `extract_tiles` | 3.3 ms | 3.1 ms |
| `blend_tiles` | 21–22 ms | 13.4 ms |
| `finish_strip` | 11 ms | 2.3 ms |
| Download and copy into the result array | about 19 ms after the last tile | overlaps with rendering |

- `blend_tiles` writes pixels that belong to one tile straight to the page, and only shared pixels go through the weighted sums. Each block works out a row's weight once instead of once per pixel.
- Finished strips download on a second stream and are copied out while later tiles render. Raw float output and overlap 0 still download at the end.
- Output is unchanged: 549 synthetic layouts in a kernel harness and 64 `run_tiled` layouts with the SPAN model were bit-identical to the old tiler.

Same process, three interleaved rounds: 381 → 360 ms per page. Against libaji, three new interleaved runs:

| Backend | Total s per run | Median s | SSIMULACRA2 per image |
| --- | --- | ---: | --- |
| libaji FP16 | 0.993 / 1.016 / 1.039 | 1.016 | 87.78 / 89.14 / 89.74 |
| native `fp16` | 1.101 / 1.176 / 1.111 | 1.111 | 87.89 / 89.28 / 89.89 |

The same work found a crash when a CUDA session closed in a process without another CUDA user such as PyTorch. Every family released the CUDA context before its modules and streams. `InferenceSession` now holds the context until everything else is freed.

## Second speed pass (2026-12-16)

| Change | Per launch | Output |
| --- | --- | --- |
| `blend_tiles` blocks of 16 rows instead of 64 (every family) | 126 -> 49 us | bit-identical on 288 `run_tiled` layouts |
| `pack_f16` / `pack_f32` store 16 bytes at a time | 40 -> 17 us (`pack_f16`) | bit-identical |
| `tanh.approx.f32` for SiLU and the gate, `fp16` only | `conv_silu_f16` 144 -> 138 us | 69.97 / 70.70 / 68.31 dB against `fp32`, was 70.03 / 70.71 / 68.59 |

`blend_tiles` was waiting on memory latency: a 512x512 output tile had only 16 blocks, each going through 64 rows in order. Eight rows per block was no faster than 16.

Best page time in the same process, first page: 341-345 -> 333 ms after the first two changes, then 333-338 -> 320-322 ms with the fast `tanh`. Batch 8 takes 306 ms.

Whole pages against libaji, four interleaved runs, total of three pages. Only run 1 saved images and scores, and it was slower for both sides:

| Backend | Total s per run | Median of runs 2-4 | SSIMULACRA2 per image |
| --- | --- | ---: | --- |
| libaji FP16 | 1.134 / 0.979 / 0.978 / 0.979 | 0.979 | 87.78 / 89.14 / 89.74 |
| native `fp16` | 0.999 / 0.948 / 0.951 / 0.953 | 0.951 | 87.86 / 89.38 / 89.82 |

Tried and dropped: loading the weights through L1 (`cp.async.ca`), which was no faster.

SMoSR shares `conv48.cuh` but keeps the exact SiLU. Define `CONV48_FAST_SILU` to switch it, after checking its quality.

## Next steps

1. **GPU tiler.** The Vulkan tiler (`tiling.comp`) has none of the changes above.
2. **Small kernels.** `conv_gate_f16` takes about 25 us longer than `conv_silu_f16`, and `conv_rgb` and `conv_tail` take 77-88 us for a third of the arithmetic.
3. Vulkan. `nhwc.rs` already has fused convolution kernels, and the same package will work.

## Reproducing

```powershell
pemulih-gambar-cli export models/illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors -o output/native/span_s_2x.ummodel --kernel span
# Per tile: run fp32 first, then inductor, rtx, native-fp32, native-mixed, native-fp16
C:\Python314\python.exe scripts/benchmark_esrgan.py span-2x fp32 --output output/page-baselines
C:\Python314\python.exe scripts/benchmark_esrgan.py span-2x native-fp16 --native-model output/native/span_s_2x.ummodel --output output/page-baselines
# Whole pages
C:\Python314\python.exe scripts/benchmark_esrgan.py span-2x native-fp16 --native-model output/native/span_s_2x.ummodel --gpu-tiled --output output/page-baselines
C:\Python314\python.exe scripts/benchmark_esrgan_aji.py span-2x --output output/page-baselines
```
