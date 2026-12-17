# FDAT handoff

Status (2026-12-16): **all three stages are done.** 2× and 4× FDAT-M and 4× FDAT-XL run on CUDA in `fp32`, `mixed` and `fp16`, and native `fp16` beats AJI (libaji) on all of them.

The models were done in this order: 2× FDAT-M (unshuffle), 4× FDAT-M, 4× FDAT-XL.

## Workload

Confirmed by the user: batch 1, 256×256 tiles, even tiling with a centered **overlap of 32**.

- 2× (stage 1): `samples/2x-test/`, three pages of 1733×2600, 1733×2600 and 1812×2600, 96 tiles each.
- 4× (stages 2 and 3): `samples/4x-test/`, four 900×1350 images.

## Results: 4× FDAT-XL

RTX 3050 Laptop, 2026-12-16, 256×256 tiles, which fit in 4 GB on every backend.

### Pages against AJI

`run_tiled` against AJI's own tiling, three interleaved rounds in seconds. Only round 1 saved images and scores. Each image has 24 tiles.

| Image | Native `fp16` | AJI FP16 |
| --- | --- | --- |
| 001 | 9.124, 9.185, 9.486 | 13.005, 13.871, 12.781 |
| 002 | 9.154, 9.146, 9.006 | 13.105, 13.976, 12.781 |
| 004 | 9.163, 9.189, 8.935 | 13.081, 13.764, 12.804 |
| 005 | 9.169, 9.146, 8.934 | 13.119, 13.967, 12.796 |
| Total, median round | **36.61** (0.13 MPx/s) | **52.31** (0.09 MPx/s) |

Native takes about 30% less time and won every round. One later `mixed` round took 42.06 s.

| | PSNR dB, image 001 / 002 / 004 / 005 | SSIMULACRA2 |
| --- | --- | --- |
| Native `fp16` | 64.86 / 67.09 / 62.85 / 59.82 | 86.94 / 87.20 / 86.27 / 85.80 |
| Native `mixed` | 67.11 / 70.50 / 65.26 / 62.01 | 86.99 / 87.20 / 86.41 / 85.98 |
| AJI FP16 | 63.44 / 65.80 / 61.73 / 59.85 | 86.81 / 86.78 / 86.19 / 85.83 |

PSNR compares the 8-bit pages with the FP32 PNG. Image 005 is level; native is ahead on the other three.

### Individual batch-1 tiles

Raw-float PSNR against Torch FP32, and the average of separately timed, synchronized tile calls.

| Backend | ms/tile, image 001 / 002 / 004 / 005 | PSNR dB | SSIMULACRA2 |
| --- | --- | --- | --- |
| Torch FP32 | 2809.3 / 2738.5 / 2808.9 / 3096.4 | reference | reference |
| TorchInductor FP16 | 910.7 / 912.5 / 913.7 / 919.0 | 69.04 / 69.72 / 68.69 / 69.31 | 86.83 / 86.94 / 86.08 / 85.76 |
| TensorRT-RTX FP16 | 936.6 / 955.9 / 946.6 / 947.8 | 65.21 / 64.96 / 63.55 / 65.55 | 86.70 / 86.90 / 85.81 / 85.82 |
| Native `fp32` | 1409.2 / 1408.0 / 1541.1 / 1539.4 | 114.46 / 113.74 / 110.00 / 120.63 | 88.29 / 89.17 / 87.17 / 87.60 |
| Native `mixed` | 484.2 / 484.0 / 484.0 / 484.7 | 72.76 / 73.41 / 71.40 / 71.88 | 87.00 / 87.10 / 86.32 / 85.87 |
| Native `fp16` | 384.7 / 385.2 / 388.4 / 385.7 | 66.01 / 67.31 / 65.05 / 66.17 | 86.64 / 87.06 / 86.01 / 85.75 |

### What XL needed

| Step | Tile graph, `fp16` |
| --- | ---: |
| First version: 384-thread blocks, one per SM | 496 ms |
| Two blocks per SM | 372 ms |

- **Two blocks per SM matter more than registers.** That leaves 80 registers per thread instead of up to 160, and some kernels spill 16–88 bytes. Every kernel that had run one block got 19–33% faster.
- **Shared memory:** the linear stages take the whole 48 KiB. So `fc2_gram` adds its Gram sums straight to the partial sums in memory, and the upsampling kernels stage 32 channels at a time.

### Stage 3 and the M models

The [strips](#strips) and the shared kernel changes cost FDAT-M a little speed. The old and new builds, alternating over five rounds of whole-page totals (median, seconds):

| Model | Stage 2 build | Stage 3 build | Arena, `fp16` |
| --- | ---: | ---: | ---: |
| 2× | 5.92 | 6.00 (+1.4%) | 26.4 MiB, unchanged |
| 4× | 7.66 | 7.93 (+3.5%) | 98.9 → 82.9 MiB |

About 1.4% of the 4× cost is the strips. Both models still beat AJI in three new interleaved rounds: 5.95 against 8.18 s at 2×, and 7.83 against 10.02 s at 4×. The M tables below are from stage 2.

## Results: 4× FDAT-M

RTX 3050 Laptop, 2026-12-16. Torch FP32 has TF32 turned off.

### Pages against AJI

`run_tiled` against AJI's own tiling, four interleaved rounds in seconds. Only round 1 saved images and scores. Each image has 24 tiles.

| Image | Native `fp16` | AJI FP16 |
| --- | --- | --- |
| 001 | 1.715, 1.846, 2.121, 1.815 | 2.339, 2.393, 2.473, 2.364 |
| 002 | 1.740, 1.870, 1.886, 1.860 | 2.511, 2.403, 2.726, 2.334 |
| 004 | 1.731, 1.893, 1.828, 1.860 | 2.562, 2.334, 2.475, 2.328 |
| 005 | 1.785, 1.869, 2.010, 1.804 | 2.616, 2.382, 2.592, 2.345 |
| Total, median round | **7.41** (0.66 MPx/s) | **9.77** (0.50 MPx/s) |

Native takes about 24% less time and won every round. The stage 1 build, before any work on 4×, took 8.20–8.40 s against 9.29–10.16 s for AJI. Three later `mixed` rounds, not interleaved with AJI, took 9.16, 8.44 and 8.47 s.

| | PSNR dB, image 001 / 002 / 004 / 005 | SSIMULACRA2 |
| --- | --- | --- |
| Native `fp16` | 64.79 / 67.48 / 60.87 / 64.11 | 87.63 / 88.87 / 86.02 / 86.58 |
| Native `mixed` | 66.94 / 70.36 / 62.85 / 66.58 | 87.72 / 88.99 / 86.07 / 86.75 |
| AJI FP16 | 63.97 / 66.77 / 60.55 / 62.90 | 87.69 / 89.00 / 86.12 / 86.48 |

- PSNR compares the 8-bit pages with the FP32 PNG, because AJI only returns 8-bit pages.
- SSIMULACRA2 is level: native is 0.06–0.13 lower on three images and 0.10 higher on one, and rescoring native moved it by up to 0.09.
- For memory, see [VRAM](#vram).

### Individual batch-1 tiles

Raw-float PSNR against Torch FP32, and the average of separately timed, synchronized tile calls.

| Backend | ms/tile, image 001 / 002 / 004 / 005 | PSNR dB | SSIMULACRA2 |
| --- | --- | --- | --- |
| Torch FP32 | 556.7 / 566.5 / 553.2 / 553.6 | reference | reference |
| TorchInductor FP16 | 164.3 / 166.1 / 165.1 / 166.3 | 69.19 / 68.85 / 65.43 / 69.53 | 87.71 / 88.98 / 86.16 / 86.63 |
| TensorRT-RTX FP16 | 183.7 / 181.8 / 186.1 / 186.2 | 63.53 / 64.42 / 55.64 / 65.12 | 87.55 / 88.84 / 85.07 / 86.67 |
| Native `fp32` | 320.0 / 300.0 / 301.7 / 302.4 | 103.16 / 102.68 / 87.78 / 108.69 | 88.17 / 89.29 / 86.64 / 87.46 |
| Native `mixed` | 95.3 / 97.4 / 99.0 / 94.8 | 72.97 / 73.62 / 67.42 / 72.21 | 87.72 / 89.04 / 86.16 / 86.66 |
| Native `fp16` | 74.7 / 78.7 / 79.1 / 80.8 | 67.33 / 67.29 / 63.56 / 67.56 | 87.67 / 88.96 / 85.97 / 86.67 |

Image 004 scores lowest in every backend, native `fp32` included.

## Results: 2× FDAT-M

The same setup. Each page has 96 tiles.

### Pages against AJI

| Page | Native `fp16` | AJI FP16 |
| --- | --- | --- |
| 1 | 1.790, 1.786, 1.790, 1.976 | 2.604, 2.561, 2.711, 2.806 |
| 2 | 1.850, 1.783, 1.792, 1.964 | 2.676, 2.579, 2.741, 2.764 |
| 3 | 1.871, 1.810, 1.823, 2.100 | 2.742, 2.606, 2.802, 2.969 |
| Total, median round | **5.46** (2.51 MPx/s) | **8.14** (1.69 MPx/s) |

Native takes about 33% less time and won every round. The GPU was warmer than when stage 1 ended: AJI's median was 7.69 s then, and native's 6.50 s. Three later `mixed` rounds took 7.24, 7.14 and 6.59 s.

| | PSNR dB, page 1 / 2 / 3 | SSIMULACRA2, page 1 / 2 / 3 |
| --- | --- | --- |
| Native `fp16` | 59.62 / 60.58 / 61.98 | 87.67 / 89.32 / 89.78 |
| Native `mixed` | 63.99 / 64.42 / 66.00 | 87.99 / 89.46 / 90.01 |
| AJI FP16 | 58.42 / 59.27 / 61.20 | 87.75 / 89.33 / 89.75 |

### Individual batch-1 tiles

| Backend | ms/tile, page 1 / 2 / 3 | PSNR dB | SSIMULACRA2 |
| --- | --- | --- | --- |
| Torch FP32 | 137.60 / 152.28 / 143.31 | reference | reference |
| TorchInductor FP16 | 44.99 / 51.40 / 45.35 | 69.91 / 71.56 / 71.35 | 87.69 / 89.35 / 89.91 |
| TensorRT-RTX FP16 | 45.53 / 45.21 / 45.66 | 67.82 / 68.61 / 68.47 | 87.87 / 89.25 / 89.87 |
| Native `fp32` | 76.84 / 72.00 / 74.67 | 134.43 / 138.18 / 127.90 | 89.60 / 90.87 / 91.19 |
| Native `mixed` | 27.69 / 25.69 / 25.62 | 74.29 / 75.06 / 74.54 | 87.98 / 89.51 / 89.95 |
| Native `fp16` | 21.31 / 21.34 / 20.64 | 68.22 / 69.69 / 68.06 | 87.68 / 89.29 / 89.81 |

## VRAM

MiB with one 256×256 tile shape prepared, batch 1.

| Backend | 2× | 4× | 4× XL |
| --- | ---: | ---: | ---: |
| Native `fp16` | 42 | 98 | 186 |
| Native `mixed` | 50 | 130 | 234 |
| Native `fp32` | 146 | 458 | 764 |
| TensorRT-RTX FP16 | 156 | 290 | 479 |
| TorchInductor FP16 | 130 | 524 | 705 |
| Torch FP32 | 266 | 788 | 1520 |

These are the drop in free memory over a whole run, without the CUDA context. The Torch rows include memory that PyTorch's allocator keeps reserved; peak allocated on the M models was 62 / 222 MiB for Inductor and 133 / 452 MiB for FP32.

AJI only has a device-wide reading that **includes** its CUDA context. Measured the same way, native adds 62 MiB for the context:

| Backend, with CUDA context | 2× | 4× | 4× XL |
| --- | ---: | ---: | ---: |
| Native `fp16` | 104 | 160 | 248 |
| Native `mixed` | 112 | 192 | 296 |
| AJI FP16, lowest round | 92 | 220 | 336 |

Other programs on the desktop move device-wide readings, so the lowest round is the most reliable one. AJI's other rounds read up to 297 at 2× and 483 at 4×.

The `fp16` arena is 26.4 MiB at 2×, 82.9 at 4× and 123.8 for XL, with no cuDNN workspace. FDAT-M adds 9.3 MiB of weights. `fp32` on FDAT-M also needs a workspace of 48.5 (2×) or 168.5 MiB (4×).

### Strips

From 1,024 windows per launch up (256×256 features), the half modes run the FFN and the upsampler in strips of window rows. The hidden channels and the first upsampling's output then live in a ring of rows instead of whole planes: 5 planes instead of 6.

| 256×256 tile, `fp16` | Arena | Cost |
| --- | --- | ---: |
| 4× FDAT-M | 98.9 → 82.9 MiB | 1.4% |
| 4× FDAT-XL | 147.8 → 123.8 MiB | within noise |

- Below the threshold, small launches leave the GPU idle. On 2× FDAT-M, strips cost about 8% to save 4 MiB.
- Narrower strips save more but run slower. An earlier layout with strips of 4 rows reached 72.9 MiB at 4× for about 11% more time than the stage 2 build.
- **The ring counts whole windows.** When the height is not a multiple of 8, it can need more rows than a plane of the image has, so both planes are sized for it. Getting this wrong corrupted the top rows at 250 and 255 pixels but not at 256 or 261. `fdat_precision_parity` covers it.
- The threshold is tuned on this 16-SM GPU. Larger ones may need more windows before strips pay off.

## Parity

Native against Torch FP32 on one crop per size: 256×256, 128×128, 255×251, 45×83, 5×9, and batch 2 at 34×50.

| Model | `mixed` | `fp16` |
| --- | --- | --- |
| 2× | 73.9–75.0 dB | 67.7–72.1 dB |
| 4× | 69.3–71.3 dB, 63.6 at 5×9 | 66.0–67.2 dB, 62.6 at 5×9 |
| 4× XL | 70.4–74.2 dB, 67.0 at 5×9 | 67.3–67.9 dB, 66.5 at 5×9 |

2× `fp32` is at 138 dB against Torch **FP64**. `fp32` shows only 86–89 dB against Torch FP32 with default settings, because Torch then runs convolutions in TF32.

## What was built and what paid off

| Step | 2× tile graph | 4× tile graph | 2× `fp16` PSNR |
| --- | ---: | ---: | ---: |
| First version: linears fused with LayerNorm, residual and GELU | 24.7 ms | | 66.9 dB |
| Window attention and depthwise layers fused in | 22.0 ms | | 67.2 dB |
| FP32 sums in the two RGB convolutions | 22.3 ms | | 71.0 dB |
| Upsampling convolutions fused, 4 taps per phase | 20.7 ms | 80.7 ms | 71.4 dB |
| Residual loads before stores, channel attention fused into `proj_fc1` | 19.1 ms | | 71.4 dB |
| Gram matrices fused into `fc2` | 18.0 ms | 70.6 ms | 71.4 dB |

These are `fp16` graph medians at 256×256. PSNR is against native `fp32` on a synthetic pattern (`fdat_precision_parity`).

- **Memory traffic is the limit**, not the Tensor Cores. One CUDA block handles one 8×8 window, so `fc2_attn` runs the FFN's depthwise layer, `fc2`, the residual, LayerNorm, QKV and window attention without writing Q, K or V.
- **Channel attention needs two kernels and a softmax.** `fc2_gram` sums Q^T K over every 128th window and writes only V and the partial sums. `proj_fc1_channel` applies the attention to V and computes the depthwise branch. Partial sums are added in a fixed order, so the output does not depend on scheduling. Without Q and K in memory a block needs 4 planes instead of 6.
- **Do not interleave loads and stores of one plane.** In `fp16`, adding the previous convolution to `x` one lane at a time made `ln_attn` take 2.4 ms instead of 1.1 at 4×. Loading all rows of a warp at once goes too far: it made `proj_fc1` and `fc2` with a next block slower.
- **The spatial blocks' depthwise branch stays separate**, because the channel map needs its average over the tile first.
- **Watch `fc2_gram` at 4 heads.** It sits at the 128-register limit, so small changes to the code around its window loop move its time by up to 10%. A division per element for the ring of rows also slowed `fc2` and `fc2_attn`; it now happens once per block.
- **FP16 accumulation in the linear layers costs no precision.** Switching them to FP32 left PSNR unchanged and took 0.8–1.9 ms more at 2×. The loss came from cuDNN's FP16 convolutions, so the RGB ones use FP32 sums.

### Ideas left

- The trunk convolutions are about 5% of a tile and could include the residual sums around them.
- `fc2_gram` and `fc2_attn` are still about half of an XL tile.

## Checkpoints

In `models/illustjanai/`:

| File | Scale | Parameters | SHA-256 |
| --- | ---: | ---: | --- |
| `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors` | 4× | 4,030,623 | `87badd2462ec4fe9a4d6a1e971d27cabb17540961ac588a534a7f6e0b9e135cd` |
| `2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors` | 2× | 4,040,343 | `8ff2ba0b970e6939f3711077f5260fcded16b8388a939a27f153c687ff5da3e0` |
| `4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16.safetensors` | 4× | 23,118,819 | `fbafec1f5a126c251de8a21e177e5a710ba2e75c7fd88fe989eb8df0508790c9` |

Resselt 1.4.1 loads all three as `FDAT`. Despite the file names, the tensors are FP32 and not exactly representable in FP16 (or BF16 for XL), so package FP32 weights.

| Field | FDAT-M (both) | FDAT-XL |
| --- | --- | --- |
| Embed dim / heads / head dim | 120 / 4 / 30 | 180 / 6 / 30 |
| Groups × blocks | 4 × 6 | 6 × 12 |
| Window | 8×8, never shifted | same |
| FFN hidden | 240 | 360 |
| AIM bottleneck | 15 | 22 |
| Upsampler | `transpose+conv` | same |
| `MetaUpsample` | `[3, 5, 4, 120, 3, 64, 4]` | `[3, 5, 4, 180, 3, 64, 4]` |

Blocks alternate spatial and channel in every model. The [network](#network) below uses FDAT-M widths.

## Network

```text
x0 = conv_first(x)            4x: 3 -> 120.  2x: reflect-pad to even size, unshuffle(2), 12 -> 120
each group: x = conv(blocks(x)) + x          3x3, no bias
x = conv_after(x) + x0                       3x3, no bias
y = deconv(120 -> 120) -> GELU -> deconv(120 -> 3) -> conv 3x3 (3 -> 3)      both deconvs 4x4, stride 2, pad 1
crop to (h * scale, w * scale)

block: n = LayerNorm(x);  a = attention(n);  c = GELU(depthwise3x3(n))
  spatial block: x += a * sigmoid(W2 GELU(W1 avgpool(c))) + c
  channel block: x += a + c * sigmoid(S a)
  x += fc2(depthwise3x3(GELU(fc1(LayerNorm(x)))))
```

- **Spatial attention:** scale `30^-0.5`, plus a learned `[4, 64, 64]` bias added directly. There is no position MLP and no mask.
- **Channel attention:** q and k are L2-normalized over all tokens, then a 30×30 softmax per head with a learned temperature.
- QKV, `fc1`, `fc2`, both depthwise convolutions and the AIM layers have no bias. Both attention `proj` layers do.

## How it differs from DAT2

The design is close enough to start from the [DAT2 kernels](handoff-dat2.md), but these parts change:

| | DAT2 | FDAT-M |
| --- | --- | --- |
| Channels | 180 = 6 × 30 | 120 = 4 × 30 |
| Windows | 8×32 and 32×8 split, shifted in some blocks | 8×8, no shift |
| Position bias | Per relative offset, evaluated from an MLP | Full 64×64 table per head |
| Parallel branch | Depthwise on V, with BatchNorm | Depthwise on the normalized input, then GELU |
| Interaction | Both maps in every block | One map per block type |
| FFN | Gated, with a LayerNorm | Plain, with a 3×3 depthwise layer |
| Upsampler | Pixel shuffle | Transposed convolutions |

DAT2's padded head layout carries over: 30 lanes per 32-slot head gives 128 slots for 120 channels, which suits Tensor Core tiles. FDAT-XL uses DAT2's 192 slots.

## Traps

1. **Window padding has no mask.** When the feature size is not a multiple of 8, Resselt pads on the right and bottom with zeros *after* LayerNorm. Those tokens still take part in the softmax through the bias table, so match that exactly.
2. **Results depend on tile size.** Channel attention and the average pool cover the whole tile. The centre of a 128×128 crop differed from the 256×256 result by up to 0.025 (2×) and 0.096 (4×). Use identical tiles on every backend. Extra overlap cannot make the result independent of tile size.
3. **Unused weights.** Spatial blocks never use `inter.sg` and channel blocks never use `inter.cg`, but the checkpoint stores both. Skip them in the package.
4. **2× metadata says 4×.** `MetaUpsample` stores scale 4 for the unshuffle model. Derive the real scale from `conv_first.1.weight`, as Resselt does.
5. **Two LayerNorm epsilons.** The blocks use `nn.LayerNorm`, with the default `1e-5`. The custom class with `1e-6` belongs to an upsampler these models do not use.

## Transposed convolutions

No current kernel does a transposed convolution, but none is needed. A 4×4, stride-2, pad-1 transposed convolution equals a zero-padded 3×3 convolution with 4× the output channels followed by a pixel shuffle. Checked in FP64 against `nn.ConvTranspose2d`: the largest difference was 4.4e-16, borders included.

For output phase `(a, b)`, input tap `(i, j)` of the 3×3 filter takes source weight `(a + 1 - 2(i - 1), b + 1 - 2(j - 1))` when both indices are in 0–3, and zero otherwise. Only 4 of the 9 taps are non-zero per phase.

- Convert at export, then reuse the existing convolution and shuffle kernels. That is the simplest correct version.
- Those convolutions waste 5 of 9 taps, and the second runs at 2× feature resolution (120 → 12). Write a dedicated 2×2-tap kernel only if profiling shows they matter. For comparison, try cuDNN's backward-data convolution.

## Probe results

One centre tile per model, Torch on the RTX 3050 Laptop. These are quick checks, not benchmark results.

| Model | Eager FP32 ms | Eager FP16 ms | FP16 PSNR vs FP32 dB | Torch FP32 peak MiB |
| --- | ---: | ---: | ---: | ---: |
| 4× FDAT-M, 256×256 | 636.1 | 267.9 | 67.23 | 473 |
| 2× FDAT-M unshuffle, 256×256 | 159.2 | 74.4 | 67.52 | 145 |

The 2× model works on 128×128 features, so it is about a quarter of the work. FP16 stayed finite, including on black tiles, and the largest activation seen was about 12. Keep the channel-attention norms and dot products in FP32 anyway: they sum over every token in the tile.

## Implementation

- **Package:** `ModelFamily::FDAT = 11`, schema 1, FP32 weights in natural channel order. `FdatLayoutSpec` in `schema.rs` holds every size and the tensor order.
- **Session:** `rt/src/kernels/fdat/`. `layout.rs` pads heads to 32 slots when the package is opened. It turns the transposed convolutions into 3×3 ones for FP32 and into their non-zero taps for the half modes. `forward.rs` runs the network.
- **Kernels:** `cuda/kernels/fdat/kernels.cu`, templated on the head count. Entry points are named `NAME_hHEADS_PRECISION`.
- **Another width:** add an `FDAT(heads)` line at the end of `kernels.cu` and the count to `SUPPORTED_HEADS`. Head dim 30 and window 8 are fixed. Check that two blocks still fit on an SM.

Run the checks with `cargo test --release -p pemulih-gambar-rt fdat -- --ignored --nocapture`. They need `output/native/fdat_m_2x.ummodel`, and cuDNN and cuBLASLt on `PATH`. Set `FDAT_TEST_MODEL` to `fdat_m_4x` or `fdat_xl_4x` for the other packages. The page benchmarks are `scripts/benchmark_esrgan.py` and `scripts/benchmark_esrgan_aji.py` with the preset `fdat-m-2x`, `fdat-m-4x` or `fdat-xl-4x`.

## Comparing with AJI

- AJI is `output/aji/aji.dll`, run on its CUDA backend from an FP16 ONNX export. `run_libaji_backend` in `scripts/benchmark_dat2.py` has the working setup, including the export with dynamic height and width.
- FDAT exports to ONNX (opset 20, dynamic size) and AJI runs it on CUDA. `scripts/benchmark_esrgan_aji.py` does both.
- Compare native `fp16` with AJI FP16, and report `mixed` beside it.
- AJI treats `overlap = 0` as its 128-pixel default ([measurement notes](handoff-dat2.md)); the overlap of 32 used here is passed through.
- Interleave the runs. This laptop GPU drifts between sessions: for DAT2, AJI took 40.3 s on one day and 34.7–36.1 s on another.
- "Better" means a lower total time across repeated runs with PSNR and SSIMULACRA2 no worse than AJI's. Report VRAM too, because AJI used less than native on DAT2.

## Order of work

### Stage 1: 2× FDAT-M (unshuffle)

Done, see [the results](#results-2-fdat-m).

### Stage 2: 4× FDAT-M

Done, see [the results](#results-4-fdat-m).

### Stage 3: 4× FDAT-XL

Done, see [the results](#results-4-fdat-xl).

`crates/pemulih-gambar-rt/src/kernels/fdat/forward.rs` and `cuda/kernels/fdat/kernels.cu` (also see [CUDA Ada/Blackwell tuning](cuda-sm89-blackwell-tuning.md)).

## Vectorized Gram partial updates (2026-12-17)

`project_gram` now adds the adjacent Gram/norm floats with one aligned `float2`
load/store (`__align__(16)` on the shared `sums` array keeps the H=4 shared path
safe; H=6's global `partial` stride is 960 floats = 3840 bytes, 8-byte aligned).

On an RTX 4090 (`sm_89`, CUDA 13.3), isolated `fc2_gram_h*_fp16` fixtures were
bit-identical to the previous kernel on deterministic inputs:

| Fixture | Before | After | Change |
| --- | ---: | ---: | ---: |
| H=4, fh=128 | 0.0431 ms | 0.0431 ms | unchanged (shared path) |
| H=4, fh=192 | 0.1015 ms | 0.1009 ms | noise |
| H=6, fh=128 | 0.0734 ms | 0.0697 ms | -5.0% |
| H=6, fh=192 | 0.1788 ms | 0.1720 ms | -3.8% |

End-to-end with cuDNN cached plans on `4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16`
(`1x256x256`, FP16, 4 calls): baseline medians 40.19 / 39.86 ms versus 40.11 /
39.57 ms for the new build (minima 39.80 vs 39.48). H=4 uses the shared path
and is unchanged; the difference is small relative to model noise, as expected
from the small kernel share. The same tuning pass measured 128 vs 256 `CA_SPLITS` on the 4090 (128 blocks =
one block/SM on 128 SMs, although the kernel is built for 2 blocks/SM):
H=4 `fc2_gram_h4_fp16` + `channel_softmax_h4_fp16` total (gram + softmax) fell
from 0.0487 to 0.0434 ms at fh=128 and 0.1071 to 0.0849 ms at fh=192; H=6 fell
from 0.0793 to 0.0674 ms and 0.1847 to 0.1436 ms. That change is not landed yet
because it needs an SM-count-adaptive runtime split count, larger arena layout
and a 128-split path kept for 16-SM GPUs/Vulkan/HIP; see
[cuda-sm89-blackwell-tuning.md](cuda-sm89-blackwell-tuning.md) for details and
the other Ada/Blackwell findings.

Vulkan is done too (2026-12-17): [Vulkan port](vulkan-esrgan-span-fdat-dat2.md).
