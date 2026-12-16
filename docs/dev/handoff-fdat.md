# FDAT handoff

Status (2026-12-16): **stage 1 is done.** 2× FDAT-M runs on CUDA in `fp32`, `mixed` and `fp16`, and native `fp16` beats AJI (libaji). 4× FDAT-M opens and matches Torch but has not been benchmarked or tuned. FDAT-XL exports, and sessions reject it.

Work through the models in this order, finishing each stage before starting the next:

1. **2× FDAT-M (unshuffle):** implement and optimize on this model until it beats AJI (libaji).
2. **4× FDAT-M:** compare with AJI, then look for more speed.
3. **4× FDAT-XL:** only once both M models are done and well optimized.

The code must leave room for XL from the start. See [Leave room for FDAT-XL](#leave-room-for-fdat-xl).

## Workload

Confirmed by the user: batch 1, 256×256 tiles, even tiling with a centered **overlap of 32**.

- 2× (stage 1): `samples/2x-test/`, three pages of 1733×2600, 1733×2600 and 1812×2600, 96 tiles each.
- 4× (stages 2 and 3): `samples/4x-test/`, four 900×1350 images.

## Stage 1 results: 2× FDAT-M

RTX 3050 Laptop, 2026-12-16. Torch FP32 has TF32 turned off.

### Pages against AJI

`run_tiled` against AJI's own tiling, four interleaved rounds in seconds. Only round 1 saved images and scores.

| Page | Native `fp16` | AJI FP16 |
| --- | --- | --- |
| 1 | 2.154, 2.157, 2.196, 2.153 | 2.548, 2.573, 2.536, 2.561 |
| 2 | 2.178, 2.153, 2.166, 2.152 | 2.564, 2.536, 2.544, 2.567 |
| 3 | 2.191, 2.173, 2.177, 2.170 | 2.573, 2.593, 2.600, 2.560 |
| Total, median round | **6.50** (2.11 MPx/s) | **7.69** (1.78 MPx/s) |

Native takes about 15% less time and won every round. Three later `mixed` rounds, not interleaved with AJI, took 7.74, 7.43 and 7.28 s.

| | PSNR dB, page 1 / 2 / 3 | SSIMULACRA2, page 1 / 2 / 3 |
| --- | --- | --- |
| Native `fp16` | 59.22 / 60.49 / 62.12 | 87.79 / 89.24 / 89.75 |
| Native `mixed` | 63.18 / 63.84 / 65.72 | 87.98 / 89.53 / 89.96 |
| AJI FP16 | 58.42 / 59.27 / 61.20 | 87.82 / 89.21 / 89.87 |

- PSNR here compares the 8-bit pages with the FP32 PNG, because AJI only returns 8-bit pages.
- SSIMULACRA2 is level. Scoring the same native pixels twice gave 87.79 and 87.64, and AJI's own runs spread by up to 0.18.
- Peak VRAM above each process's background was 43–66 MiB for native and 92–156 MiB for AJI. The two backgrounds are taken at different points, so compare them loosely. The native activation arena is 32 MiB in `fp16` and 40 MiB in `mixed`.

### Individual batch-1 tiles

Raw-float PSNR against Torch FP32, and the average of separately timed, synchronized tile calls. AJI is missing because its API takes whole pages.

| Backend | ms/tile, page 1 / 2 / 3 | PSNR dB | SSIMULACRA2 |
| --- | --- | --- | --- |
| Torch FP32 | 137.60 / 152.28 / 143.31 | reference | reference |
| TorchInductor FP16 | 44.99 / 51.40 / 45.35 | 69.91 / 71.56 / 71.35 | 87.69 / 89.35 / 89.91 |
| TensorRT-RTX FP16 | 45.53 / 45.21 / 45.66 | 67.82 / 68.61 / 68.47 | 87.87 / 89.25 / 89.87 |
| Native `fp32` | 73.12 / 73.64 / 76.14 | 134.41 / 138.18 / 127.91 | 89.64 / 90.84 / 91.24 |
| Native `mixed` | 29.60 / 27.34 / 26.30 | 72.62 / 74.11 / 74.28 | 87.78 / 89.51 / 89.88 |
| Native `fp16` | 23.63 / 24.21 / 23.86 | 67.49 / 69.40 / 67.68 | 87.64 / 89.31 / 89.83 |

### Parity

Native against Torch FP32 on one crop per size: 256×256, 128×128, 255×251, 45×83, 5×9, and batch 2 at 34×50. `mixed` gave 71–73 dB and `fp16` 66–72 dB. `fp32` is at 138 dB against Torch **FP64**. It shows only 86 dB against Torch FP32 with default settings, because Torch then runs convolutions in TF32.

### What was built and what paid off

| Step | `fp16` tile graph | `fp16` PSNR, 256×256 |
| --- | ---: | ---: |
| First version: linears fused with LayerNorm, residual and GELU | 24.7 ms | 66.9 dB |
| Window attention and depthwise layers fused in | 22.0 ms | 67.2 dB |
| FP32 sums in the two RGB convolutions | 22.3 ms | 71.0 dB |

PSNR in this table is against native `fp32` on a synthetic pattern (`fdat_precision_parity`).

- **Memory traffic is the limit**, not the Tensor Cores. One CUDA block handles one 8×8 window, so `fc2_attn` runs the FFN's depthwise layer, `fc2`, the residual, LayerNorm, QKV and window attention without writing Q, K or V. Channel blocks compute their depthwise branch inside `proj_fc1_channel`.
- **The spatial blocks' depthwise branch stays separate**, because the channel map needs its average over the tile first.
- **FP16 accumulation in the linear layers costs no precision.** Switching them to FP32 left PSNR unchanged and took 0.8–1.9 ms more. All of the loss came from cuDNN's FP16 convolutions, so only the two cheap RGB ones use FP32 sums. Doing the same in every convolution gains another 2 dB for about 1 ms.

### Ideas left

- `128 → 512` convolution plus its shuffle and GELU: about 1 ms of 22. A kernel with only the 2×2 non-zero taps would do less than half of the work and free an 8 MiB buffer.
- The trunk convolutions, 5 × 0.18 ms, could include the residual sums around them.
- At 4× the upsampler buffers set the peak memory. DAT2's strips would cut it.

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

## Leave room for FDAT-XL

XL changes only widths and counts; it has no new operation. Keep it cheap to add without building it early:

- **Read every size from the checkpoint and package**: embed dim, heads, groups, blocks per group, FFN width, AIM bottleneck, scale and unshuffle factor. Do not hard-code 120 channels, 4 heads or 24 blocks in the exporter, the package reader or the Rust session.
- **Keep head dim 30 and window 8 fixed**, and reject anything else. All three models share them.
- **Template the CUDA kernels on heads and slots**: 4 heads and 128 slots for M, 6 heads and 192 slots for XL. XL's 192-slot layout is DAT2's. Instantiate only M until stage 3, and have the session reject other widths clearly.
- **Size buffers, shared memory and registers from the width.** A fused kernel tuned for 128 slots may not fit at 192. DAT2's 192-channel linear kernels use 48 KiB of shared memory, which is a useful check.
- **Include the architecture in the plan-cache key**, so M and XL plans cannot mix.
- **Expect it to be heavy.** XL has 72 blocks against 24, each 1.5× as wide. Check VRAM on 4 GB before choosing its tile size.

The exporter can support XL from stage 1, since only sizes differ. That gives an early check that nothing in the package assumes M.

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
- **Session:** `rt/src/kernels/fdat/`. `layout.rs` pads heads to 32 slots and turns the transposed convolutions into 3×3 ones when the package is opened. `forward.rs` runs the network.
- **Kernels:** `cuda/kernels/fdat/kernels.cu`, templated on the head count. Entry points are named `NAME_hHEADS_PRECISION`.
- **For XL:** add the three macro lines for 6 heads at the end of `kernels.cu`, and `6` to `SUPPORTED_HEADS`. Registers are at 125–128 of the 128 that two blocks per SM allow at 4 heads with 256 threads, so expect to retune the block size.

Run the checks with `cargo test --release -p pemulih-gambar-rt fdat -- --ignored --nocapture`. They need `output/native/fdat_m_2x.ummodel`, and cuDNN and cuBLASLt on `PATH`. The page benchmarks are `scripts/benchmark_esrgan.py fdat-m-2x` and `scripts/benchmark_esrgan_aji.py fdat-m-2x`.

## Comparing with AJI

Beating AJI is the condition for leaving stage 1, so get its number before optimizing.

- AJI is `output/aji/aji.dll`, run on its CUDA backend from an FP16 ONNX export. `run_libaji_backend` in `scripts/benchmark_dat2.py` has the working setup, including the export with dynamic height and width.
- FDAT exports to ONNX (opset 20, dynamic size) and AJI runs it on CUDA. `scripts/benchmark_esrgan_aji.py` does both.
- Compare native `fp16` with AJI FP16, and report `mixed` beside it.
- AJI treats `overlap = 0` as its 128-pixel default ([measurement notes](handoff-dat2.md)); the overlap of 32 used here is passed through.
- Interleave the runs. This laptop GPU drifts between sessions: for DAT2, AJI took 40.3 s on one day and 34.7–36.1 s on another.
- "Better" means a lower total time across repeated runs with PSNR and SSIMULACRA2 no worse than AJI's. Report VRAM too, because AJI used less than native on DAT2.

## Order of work

### Stage 1: 2× FDAT-M (unshuffle)

Done, see [the results](#stage-1-results-2-fdat-m).

### Stage 2: 4× FDAT-M

1. Run the same baselines, including AJI, and the stage 1 build unchanged.
2. Parity already holds on the stage 1 build: 67.1 dB in `fp16` and 71.2 dB in `mixed` at 256×256, 62 dB or better at odd and small sizes.
3. Profile again. A 256×256 tile has four times the tokens here, and the upsampler works at higher resolution, so the hot spots may move.
4. Re-run stage 1 after every change that is kept, so the 2× model does not get slower.

### Stage 3: 4× FDAT-XL

1. Run the baselines and choose a tile size that fits in 4 GB.
2. Instantiate the 6-head, 192-slot kernels and check parity.
3. Profile and retune the width-dependent choices, then re-run both M models.

Vulkan comes after all three, if wanted.
