# FDAT handoff

Status: not started (written 2026-12-15). Target: **FDAT-M**, to support IllustrationJaNai, then FDAT-XL. CUDA first.

Work through the models in this order, finishing each stage before starting the next:

1. **2× FDAT-M (unshuffle):** implement and optimize on this model until it beats AJI (libaji).
2. **4× FDAT-M:** compare with AJI, then look for more speed.
3. **4× FDAT-XL:** only once both M models are done and well optimized.

The code must leave room for XL from the start. See [Leave room for FDAT-XL](#leave-room-for-fdat-xl).

## Confirm before starting

[Adding new model kernels](adding-new-kernels.md) requires the user to confirm the workload first. Suggested, not yet confirmed:

- 2× (stage 1): `samples/2x-test/` (three JPEGs; the first is 1733×2600).
- 4× (stages 2 and 3): `samples/4x-test/` (four 900×1350 images), the same set as DAT2.
- Batch 1, 256×256 tiles, overlap 0.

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

## Suggested implementation

- **Family:** `ModelFamily::FDAT = 10` (or 11 if SPAN lands first), schema 1, FP32 weights. Store embed dim, heads, groups, blocks, window, FFN width, AIM width, scale and the unshuffle factor.
- **Accept only `transpose+conv`** and reject the other upsamplers with a clear message.
- **First version:** cuDNN for the dense convolutions, cuBLASLt for linear layers, and separate kernels for the rest.
- **Then fuse**, following what paid off in DAT2: fold LayerNorm into QKV, join projection, interaction, residual, LayerNorm and `fc1`, then join `fc2`, residual and the next block's LayerNorm and QKV. GELU and the depthwise layer sit between `fc1` and `fc2`.

### Integration points

Follow how `dat2` is wired:

- `crates/pemulih-gambar-common/src/`: `model.rs` (family id, `ALL`, `from_id`, name), `schema.rs` (layout), `inspect.rs` (metadata and validation).
- `crates/pemulih-gambar-export/src/`: `lib.rs` (detection table), `archs/`, `packers/`.
- `crates/pemulih-gambar-cuda/`: `build.rs` (`KERNEL_FAMILIES`), `src/kernels.rs`, `cuda/kernels/<family>/`.
- `crates/pemulih-gambar-rt/src/kernels/`: `mod.rs` (`open_kernel`, and the Vulkan exclusion until shaders exist) and a new `<family>/` folder.
- `crates/pemulih-gambar-py/src/model_info.rs`, `src/pemulih_gambar/__init__.py` and `_native.pyi`.
- A benchmark script. `scripts/benchmark_dat2.py` already uses the 4× images and the same tiling.
- README table, `docs/export.md`, `docs/quickstart.md` and the changelog.

## Comparing with AJI

Beating AJI is the condition for leaving stage 1, so get its number before optimizing.

- AJI is `output/aji/aji.dll`, run on its CUDA backend from an FP16 ONNX export. `run_libaji_backend` in `scripts/benchmark_dat2.py` has the working setup, including the export with dynamic height and width.
- **Not checked yet:** whether FDAT exports to ONNX and whether AJI runs it. Try this first. If it does not run, record the error and ask the user what to compare against.
- Compare native `fp16` with AJI FP16, and report `mixed` beside it.
- Pass each padded tile as its own image. AJI treats `overlap = 0` as its 128-pixel default ([measurement notes](handoff-dat2.md)).
- Interleave the runs. This laptop GPU drifts between sessions: for DAT2, AJI took 40.3 s on one day and 34.7–36.1 s on another.
- "Better" means a lower total time across repeated runs with PSNR and SSIMULACRA2 no worse than AJI's. Report VRAM too, because AJI used less than native on DAT2.

## Order of work

### Stage 1: 2× FDAT-M (unshuffle)

1. Confirm the workload. Run Torch FP32, TorchInductor FP16, TensorRT-RTX FP16 and AJI.
2. Exporter and `peek_model` support, with sizes read from the checkpoint. Export all three models to check it.
3. CUDA `fp32`, with parity checks at 256×256, at odd sizes, and at sizes that are not multiples of 16.
4. `mixed` and `fp16`, then fusion and tuning on the same workload.
5. Continue when native `fp16` beats AJI. Record the results here.

This model runs its blocks on half-resolution features (128×128 for a 256×256 tile), so the attention and FFN batches are small. Check that kernel launches and fixed costs do not dominate.

### Stage 2: 4× FDAT-M

1. Run the same baselines, including AJI, and the stage 1 build unchanged.
2. Check parity at 256×256 and at sizes that are not multiples of 8.
3. Profile again. A 256×256 tile has four times the tokens here, and the upsampler works at higher resolution, so the hot spots may move.
4. Re-run stage 1 after every change that is kept, so the 2× model does not get slower.

### Stage 3: 4× FDAT-XL

1. Run the baselines and choose a tile size that fits in 4 GB.
2. Instantiate the 6-head, 192-slot kernels and check parity.
3. Profile and retune the width-dependent choices, then re-run both M models.

Vulkan comes after all three, if wanted.
