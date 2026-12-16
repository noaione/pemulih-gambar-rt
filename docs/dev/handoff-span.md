# SPAN handoff

Status: not started (written 2026-12-15). Target: **SPAN-S**, to support IllustrationJaNai. CUDA first.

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

## Suggested implementation

- **Family:** `ModelFamily::SPAN = 10` (or 11 if FDAT lands first), schema 1, FP32 merged weights, architecture fields for channels, blocks and scale. 205 checkpoint tensors become 22 convolutions with their biases.
- **Reuse:**
  - The gate formula is exactly `span_gate` / `span_gate16` in the GateRV3 kernels, and `conv3x3_32_span` fuses it into a convolution. The fused kernel is fixed at 32 channels.
  - The SMoSR fused Tensor Core kernels (`conv_silu_*`, `conv_gate_*`, `conv_tail_*`) have the same shape of work: convolution plus SiLU, convolution plus gate, and convolution plus pixel shuffle. See the [SMoSR handoff](handoff-smosr.md).
- **Plan:** `conv+SiLU` for c1 and c2, `conv+span gate` for c3 (it also reads the block input), and a fused tail. 48 channels is three 16-wide Tensor Core tiles, so no channel padding is needed.
- Get the plain version correct first, then fuse.
- **Vulkan later.** `nhwc.rs` already has fused convolution kernels, and the same merged package will work.

Integration points are listed in the [FDAT handoff](handoff-fdat.md#integration-points); they are the same for both families.

## Order of work

1. Confirm the workload. Run Torch FP32 (merge frozen), TorchInductor FP16 and TensorRT-RTX FP16.
2. Exporter and `peek_model` support. Check the merged weights against Resselt's.
3. CUDA `fp32`, then `mixed` and `fp16`, with parity checks at several tile sizes.
4. Fuse, then benchmark again on the same workload.
