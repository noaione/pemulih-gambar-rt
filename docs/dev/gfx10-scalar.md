# gfx10 no-matmul scalar fallback vs Vulkan (overall #5)

Status: complete on the scalar fallback path. Measured on the RX 9060 XT
(gfx1200) by building the gfx10 scalar sources for the host GPU with
`PGRT_HIP_VARIANT=no-matmul` (no gfx10-only machine was available). The same
sources are what `build.rs` selects for `gfx10-*` targets. Vulkan comparison
values are the saved `vk-nocm-acc16` and `vk-nocm-acc32` reports from
[hip-vs-vulkan.md](hip-vs-vulkan.md).

## Results (batch-1 ms/tile; lower is better)

| Model | Scalar HIP ms/tile | vk-nocm-acc16 | vk-nocm-acc32 | Beats acc32 (required) | Beats acc16 (beta) |
| --- | ---: | ---: | ---: | :---: | :---: |
| GateRV3 original | **5.66** | 6.25 | 6.51 | yes | yes |
| GateRV3 IDC | **3.34** | 3.68 | 3.69 | yes | yes |
| GateRV2 | **4.53** | 5.61 | 5.67 | yes | yes |
| MoESR | **137.75** | 155.34 | 162.94 | yes | yes |
| MoSR | **232.81** | 237.53 | 248.65 | yes | yes |
| MoSR-L | **270.49** | 260.25 | 272.95 | yes | no (10.2 ms gap) |
| MoSR-T | **46.55** | 57.51 | 58.62 | yes | yes |
| SMoSR | **9.63** | 12.00 | 11.33 | yes | yes |
| FiGSR | **33.48** | 37.63 | 35.94 | yes | yes |
| GFISRv2 | **64.07** | 65.57 | 68.19 | yes | yes |

"acc32" is `cooperative_matrix=0, fp16_accumulation=0` (the "no coop + no fp16
accum" target); "acc16" is `cooperative_matrix=0, fp16_accumulation=1`.
Required target is met on all 10 rows; beta target is met on 9/10 (only
MoSR-L is 10.2 ms over; its Scalar conv/depthwise profile is recorded in
`docs/dev/mosr-hip.md`).

Scalar full-run quality vs Torch FP32 (batch/tile matching each family):

| Model | PSNR dB | SSIM2 mean / min | Peak MiB |
| --- | ---: | --- | ---: |
| MoESR | 67.29 | 87.24 / 87.14 | 632.2 |
| MoSR | 67.73 | 87.34 / 86.20 | 511.5 |
| MoSR-L | 66.84 | 86.98 / 85.93 | 513.5 |
| MoSR-T | 68.73 | 89.71 / 88.87 | 417.3 |
| GFISRv2 | 62.84 | 86.50 / 85.52 | 598.3 |
| FiGSR | 65.73 | 88.43 / 87.39 | 360.0 |

Reports are under `output/hip/<family>-baseline/<family>/batch-*/hip-fp16-nomm-final/`
(and `output/hip/vulkan-compare/gaterv3-*/hip/` for GateRV3 scalar runs,
`hip-fp16-nomm` for GateRV2/SMoSR timing-only runs).

## Kept changes

- Shared `pgrt_non_matmul::convolve_halo` (32-channel output blocks, 16x8
  tiles, halo in LDS, double-buffered bank-swizzled weight panels prefetched
  into registers, unrolled K) and `convolve_halo_w64` (64-channel output
  blocks, two weight prefetch slots) and `convolve_halo_n16` (16-channel blocks
  for non-32-divisible channel counts). Replaces the old linear-pixel tile
  kernels in MoSR, MoESR, GFISRv2 and FiGSR 1x1/3x3 scalar paths; host grids
  changed to `[ceil(w/16)*ceil(h/8), ceil(cout/32|64|16), batch]` with 256
  threads.
  - MoSR 302.9 -> 232.81 ms/tile, MoSR-L 340.6 -> 270.49, MoESR 182.1 ->
    137.75, GFISRv2 81.5 -> 64.07; MoSR-T 56.3 -> 46.55.
- MoSR depthwise gate scalar improvements (shared with WMMA): k7 32-channel
  16x8 tiles with transposed FP32 LDS weights, k17 16-channel 16x16 tiles with
  half input+bias and half transposed weights (bit-tested vs previous output).
- FiGSR scalar path:
  - `figsr_conv_h` uses `convolve_halo`; expand (cin32 cout160) is split into
    two `figsr_conv_h_w64` chunks plus one 32-channel `figsr_conv_h_off` chunk.
  - Large spatial filters (13x13, 1x17, 17x1; cin8 cout8) use
    `figsr_conv_spatial` with the halo in LDS and weights streamed from the
    read-only cache.
  - `figsr_conv_spatial_fused` fuses split_spatial + spatial convolution +
    gate_spatial for the scalar path, removing 72+72 launches per tile and the
    intermediate spectral/fourier traffic; output verified bit-identical to
    the prior scalar path on fp16 and mixed inputs.
  - `depthwise_fpe` vectorized to 16 channels per thread (bit-exact), plus
    per-pixel vector forms for `gate_identity`, `gate_spatial` (4 channels),
    and `extract_fourier_half` (all verified bit-identical).
  - FiGSR 69.2 -> 33.48 ms/tile (required target 35.94; beta target 37.63).

## Reverted / ignored

- Vectorized `inverse_norm` (thread-per-pixel): no consistent speedup and
  changed mixed-precision half rounding by up to one ULP; reverted to the
  original warp reduction.
- FiGSR spatial tile variants (16x16, 32x16 shared weights, 32x32/64x16 block
  configs): all-weights-in-LDS footprint reduced occupancy; the best is 32x16
  with global read-only-cache weights.
- Using 16-channel blocks for FiGSR expand's 32-channel remainder was slower
  than the 32-channel halo kernel (39.8 vs 36.1 ms/tile).
- `convolve_halo` all-9-taps staging at once and 16x16/512-thread variants:
  slower due to LDS occupancy and barrier costs.

## Verification

- Default-arch build check (`gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`,
  `gfx10-3-generic`), `cargo fmt --all`, `ruff format/check`, `pyrefly check`
  passed.
- Scalar small-input parity vs Torch FP32 / previous scalar path: MoSR 60.0 dB,
  MoSR-L 52.0 dB, MoSR-T 74.0 dB (fp16/mixed vs WMMA); MoESR/GFISRv2 earlier
  parity preserved; FiGSR bit-identical; GateRV3/GateRV2/SMoSR scalar parity
  validated previously.
- WMMA build re-checked after shared FiGSR pointwise changes: FiGSR fp16/mixed
  finite, 23.22 ms/tile (vs 23.92 baseline).

## Reproduce

```bash
export PGRT_HIP_VARIANT=no-matmul PGRT_HIP_ARCHES=gfx1200
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py figsr hip-fp16 \
  --native-model output/hip/figsr.ummodel \
  --output output/hip/figsr-baseline --tag nomm-final
```
