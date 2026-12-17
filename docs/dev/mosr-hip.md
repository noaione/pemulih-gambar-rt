# MoSR HIP migration

Status: MoSR HIP is implemented for the FP16/mixed NHWC non-fused path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), supporting GPS and DySample
upsamplers (`mosr`, `mosr-l`, `mosr-t` packages), plus an NHWC FP32 reference
path (see `hip-fp32.md`).

## Workload

From [the MoSR handoff](handoff-mosr.md) and
`scripts/benchmark_architectures.py mosr`: checkpoint
`models/4x_umzi_digital_art_mosr_v2.pth`, four 900x1350 images in
`samples/4x-test`, batch 1, tile 512, overlap 0, replicate edge padding. Torch
ROCm FP32 was measured once; the repeat run used `--timing-only`.

## Implementation

- `hip/kernels/mosr/kernels.hip`: generic WMMA convolution for runtime 3x3/1x1
  filters, arbitrary `cin`/`cout` multiples of 8, 32x16 blocks/512 threads
  (two x tiles per wave), LDS halo + double-buffered weight panels prefetched
  into registers. Large output channel counts (fc1 192, GPS up 384) are split
  into <=64-channel launches with weight/output offsets.
- `hip/kernels/mosr/kernels_gfx10.hip`: scalar `amd_mixed_dot` fallback.
- `hip/kernels/mosr/common.hpp`: pack RGB to 8 NHWC lanes; fused bias+LayerNorm
  and Mish-residual+LayerNorm warp kernels; plain gate (vec8/generic);
  coalesced depthwise gate kernels (`dw_gate_k7_group32`: 32-channel blocks,
  16x8 tiles, transposed FP32 weights in LDS; `dw_gate_k17_group16`: 16-channel
  blocks, 16x16 tiles, half input+bias and half transposed weights in LDS) plus
  generic depthwise fallback; Mish inplace/add bias; body/shortcut combine; GPS
  shuffle; DySample; NCHW unpack.
- `rt/mosr/hip.rs`: reuses `Network::build` source/destination descriptors and
  `pack_half_weights` (fused_gate=false, fold_gps=false), mirrors the CUDA arena
  aliasing (state/norm/projected/gated/rgb; tail upsample or DySample region
  reuses the body scratch), captures the non-fused forward in one HIP graph, and
  supports shared HIP page tiling.

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB.

| MoSR (`mosr` v2) | Batch-1 ms/tile | Total s | MPx/s | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 551.08 | 13.226 | 0.367 | reference | — | 1,771.1 (1,713.9) |
| HIP FP16 baseline | 171.03 | 4.105 | 1.184 | 67.735 | 87.331 / 86.122 | 501.7 (444.5) |
| HIP FP16 opt | **120.44** | **2.891** | **1.681** | 67.735 | 87.331 / 86.122 | 505.9 (448.7) |

All three checkpoints were benchmarked after the depthwise/conv pass
(`--tag opt`):

| Checkpoint | HIP baseline ms/tile | HIP opt ms/tile | Total s (opt) | MPx/s (opt) | PSNR (opt) | SSIM2 mean/min (opt) | Peak VRAM MiB (opt) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `mosr` (4x, k7) | 171.03 | **120.44** | 2.891 | 1.681 | 67.735 | 87.331 / 86.122 | 505.9 |
| `mosr-l` (4x, k17) | 220.22 | **158.73** | 3.810 | 1.276 | 66.842 | 86.940 / 85.858 | 507.9 |
| `mosr-t` (2x, DySample) | 28.60 | **25.52** | 0.613 | 7.934 | 68.731 | 89.716 / 89.153 | 411.8 |

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First WMMA version (non-fused) | 342 ms/tile on 512x512; non-finite initially due bias_norm grid bug (`pixels` vs `pixels*32`), fixed | kept |
| `dw_gate_nhwc_8ch`: remove unrolled pointer table / disable loop unrolling | VGPR 192 + 924 B scratch spill -> no spill; 256-tile GPU profile dropped 73.6 ms -> 29 ms wall and 512 tile 342 -> 170 ms | kept |
| Coalesced depthwise gate kernels | `k7` 32-channel/16x8 tiles with transposed FP32 weights in LDS: 3.67 -> 1.53 ms/call; `k17` 16-channel/16x16 tiles with half input+bias and half transposed weights in LDS: 5.86 -> ~2.96 ms/call (microbench); removes sparse 16-byte-strided global traffic; `mosr` 171 -> 120 ms, `mosr-l` 220 -> 159 ms | kept |
| 32x16 wide conv tile + register-prefetched double-buffered weights | 5-14% faster on cin 96/128 conv shapes; `mosr-t` 28.6 -> 25.5 ms | kept |
| Fused-gate cuDNN/TC path, fold_gps option | not ported; generic non-fused path is already 2.4-3.2x Torch FP32 and works for all three checkpoints | deferred |

Profile detail (`output/hip/mosr-l-profile-512/`, `output/hip/mosr-profile-512/`):
before this pass, `mosr` was dominated by `dw_gate_nhwc_8ch_k7` (88.4 ms
of 166 ms) and `mosr-l` by `dw_gate_nhwc_8ch_k17` (140.1 ms of 220 ms), because
each block touched 8 channels of NHWC rows with 192-384 B pixel strides
(sparse 16-byte global transactions). Coalescing groups of channel chunks into
one block cuts the sparse transaction count, while transposed LDS weights keep
the convolution compute efficient. `mosr_conv_4` remains ~54 ms across 110
launches, and the pointwise kernels are near memory bandwidth.

## Verification

- Small-input parity vs Torch FP32: `mosr` 61.88 dB fp16 / 61.97 dB mixed,
  `mosr-t` 71.12 dB, `mosr-l` 52.28 dB; scalar no-matmul fallback 60.69 dB
  before the depthwise pass. After the depthwise pass, scalar no-matmul parity
  vs the WMMA build on 16x24 inputs: `mosr` 59.96/60.04 dB, `mosr-l`
  51.97/51.99 dB, `mosr-t` 73.96/74.18 dB (fp16/mixed), all finite.
- Benchmark stress set all finite (63.1–78.9 dB on stress inputs, 66–70 dB on
  page crops; page pooled PSNR 67.735 dB, SSIMULACRA2 87.331 / 86.122).
- Shared page walker stress (`fixed`/`variable`/`even`/`fewest-even` x
  overlap 0/19 x centered/linear) returned finite pages and DySample smoke test
  passed (`output/hip/mosr-verify.log`).

## Reproduce

```bash
target/release/pemulih-gambar-cli export models/4x_umzi_digital_art_mosr_v2.pth \
  -o output/hip/mosr.ummodel --kernel mosr
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py mosr fp32 --output output/hip/mosr-baseline
python scripts/benchmark_architectures.py mosr hip-fp16 --native-model output/hip/mosr.ummodel \
  --output output/hip/mosr-baseline --tag wmma
python scripts/benchmark_architectures.py mosr hip-fp16 --native-model output/hip/mosr.ummodel \
  --output output/hip/mosr-baseline --tag final --timing-only
```
