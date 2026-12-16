# MoSR HIP migration

Status: MoSR HIP is implemented for the FP16/mixed NHWC non-fused path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), supporting GPS and DySample
upsamplers (`mosr`, `mosr-l`, `mosr-t` packages). The FP32 NCHW-cuDNN path is
still CUDA-only.

## Workload

From [the MoSR handoff](handoff-mosr.md) and
`scripts/benchmark_architectures.py mosr`: checkpoint
`models/4x_umzi_digital_art_mosr_v2.pth`, four 900x1350 images in
`samples/4x-test`, batch 1, tile 512, overlap 0, replicate edge padding. Torch
ROCm FP32 was measured once; the repeat run used `--timing-only`.

## Implementation

- `hip/kernels/mosr/kernels.hip`: generic WMMA convolution for runtime 3x3/1x1
  filters, arbitrary `cin`/`cout` multiples of 8, 16x16 blocks/512 threads,
  LDS halo + weight panels. Large output channel counts (fc1 192, GPS up 384)
  are split into <=64-channel launches with weight/output offsets.
- `hip/kernels/mosr/kernels_gfx10.hip`: scalar `amd_mixed_dot` fallback.
- `hip/kernels/mosr/common.hpp`: pack RGB to 8 NHWC lanes; fused bias+LayerNorm
  and Mish-residual+LayerNorm warp kernels; plain gate (vec8/generic); 8-channel
  tiled depthwise gate (k7/k17) + generic depthwise fallback; Mish inplace/add
  bias; body/shortcut combine; GPS shuffle; DySample; NCHW unpack.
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
| HIP FP16 full run | 171.36 | 4.113 | 1.182 | 67.735 | 87.331 / 86.122 | 505.9 (448.7) |
| HIP FP16 repeat (`--timing-only`) | 171.03 | 4.105 | 1.184 | — | — | 501.7 (444.5) |

Other checkpoints were validated for parity on small synthetic inputs:
`mosr-t` (2x, DySample) 71.1 dB and `mosr-l` (4x, k=17 depthwise) 52.3 dB
against Torch FP32.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First WMMA version (non-fused) | 342 ms/tile on 512x512; non-finite initially due bias_norm grid bug (`pixels` vs `pixels*32`), fixed | kept |
| `dw_gate_nhwc_8ch`: remove unrolled pointer table / disable loop unrolling | VGPR 192 + 924 B scratch spill -> no spill; 256-tile GPU profile dropped 73.6 ms -> 29 ms wall and 512 tile 342 -> 170 ms | kept |
| Fused-gate cuDNN/TC path, fold_gps option | not ported; generic non-fused path is already 3.2x Torch FP32 and works for all three checkpoints | deferred |

Before the depthwise fix, `rocprofv3` on a 256x256 tile (`output/hip/mosr-profile/`)
showed `dw_gate_nhwc_8ch_k7` at 2.27 ms/call x24 = 54.6 ms of 73.6 ms total GPU
time, with 192 VGPRs and 924 B scratch; the non-fused conv launches took 13.7 ms
(`mosr_conv_4` 124.6 us avg). The unroll change was the major win.

## Verification

- Small-input parity vs Torch FP32: `mosr` 61.88 dB fp16 / 61.97 dB mixed,
  `mosr-t` 71.12 dB, `mosr-l` 52.28 dB; scalar no-matmul fallback 60.69 dB.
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
