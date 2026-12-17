# GateRV2 HIP migration

Status: GateRV2 HIP is implemented for the FP16/mixed NHWC path on gfx11/gfx12
(WMMA) and gfx10 (scalar fallback), including FP32 linear attention, plus an
NHWC FP32 reference path (see `hip-fp32.md`). Validated
and benchmarked against the official
`1x_umzi_dehalftone_gater2_v1_smooth.safetensors` checkpoint (SHA-256
`4330419414db1b5d16d58a682dde8e9378cb912e98f357c891b7a7183ec106e1`), which
was restored after the earlier truncated copy.

## Workload

From [the GateRV2 handoff](handoff-gaterv2.md) and
`scripts/benchmark_architectures.py gaterv2`: 32 base channels, 4 levels,
12 latent attention blocks, 2 pages in `samples/halftone` (630 tiles total),
batch 16, tile 128, overlap 0, replicate edge padding. Batch-1 latency is
measured separately for every real tile. Torch ROCm FP32 was measured once;
the HIP repeats used `--timing-only`.

## Implementation

- `hip/kernels/gaterv2/common.hpp`: port of the CUDA native pointwise kernels:
  input/output 3x3 RGB conversion with reflection padding/crop, fused pixel
  RMSNorm/Mish/unshuffle/scaled modes, `local_gate` + `local_gate32_128` with
  partial pooling sums, `pool_project`, `inception_gate` /
  `inception_gate_aligned` / `inception_gate32_128`, FP32 `attention_prepare` /
  `attention_reduce` / `attention_gate`, and `shuffle_concat`. Wave shuffles use
  `__shfl_xor` on wave32; Mish uses accurate `expf` matching the CUDA
  no-fast-math build.
- `hip/kernels/gaterv2/kernels.hip`: WMMA 1x1 projection kernels
  (`gaterv2_proj_lds_h/f32_1..8`) and 3x3 convolution kernels
  (`gaterv2_conv3_lds_h_1..8`). Both use 128-thread blocks (4 waves, 64 pixels
  per block), a 64-channel shared-memory weight panel reused across the four
  waves, FP32 bias addition, and exact output-tile selection (8/6/4/2/1 tiles
  dividing `cout/16`). Linear attention projection output (`qkv`) is FP32;
  all other outputs are FP16.
- `hip/kernels/gaterv2/kernels_gfx10.hip`: scalar `amd_mixed_dot` projection /
  3x3 convolution fallback with FP32 bias and optional FP32 output, used by
  gfx10 images and `PGRT_HIP_VARIANT=no-matmul`.
- `rt/gaterv2/hip_weights.rs`: CPU weight preparation matching the CUDA weight
  transforms (encoder/decoder KRSC/OHWI filters, local-gate packing, decoder
  pixel-shuffle output permutation) and separate 256-byte-aligned FP32 and
  FP16 device buffers. FP16 copies are limited to projection/convolution
  weights; all biases, norms, depthwise/local/pool filters and attention QKV
  bias stay FP32 (avoids CUDA's half-rounded projection biases).
- `rt/gaterv2/hip.rs`: mirrors the CUDA arena aliasing (`skips`, latent,
  QKV/attention, `projected`, shared `norm`/`gated` for base != 48,
  `local_part`, `multiplier`), captures the full encoder/latent/decoder graph
  in one `GraphExec`, and supports the shared HIP page walker. Alignment 16
  and minimum 9 match the reflection-padding constraints.

## Results on RX 9060 XT (gfx1200, official checkpoint)

Device-wide VRAM; background before setup was 57.2 MiB. Batch-16 page time is
the sum of synchronized page calls; batch-1 ms/tile is the average of the 630
separately timed, synchronized tile calls in the workload.

| Run | Batch-1 ms/tile | Total batch s | Input MPx/s | Median image ms | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 30.10 | 4.4128 | 2.093 | 2,206.4 | reference | — | 1,237.2 (1,180.0) |
| HIP FP16 final | 3.38 | 0.8182 | 11.285 | 409.1 | 75.03 | 90.44 / 90.13 | 483.8 (426.6) |
| HIP FP16 repeat (`--timing-only`) | 3.38 | 0.8092 | 11.411 | 408.5 | — | — | 481.7 (424.5) |
| HIP mixed final | 3.37 | 0.8468 | 10.904 | 423.5 | 78.15 | 90.56 / 90.20 | 487.8 (430.6) |
| HIP mixed repeat (`--timing-only`) | 3.37 | 0.8388 | 11.008 | 419.4 | — | — | 485.7 (428.5) |

Per-image results (FP16 final): page 085 PSNR 74.75 dB / SSIM2 90.74; page 086
PSNR 75.33 dB / SSIM2 90.13. Mixed final: page 085 77.77 / 90.92, page 086
78.57 / 90.20. Final HIP is about 8.9x faster per batch-1 tile than Torch
FP32 and uses 753 MiB less peak device memory (FP16). All 12 stress inputs
were finite (raw PSNR 40.63-84.58 dB FP16, 40.65-87.36 dB mixed).

Reports: `output/hip/gaterv2-baseline/gaterv2/batch-16/{fp32,hip-fp16-final,hip-fp16-final-timing,hip-mixed-final,hip-mixed-final-timing}/report.json`.
The earlier synthetic-checkpoint reports are preserved under
`output/hip/gaterv2-baseline-synthetic/`.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First WMMA version: direct weight loads in projections/3x3 conv, ported CUDA pointwise kernels | Synthetic probe: batch-16 22.84 ms/call, batch-1 5.34 ms/tile | kept as baseline |
| Shared-memory 64-channel weight panels for projections (`gaterv2_proj_lds_*`) reused by 4 waves/block | Batch-16 22.84 -> 20.42 ms/call (-10.6%), batch-1 5.34 -> 4.15 ms/tile (-22%) | kept |
| Shared-memory 64-channel weight panels for 3x3 convs (`gaterv2_conv3_lds_*`), looping taps with barriers | Batch-16 20.42 -> 19.71 ms/call (-3.5%), batch-1 4.15 -> 3.75 ms/tile (-9.6%) | kept |
| Accurate CUDA-pointwise port vs faster Mish | kept `expf`/FP32 attention for parity; no faster-Mish experiment | deferred |
| Pass 1.10 candidates: branch-homogeneous `inception_gate32_128` blocks and warp-reduced `attention_gate` | `attention_gate_warp` reduced Q*key_sum once per warp: batch 0.809 → 0.825 s, tile 3.38 → 3.43 ms (shuffle latency outweighed saved FMAs). Splitting inception gate into vector-homogeneous blocks removed warp divergence but broke coalesced loads: batch16 regressed 0.818 → 0.97 s; both reverted, official 3.38/3.37 ms behavior preserved | rejected (reverted) |

No kernel optimization pass was reverted during GateRV2; the initial direct
projection/conv kernels remain in `kernels.hip` only as the template baseline
(the active dispatch uses the LDS variants).

## Verification

- Synthetic checkpoint parity vs Torch FP32:
  - `16x16` FP16 75.62 dB / mixed 114.60 dB.
  - `65x79` FP16 75.98 dB / mixed 113.13 dB.
  - `128x160` (tokens > 64, attention chunk reduce path) FP16 76.05 dB /
    mixed 113.15 dB.
  - `2x16x16` FP16 76.05 dB / mixed 114.14 dB.
- Synthetic scalar `PGRT_HIP_VARIANT=no-matmul`: 16x16 75.62 / 114.48 dB;
  65x79 75.99 / 113.06 dB.
- Benchmark stress set all finite (raw PSNR 76.18-113.36 dB on stress inputs,
  75.69-76.54 dB on page crops); pooled page PSNR 75.634 dB, SSIMULACRA2
  91.182 / 90.534.
- Shared page walker stress: 16 layout/overlap combinations returned finite
  output for a 101x123 page.
- Default-arch build (`gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`,
  `gfx10-3-generic`) passed; formatting/ruff/pyrefly passed.

## Reproduce (once the full official checkpoint is restored)

```bash
target/release/pemulih-gambar-cli export \
  models/1x_umzi_dehalftone_gater2_v1_smooth.safetensors \
  -o output/hip/gaterv2.ummodel --kernel gaterv2
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py gaterv2 fp32 --output output/hip/gaterv2-baseline
python scripts/benchmark_architectures.py gaterv2 hip-fp16 \
  --native-model output/hip/gaterv2.ummodel --output output/hip/gaterv2-baseline --tag final
python scripts/benchmark_architectures.py gaterv2 hip-fp16 \
  --native-model output/hip/gaterv2.ummodel --output output/hip/gaterv2-baseline \
  --tag final-timing --timing-only
```

Reports under `output/hip/gaterv2-baseline/gaterv2/batch-16/` are from the official checkpoint; synthetic-checkpoint reports are in `output/hip/gaterv2-baseline-synthetic/`.

## Pass 4 completion update (dead kernel purge, lazy staging)

- Removed 24 dead non-LDS WMMA kernels/helpers, unreachable `_lds_` tiles 5/7,
  and unused `weights_to_half`; shared tiling/FP32 modules and lazy pinned
  staging apply. Direct fp16 output finite and bit-identical old vs new.
