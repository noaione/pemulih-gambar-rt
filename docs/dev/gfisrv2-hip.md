# GFISRv2 HIP migration

Status: GFISRv2 HIP is implemented for the FP16/mixed NHWC half-storage path
on gfx11/gfx12 (WMMA) and gfx10 (scalar fallback), plus an NHWC FP32 reference
path (see `hip-fp32.md`).

## Workload

`scripts/benchmark_architectures.py gfisrv2` preset: checkpoint
`models/4x_wtp_MangaScale_GfisrV2.pth`, the three `samples/mscale` pages, 4×
scale, batch 2, 256×256 tiles, overlap 32. Each page uses 35 tiles (18 batch-2
calls after duplicating the last tile); batch-1 latency is measured with
separate synchronized individual tile calls. Torch ROCm FP32 (TF32 disabled)
was measured once; every HIP repeat used `--timing-only`. Raw PSNR is against
the matching Torch FP32 output before quantization, and SSIMULACRA2 is reported
separately.

The exported package is `output/hip/gfisrv2.ummodel`. Device background before
opening a backend was 57.2 MiB. The final reports below used the default
generic-arch build on RX 9060 XT (it selects the gfx12-generic image);
development and parity probes used `PGRT_HIP_ARCHES=gfx1200`.

## Implementation

- `crates/pemulih-gambar-hip/hip/kernels/gfisrv2/common.hpp`: NHWC pointwise
  and spectral kernels. Canonical expansion layout is gates `0..127` (plain
  80, Fourier 30, 3×3/1×11/11×1 bands 18) and values `128..255` paired by
  channel. The 3×6 spatial bands use a 16×16 shared tile over compact
  `[3][pixels][8]` branch inputs plus silu gates stored in `gated[110..127]`.
  Fourier packing (`pack_rms_fft`) and post-gating (`scale_post_rms_gate`) use
  32-pixel shared tiles and width-8 shuffles for the 60/30-channel RMSNorm with
  the CUDA factors `1/sqrt(60)` and `1/sqrt(30)`. The spectral depthwise 3×3
  takes `[N,H,W/2+1,64]` FP32 or FP16 with zeroed lanes 60..63, using 8×8
  spatial tiles with a 10×10 LDS halo and 9×64 staged weights (256 threads). The mixed
  spectral 1×1 projection is the CUDA-style 128-thread tiled FP32 FMA kernel
  with GELU and pair unpack. Input/residual RMSNorm, tail bias/SiLU/add, and
  pixel-shuffle RGB are fused vectorized kernels; inactive tail threads do not
  touch shared or global memory.
- `crates/pemulih-gambar-hip/hip/kernels/gfisrv2/kernels.hip`: WMMA kernels.
  `gfisrv2_conv3_h_{3,4,6,8}` cover the first/last/tail 3×3 convolutions.
  `gfisrv2_expand3_h` computes paired gate/value output channels in one pass
  and fuses bias, SiLU gating, FP32 planar Fourier extraction, and compact
  branch input/gate packing. `gfisrv2_project3_h` fuses the 128→48 3×3
  projection with bias, SiLU, gamma residual, and the next block's 48-channel
  RMSNorm (or the mixed last-block half copy); the two half-wave lanes for a
  pixel exchange RMSNorm sums with `shfl_xor(...,16)`. Both fused kernels stage
  `w_smem` per filter tap (12 KiB weights per tap) with padded row strides (56
  halves for expand, 136 for project) to avoid shared-memory bank conflicts.
  `gfisrv2_spectral_proj_unpack_f16` is a direct WMMA 64→64 1×1 projection
  fused with bias, GELU, and unpack to the FP32 complex spectrum.
- `crates/pemulih-gambar-hip/hip/kernels/gfisrv2/kernels_gfx10.hip`: scalar
  `amd_mixed_dot` 3×3 convolution and scalar-half spectral projection for gfx10
  and `PGRT_HIP_VARIANT=no-matmul`, sharing the common kernels and the shared
  CUDA tiling kernels. The scalar host path uses the generic convolution to
  `projected`, `gfisrv2_expand_split` to build the same compact buffers, and
  `gfisrv2_residual_rms` after the projection; the WMMA path fuses both
  epilogues.
- `crates/pemulih-gambar-rt/src/kernels/gfisrv2/hip.rs`: validates schema 1,
  `CONFIGURATION`, section sizes and the existing `Network::host()` weight
  layout; rejects FP32 and kernel options. It packs 3×3 weights to half OHWC
  with `block_canon` applied to the expansion output channels and projection
  input columns, keeping biases, RMSNorm parameters, band weights/position
  filters and gamma FP32. The spectral projection weights are half for FP16 and
  FP32 for mixed. Each shape caches one arena, hipFFT R2C/C2R plans (`[H,W]`,
  batch `N*30`) from the dynamic loader, and one graph; two shapes are cached.
  The WMMA arena drops the 256-channel `projected` buffer, writes the first
  convolution into `norm` and runs `input_bias_rms` in place, then reuses
  `gated`/`norm` through the tail. The shared HIP page walker (`hip_page`)
  supports `run_tiled` with the CUDA session's default constraints (alignment 1,
  minimum 1, border 0).

Precision notes: FP16 stores state/initial, feature planes, spectral buffers
and spectral projection weights in half; mixed keeps state/initial and the
Fourier/spectral buffers and projection in FP32 with half feature planes and
spatial convolution weights. Both use FP32 WMMA accumulation (CUDA's default
FP16 accumulation options are not implemented), so FP16 numerics are slightly
different/higher precision than the CUDA FP16-accumulation path.

## Results on RX 9060 XT (gfx1200)

Batch-1 ms/tile is the mean of individually timed synchronized batch-1 tiles;
total and throughput cover all 105 real tiles (54 batch-2 calls). Peak VRAM is
device-wide from AMDGPU sysfs.

| Run | Batch-1 ms/tile | Total s | Input MPx/s | Median image ms | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 95.77 | 7.727 | 0.4717 | 2,575.5 | reference | — | 1,003.8 (946.5) |
| HIP FP16 initial | 43.54 | 3.190 | 1.1426 | 1,065.0 | 62.856 | 86.403 / 85.435 | 586.3 (529.1) |
| HIP mixed initial | 49.17 | 3.632 | 1.0037 | 1,209.5 | 64.766 | 86.550 / 85.542 | 674.4 (617.1) |
| HIP FP16 final | 25.47 | 2.034 | 1.7918 | 677.3 | 63.439 | 86.517 / 85.655 | 492.3 (435.1) |
| HIP FP16 repeat (`--timing-only`) | 25.62 | 2.041 | 1.7856 | 679.3 | — | — | 471.9 (414.6) |
| HIP mixed final | 32.06 | 2.463 | 1.4796 | 822.2 | 65.555 | 86.611 / 85.698 | 580.4 (523.1) |
| HIP mixed repeat (`--timing-only`) | 32.10 | 2.464 | 1.4792 | 821.8 | — | — | 551.9 (494.7) |
| HIP FP16 tiled spectral-dw | **24.57** | **1.962** | **1.8583** | **653.2** | **63.439** | **86.517 / 85.655** | **492.4 (435.2)** |
| HIP mixed tiled spectral-dw | **31.53** | **2.421** | **1.5052** | **808.3** | **65.555** | **86.611 / 85.698** | **580.5 (523.3)** |

Per-page final FP16 raw PSNR / SSIMULACRA2: page-003 `66.991 / 87.201`,
page-004 `62.512 / 86.695`, page-005 `62.231 / 85.655`; mixed: `70.485 / 87.389`,
`65.180 / 86.744`, `63.545 / 85.698`. Final FP16 is 3.76× faster per batch-1 tile
and 3.80× faster at batch-2 throughput than Torch FP32; mixed is 2.99× / 3.14×.
Peak VRAM falls by 512 MiB (FP16) and 423 MiB (mixed). The `gray`/`gray-128`
stress cases score about 6 dB because the model is extremely sensitive to
reduced precision on flat mid-gray input (Torch FP16 on gray measures about
10.8 dB against the same FP32 reference); other stress cases are 55–67 dB.

Reports are under `output/hip/gfisrv2-baseline/gfisrv2/batch-2/{fp32,hip-fp16-initial,hip-mixed-initial,hip-fp16-final,hip-fp16-final-timing,hip-mixed-final,hip-mixed-final-timing}/report.json`.

## Optimization log

The baseline was an unfused global arena: direct global WMMA 3×3 kernels,
separate pointwise gate/extract/Fourier/branch kernels, and separate residual
RMSNorm. Profile timings are summed kernel durations from one warmed 256×256
batch-1 FP16 call (`output/hip/gfisrv2-profile-*`).

| Pass | Change | Result | Decision |
| --- | --- | --- | --- |
| Baseline | Unfused global arena, direct WMMA convs, separate branch/Fourier/project pointwise kernels, scalar gfx10 fallback | FP16/mixed 43.54/49.17 ms/tile, page PSNR 62.86/64.77, VRAM 586/674 MiB; FP16 kernel sum 45.85 ms: conv 23.17, branch 4.74, gate 4.52, extract 2.13, scale-post 2.00, residual 1.56, spectral dw 2.75, FFT 3.36, spectral proj 0.60 | kept as baseline |
| 1 | Fuse expansion epilogue (paired gate/value WMMA, Fourier FP32 extraction, compact branch buffers) and projection epilogue (bias/SiLU/gamma/residual/RMSNorm); add scalar `expand_split` path; read gates in place in scale-post | Kernel sum 45.85 → 36.44 ms; expand fusion replaced conv+gate+extract 20.92 → 15.67 ms, project fusion 9.02 ms; 256-tile parity improved (+1.4/+2.1 dB); probe 54 → 44 ms | kept |
| 2 | Stage per-tap weights in 12 KiB shared panels for expand/project fused convs (unpadded rows) | Expand 15.67 → 10.19 ms, but project regressed 9.02 → 14.50 ms due to 16-way LDS bank conflicts on 128-half rows; total 36.44 → 36.24 ms | expand kept, project layout superseded by pass 3 |
| 3 | Pad shared weight rows to 56 halves (expand) and 136 halves (project) | Project 14.50 → 5.57 ms, expand stays ~10.4 ms; kernel sum 27.89 ms (−23%); probe wall 35.2 ms; parity unchanged | kept |
| 4 | Remove `projected` from the WMMA arena, reuse `norm`/`gated` through first conv and tail, guard inactive elementwise threads | Peak VRAM 586 → 492 MiB FP16 and 674 → 580 MiB mixed; fixed an inactive-thread race that corrupted shapes with >4096 pixels not divisible by 32 (e.g. 63×66, 8×513, 65×79) | kept |
| 5 | 8×8 LDS-tiled 60-channel spectral 3×3 depthwise + bias + residual (10×10 half/float halo, 256 threads, 16 channel registers/thread, `__launch_bounds__(256)`) | FP16 25.47 → **24.57 ms/tile** (-3.6%), mixed 32.06 → **31.53 ms/tile** (-1.7%); PSNR/SSIM2 bit-identical (63.439/86.517, 65.555/86.611); VRAM unchanged; stress set unchanged. Rejected variants: 16×16/4-row FP16 tile (44 KiB LDS, 64 accum registers) regressed to 27.2–28.0 ms; LDS-staged spectral projection regressed FP16 25.47 → 25.84 ms; 8×8 2D-halo expand/project kernels (40–53 KiB LDS, 1 block/CU) regressed to 38.9 ms. `output/hip/gfisrv2-baseline/gfisrv2/batch-2/hip-{fp16,mixed}-p1-dw8/` | kept (8×8 depthwise) |

Ignored/reverted: unpadded shared weight rows for the projection kernel
(pass 2 regression above); no other tuning pass was reverted. Further candidates
are shared-tiled spectral depthwise and branch depthwise kernels, aliasing the
remaining arena buffers, and fusing spectral pack/post gates.

## Verification

- WMMA parity against Torch ROCm FP32 (TF32 disabled), mixed / FP16 dB:
  - 16×16: 62.08 / 57.17; 5×9: 61.29 / 59.71; 45×83: 60.27 / 56.20;
    65×79: 59.78 / 55.62; 63×66: 60.25 / 55.52; 8×513: 61.41 / 57.18;
    256×256: 59.42 / 55.17; batch-2 34×50: 60.38 / 55.93.
- Scalar `PGRT_HIP_VARIANT=no-matmul` parity vs Torch FP32 (final guards):
  16×16 59.14 / 56.56; 63×66 58.25 / 55.11; 8×513 59.92 / 56.45;
  65×79 58.05 / 55.19; batch-2 34×50 58.51 / 55.08.
- Shared HIP page walker: random 73×91 page with fixed (tile 32, overlap 8,
  batch 2), even (64/16), fewest-even (48/0), variable (40/12), centered/linear
  feathering, black/white background and float32/uint8 outputs returned finite
  292×364 outputs in both precisions; a 64×64 fixed page matched direct `run`
  output bit for bit in float32 (`output/hip/gfisrv2-page-exact.log`).
- Stress set passes all finite cases (65×79 55.54/60.26 dB, 128×160 54.75/58.71,
  distinct batch 54.98/59.16; flat gray is model-sensitive as noted above).
- `cargo fmt --all`, `ruff format scripts src`, `ruff check scripts src`,
  `pyrefly check`, and the default-arch `cargo check --release -p
  pemulih-gambar-rt --features hip` (gfx11-generic, gfx12-generic,
  gfx10-1-generic, gfx10-3-generic) passed.

## Gotchas

- Expansion canonicalization (`block_canon`) maps source channel `k` to
  destination `canon[k]` for gates and `128 + canon[k]` for values; projection
  input columns use `canon[i]`. The compact branch layout is `[3][pixels][8]`
  half values with bias already applied, and gates in `gated[110..127]` are
  already silu-activated.
- `fft_buf` aliases the FP32 planar R2C input/C2R output with `freq_a` at
  offset 0 and `freq_b` at the rounded frequency-buffer offset. Keep the
  r2c → pack → spectral dw → project → c2r → scale-post order; spectral dw
  writes zeros to lanes 60..63 so unused half lanes cannot poison the zero
  weights in the FP16 WMMA projection.
- `fft_scale = 1/sqrt(H*W)` is applied both before the spectral pre-norm and
  after C2R, matching Torch's `norm="ortho"` rfft2/irfft2. The dynamic hipFFT
  loader matches Torch ROCm rfft2/irfft2 exactly on the tested shapes and
  ignores imaginary DC/Nyquist parts (no cuFFT packed-inverse emulation was
  needed on ROCm).
- Shared weight staging must participate in barriers from all warps; inactive
  warps in the tail block run the loop with zero inputs instead of returning.
  Row strides must be padded (56/136 halves) or WMMA LDS loads serialize on
  16-way bank conflicts.
- Elementwise RMSNorm kernels must guard state/initial writes by active pixel;
  using a clamped `pixel 0` for inactive tail threads raced with block 0 when
  grids had multiple waves and corrupted shapes with >4096 pixels not divisible
  by 32.
- Scalar and WMMA launches differ for conv/spectral projection
  (`gfisrv2_conv3` + `expand_split`/`residual_rms` vs fused WMMA kernels);
  host selects using `module.no_matmul()`.
- The arena is still unfused for activations (peak ~492/580 MiB vs CUDA
  native ~106/118 MiB steady page memory); aliasing dead buffers and reducing
  per-plan scratch is the main remaining VRAM opportunity.

## Reproduce

```bash
export PATH=/root/dev/rocm-sdk/bin:$PATH
export VIRTUAL_ENV=/root/dev/rocm-sdk
export ROCM_PATH=/root/dev/rocm-sdk/lib/python3.14/site-packages/_rocm_sdk_devel
export HIPCXX=/root/dev/rocm-sdk/bin/hipcc
export LD_LIBRARY_PATH=$ROCM_PATH/lib
export PGRT_SKIP_NVRTC=1
export PYTHONPATH=$PWD/src:$PWD/scripts
# Dev build: export PGRT_HIP_ARCHES=gfx1200; final validation leaves it unset.
cargo build --release -p pemulih-gambar-cli --features hip
target/release/pemulih-gambar-cli export models/4x_wtp_MangaScale_GfisrV2.pth \
  -o output/hip/gfisrv2.ummodel --kernel gfisrv2
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py gfisrv2 fp32 \
  --output output/hip/gfisrv2-baseline
python scripts/benchmark_architectures.py gfisrv2 hip-fp16 \
  --native-model output/hip/gfisrv2.ummodel \
  --output output/hip/gfisrv2-baseline --tag final
python scripts/benchmark_architectures.py gfisrv2 hip-fp16 \
  --native-model output/hip/gfisrv2.ummodel \
  --output output/hip/gfisrv2-baseline --tag final-timing --timing-only
# Repeat the last two commands with hip-mixed / tag final-timing.
```

## Pass 4 completion update (shared arena/FFT, lazy staging, dead kernels)

- Session shares arena + FFT workspace across cached shapes and lazy pinned
  staging; two-shape prepare `(1,3,256,256)` then `(1,3,128,256)` measured VRAM
  after second shape 318.59 -> 290.51 MiB (-28.1 MiB).
- Removed unreachable `gfisrv2_conv3_h_4/8` instantiations (CHANNELS=48 uses
  tile 3); shared tiling/FP32 modules; smoke/tiled raw+uint8 finite and direct
  output bit-identical old vs new.
