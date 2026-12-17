# FiGSR HIP migration

Status: FiGSR HIP is implemented for the FP16/mixed half-storage NHWC path on
gfx11/gfx12 (WMMA) and gfx10 (scalar fallback). It uses FP32 linear/FFT,
spectral, depthwise, attention and pointwise math between half feature planes
(`fp16` adds half rounding at the CUDA FP16 boundaries; `mixed` keeps FP32
pointwise math). An NHWC FP32 reference path is also implemented (see
`hip-fp32.md`).

## Workload

From [the FiGSR handoff](handoff-figsr.md) and
`scripts/benchmark_architectures.py figsr`: checkpoint
`models/2x_enhancr_da_figsr.safetensors`, three images in `samples/2x-test`,
batch 1, tile 256, overlap 0, scale 2. Torch ROCm FP32 was measured once; HIP
repeats used `--timing-only`.

## Implementation

- `crates/pemulih-gambar-hip/src/fft.rs`: dynamic hipFFT loader (`PGRT_HIPFFT_LIBRARY`,
  then `ROCM_PATH`/`HIP_PATH`/`ROCM_HOME` lib dirs, then `libhipfft.so.0/.so`)
  with R2C/C2R plan creation, work-area/stream binding, execution, and
  destruction. FiGSR graph capture includes the hipFFT exec calls and replays
  them successfully.
- `hip/kernels/figsr/common.hpp`: port of the CUDA half-storage pointwise and
  spectral kernels (`pack_rgb`, `bias_residual`, RMS/residual norm with
  FP32 stats, `copy_channels`, half-layout `extract_fourier_half`,
  `split_spatial`, `gate_spatial`, `spectrum_norm`, `spectrum_gelu`,
  `inverse_norm`, `gate_identity`, `shuffle_rgb`) plus 16-channel 3×3
  `depthwise_fpe`. Sub-warp RMSNorm uses width 8/16/32 `__shfl_xor`; all lanes
  participate in reductions even on tail pixels.
- `hip/kernels/figsr/kernels.hip`:
  - `figsr_conv3_lds_h_1..8`: 16×16 spatial tile, 512 threads, 64-channel
    shared weight panel reused by 16 waves; 3×3 dense convs with `cin` multiple
    of 16.
  - `figsr_proj_lds_h_1..8`: 1×1 projections with the same 4-wave shared
    panel.
  - `figsr_conv_direct_h_1..8`: runtime `kh`/`kw` direct WMMA fallback (head
    8→32, or non-16 `cin`).
  - `figsr_conv8_halo_h`: shared-memory input halo for the 8→8 spatial branches
    (13×13, 1×17, 17×1), 16×64 tile with 512 threads and four row accumulators
    per wave.
  - `figsr_conv8_fused_h`: fuses split-spatial bias+rounding, two-tap K=16 packed
    WMMA convolution (two 8-channel taps per MMA, halving WMMA instructions), the
    filter bias, and the expanded-bias sigmoid gate into one launch for all three
    spatial branches, eliminating six intermediate launches per block and the
    `spectral`/`fourier_buf` spatial round-trip.
- `hip/kernels/figsr/kernels_gfx10.hip`: scalar `amd_mixed_dot` dense
  convolution (`figsr_conv_h`, runtime `kh/kw/cin/cout`) for gfx10 and
  `PGRT_HIP_VARIANT=no-matmul`; shared pointwise kernels and `depthwise_fpe`
  are reused.
- `rt/figsr/hip.rs`: validates the fixed 11-word configuration, converts filters
  to FP16 with the existing `Network::new(2)` layout while keeping non-filter
  parameters FP32, packs the 10 activation buffers into one per-plan arena,
  mirrors the CUDA Triton/FFT launch sequence, and captures one graph per
  shape. Shared HIP page tiling is supported (alignment 2, minimum 6, border 8).

## Results on RX 9060 XT (gfx1200)

Device-wide VRAM; background before setup was 57.2 MiB.

| Run | Batch-1 ms/tile | Total s | Input MPx/s | Median image ms | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 | 56.88 | 13.764 | 0.997 | 4,384.3 | reference | — | 638.9 (581.6) |
| HIP FP16 initial | 30.58 | 7.401 | 1.854 | 2,362.8 | 65.704 | 88.394 / 87.371 | 360.1 (302.9) |
| HIP FP16 final | 23.92 | 5.789 | 2.371 | 1,842.7 | 65.704 | 88.394 / 87.371 | 360.1 (302.9) |
| HIP FP16 repeat (`--timing-only`) | 23.70 | 5.735 | 2.393 | 1,836.0 | — | — | 337.5 (280.3) |
| HIP FP16 fused spatial branches | **21.20** | **5.131** | **2.674** | **1,635.3** | **65.707** | **88.337 / 87.248** | **360.1 (302.9)** |

Final HIP is 2.68x faster per batch-1 tile than Torch FP32 and uses 279 MiB
less peak device memory. The checkerboard stress raw PSNR is 24.974 dB,
matching the CUDA handoff's 24.98 dB.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First WMMA version: direct global WMMA for 13/17-kernel branches, linear 4-wave LDS conv3, per-thread loop `extract_fourier_half` | Official benchmark 30.58 ms/tile, 360.1 MiB peak VRAM | kept as baseline |
| Add shared 16×16 input halo `figsr_conv8_halo_h` for the 8-channel spatial branches and switch `extract_fourier_half` to one thread per (pixel, channel) | Probe 31.5 -> 26.3 ms/tile (-16.5%); profile conv8 8.17 -> 5.23 ms, extract 3.31 -> 0.54 ms | kept |
| Replace linear `conv3_lds` with 16×16 spatial-tile/512-thread version feeding shared weight panel to 16 waves | Probe 26.3 -> 24.5 ms (-6.7%); profile expand 4.83 -> 3.60 ms, project/end 4.07 -> 3.34 ms | kept |
| Taller 16×64 halo tile with four row accumulators per wave for `figsr_conv8_halo_h` | Probe 24.5 -> 24.2 ms (-1.4%); parity unchanged | kept |
| Spatial conv3 debug fix | Initial spatial conv3 launch used 128 threads instead of 512, leaving rows 4-15 unwritten (NaN); fixed launch to 512 | kept fix |
| Fused two-tap spatial branch kernel | `figsr_conv8_fused_h` replaces split_spatial + conv8_halo + gate_spatial for 13×13, 1×17 and 17×1 branches; official `figsr` 23.92 → **21.20 ms/tile** (-11.4%), batch 5.789 → 5.131 s, MPx/s 2.371 → 2.674, PSNR 65.704 → 65.707 dB, SSIM2 88.394/87.371 → 88.337/87.248, VRAM unchanged 360.1 MiB. Removes 6 launches/block (~216 launches/tile on 256 tiles) and pairs consecutive taps into K=16 WMMA; stress set finite and matches handoff checkerboard 24.97 dB | kept |

No optimization pass was reverted. Deferred: CUDA fused gate/row-conv options,
fusing pointwise spectral/attention stages, and optimizing the scalar gfx10
fallback toward Vulkan parity (see `../pgrt-notes/maintainer-notes.md`).
Final `rocprofv3` profile of one 256 tile: conv8 halo 5.3 ms, expand conv3
3.6 ms, project/end conv3 3.3 ms, gate_identity 2.1 ms, gate_spatial 1.85 ms,
split_spatial1.45 ms, residual_norm1.44 ms, FFT ~1.9 ms, rest~2 ms.

## Verification

- Parity vs Torch FP32 on the real checkpoint:
  - `16x16`: FP16 70.59 dB / mixed 74.85 dB.
  - `32x32`: FP16 68.60 dB / mixed 71.36 dB.
  - `65x79`: FP16 63.34 dB / mixed 68.29 dB.
  - batch-2 `16x16`: FP16 73.97 dB / mixed 79.56 dB.
- Scalar no-matmul fallback: `16x16` FP16 71.15 / mixed 75.06 dB; `32x32`
  FP16 68.22 / mixed 73.06 dB.
- Benchmark stress set all finite (PSNR 24.974–69.872 dB; page crops
  61.706–69.872 dB); pooled page PSNR 65.704 dB, SSIMULACRA2 88.394 / 87.371.
- Shared page walker stress: 16 layout/overlap combinations on a 101×123 page
  returned finite 202×246 output (`output/hip/figsr-verify.log`).
- Default-arch build (`gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`,
  `gfx10-3-generic`), `cargo fmt --all -- --check`, ruff, and pyrefly passed.

## Reproduce

```bash
target/release/pemulih-gambar-cli export models/2x_enhancr_da_figsr.safetensors \
  -o output/hip/figsr.ummodel --kernel figsr
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py figsr fp32 --output output/hip/figsr-baseline
python scripts/benchmark_architectures.py figsr hip-fp16 --native-model output/hip/figsr.ummodel \
  --output output/hip/figsr-baseline --tag final
python scripts/benchmark_architectures.py figsr hip-fp16 --native-model output/hip/figsr.ummodel \
  --output output/hip/figsr-baseline --tag final-timing --timing-only
```

Reports are under `output/hip/figsr-baseline/figsr/batch-1/`; profiles under
`output/hip/figsr-profile*`.

## Pass 4 completion update (shared arena/FFT, lazy staging, dead kernels)

- Session shares one arena and FFT workspace across cached shapes and allocates
  pinned staging only in `run_host`; two-shape prepare `(1,3,256,256)` then
  `(1,3,128,256)` measured VRAM after second shape 314.76 -> 282.62 MiB
  (-32.1 MiB).
- Removed unused generic scalar convolution kernel and unreachable WMMA tiles
  3,4,6,7,8 (fixed model uses tiles 1,2,5); shared tiling/FP32 modules shrink
  gfx1200 HSACO total 4.12 -> 0.699 MB.
- Interleaved ring-strip page (2000x1404, tile 128, batch 4, overlap 19
  centered, uint8): 1407.77 -> 1407.37 ms; outputs bit-identical old vs new.

## CUDA port of the fused spatial branches

The CUDA FiGSR backend now uses the same fused spatial-branch idea as the opt-in
kernel option `fuse_spatial_branch` (`spatial_branch` in
`crates/pemulih-gambar-cuda/cuda/kernels/figsr/kernels.cu`, wired in
`crates/pemulih-gambar-rt/src/kernels/figsr/`). It fuses the 13x13, 1x17, and
17x1 split + convolution + gate into one shared-halo m16n8k16 kernel, supports
both the compact `fuse_expand_gate` and full expanded layouts, and defaults off
pending full reference-host validation. On the RTX 4090 at `1x256x256` it
reduced FP16 6.26 -> 5.81 ms (-7.1%) and mixed 7.49 -> 6.37 ms (-14.9%); with
`fuse_expand_gate=1`, mixed went 6.34 -> 5.30 ms (-16.4%). Outputs are close but
not bit-identical (54.4 dB FP16 / 62.7 dB mixed versus default; raw FP32-reference
PSNR improved slightly for FP16). See
[cuda-sm89-blackwell-tuning.md](cuda-sm89-blackwell-tuning.md) for the full
tables and caveats.
