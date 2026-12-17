# SMoSR HIP migration

Status: SMoSR HIP is implemented for the FP16/mixed NHWC half path on
gfx11/gfx12 (WMMA) and gfx10 (shared scalar fallback), plus an NHWC FP32
reference path (see `hip-fp32.md`).

## Workload

From [the SMoSR handoff](handoff-smosr.md) and
`scripts/benchmark_architectures.py smosr`: checkpoint
`models/2x_enhancr_da_smosr_v1.safetensors`, three images in `samples/2x-test`,
batch 1, tile 256, overlap 0, replicate edge padding. Torch ROCm FP32 was run
once as the reference; subsequent runs used `--timing-only`.

## Implementation

- `hip/kernels/smosr/kernels.hip`: WMMA path for gfx11/gfx12. Blocks cover
  16x16 padded pixels with 512 threads (16 waves, one 16-pixel row per wave).
  Input halo and double-buffered per-tap weight panels are staged in LDS (one
  barrier per tap); the 3x3 body
  convolutions fuse SiLU in `conv_rgb_silu`/`conv_silu`/`conv`, the 48->96
  projection fuses `(value + shortcut) * tanh(gate) [+ middle]` in `conv_gate`,
  and the 64-input tail kernel reads body + RGB shortcut and writes the 2x
  pixel-shuffled cropped planar output. `stem_f16/f32` reflects the 2-pixel
  border and projects RGB into both the 16-lane first feature and the saved
  RGB/feature skip.
- `hip/kernels/smosr/kernels_gfx10.hip`: scalar fallback using
  `common/non_matmul.hpp` for the 48-channel convolutions plus scalar fused
  gate and tail kernels.
- `crates/pemulih-gambar-rt/src/kernels/smosr/hip.rs`: HIP session with FP16
  OHWI packing (`smosr/weights.rs::hip_weights`), graph capture, host I/O, and
  shared HIP page tiling. `open_kernel` now dispatches through `open_hip`,
  `open_cuda`, and `open_vulkan` helpers.

## Results on RX 9060 XT (gfx1200)

VRAM is device-wide sysfs usage; background before setup was 57.2 MiB.

| SMoSR fp16 run | ms/tile (image means) | Total s | MPx/s | Raw PSNR dB | SSIM2 mean / min | Peak VRAM MiB (above bg) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Torch ROCm FP32 (reference) | 7.842 / 7.865 / 7.814 | 1.897 | 7.23 | reference | — | 527.4 (470.2) |
| HIP scalar baseline (`--timing-only`) | 9.725 / 9.778 / 9.693 | 2.355 | 5.83 | — | — | 273.7 (216.4) |
| HIP WMMA first run | 3.000 / 3.230 / 2.989 | 0.743 | 18.47 | 72.962 | 89.034 / 87.995 | 273.8 (216.6) |
| HIP WMMA + fast stem (`--timing-only`) | 2.906 / 2.980 / 2.881 | 0.707 | 19.42 | — | — | 273.7 (216.5) |
| HIP WMMA double-buffered weights | **2.788 / 2.811 / 2.762** | **0.677** | **20.27** | **72.962** | **89.034 / 87.995** | **273.9 (216.6)** |

GPU-tiled `run_tiled` timed pages (batch 1, tile 256, overlap 0, Even, uint8
output, 5 timed calls per page after warmup): 172.96 / 173.94 / 185.78 ms,
25.76 MPx/s aggregate, peak device VRAM 341.9 MiB (284.8 MiB above background).
Report: `output/hip/smosr-page.json`.

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| Scalar `non_matmul` fallback | 9.73 ms/tile baseline | kept for gfx10 |
| WMMA tile 16x16, LDS halo + weights, fused gate/tail | 3.07 ms/tile, 72.96 dB | kept |
| Fast stem: LDS weights, vectorised 16-byte stores | 2.92 ms/tile, stem 332 -> 22 us | kept |
| FP16-accumulating WMMA | not used (slower and -11 dB on SPAN) | ignored |
| Splitting gate into two 48->48 passes + pointwise | estimated ~5% at best, needs extra arena buffer | deferred |
| Double-buffer per-tap weights in LDS (1 barrier/tap instead of 2) across all WMMA conv/gate/tail kernels | Official `smosr` 2.920 -> **2.786 ms/tile** (-4.6%), batch 0.706 -> 0.677 s, MPx/s 19.42 -> 20.27, PSNR/SSIM2 unchanged (72.962 / 89.034 / 87.995), VRAM unchanged 273.9 MiB. Rejected: 256-thread/2-row-per-wave variants (SPAN 2.38 -> 2.74 ms, SMoSR 2.92 -> 3.34 ms); SPAN 512-thread weight double-buffer regressed 2.375 -> 2.424 ms | kept |

Tried and dropped: none beyond the SPAN-inherited experiments (smaller tiles,
FP16 accumulation). The remaining profile (`output/hip/smosr-profile-stem/`)
is dominated by 6 `conv_gate` launches (~1.13 ms total, 2x the FLOPs of a
standard 48->48 conv) and 11 `conv_silu` launches (~1.12 ms), with tail ~68 us.

## Verification

- Tensor parity vs Torch FP32 on `(1,64,64)`, `(2,97,131)`, `(1,3,3)`,
  `(3,20,47)`: 71.6–71.9 dB fp16 and 72.5–73.5 dB mixed.
- `benchmark_architectures.py` stress set all finite; full page PSNR 72.962 dB
  and SSIMULACRA2 89.034 / 87.995 (`output/hip/smosr-hip-wmma.log`).
- Tiled layout stress (`fixed`, `variable`, `even`, `fewest-even` x overlap
  0/19 x centered/linear) returns finite `(330,402,3)` pages for both uint8 and
  float32 output (`output/hip/smosr-verify.log`).

## Reproduce

```bash
target/release/pemulih-gambar-cli export models/2x_enhancr_da_smosr_v1.safetensors \
  -o output/hip/smosr.ummodel --kernel smosr
maturin develop --release --features hip --skip-install
python scripts/benchmark_architectures.py smosr fp32 --output output/hip/smosr-baseline
python scripts/benchmark_architectures.py smosr hip-fp16 --native-model output/hip/smosr.ummodel \
  --output output/hip/smosr-baseline --tag wmma
python scripts/benchmark_architectures.py smosr hip-fp16 --native-model output/hip/smosr.ummodel \
  --output output/hip/smosr-baseline --tag final --timing-only
```
