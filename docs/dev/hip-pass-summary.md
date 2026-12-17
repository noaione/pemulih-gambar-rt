# HIP optimization plan: Pass 0-4 completion summary

All measurements were taken sequentially on the RX 9060 XT (gfx1200) development
GPU; Torch was not run in parallel with HIP. Detailed per-family tables and
reports live in the family `*-hip.md` documents and `output/hip/*-baseline/`.

## Pass 0 - pre-flight correctness (`adc2086`)

Kept all eight fixes: RDNA3 `contiguous_rows` in GateRV3 `convolve_pointwise`;
`blend_tiles` 16-row grid; `ring_strip` arena zeroing; GFISRv2 `freq_bytes`
FP16 2-byte sizing; `fp contract` restore plus `rintf`/clamp in FP32 store;
FiGSR `fits_spatial` rx/ry; GateRV3/GateRV2 prepare synchronize; `long long`
FP32 depthwise index.

## Pass 1 - FP16 WMMA foundations and per-family fusions

- Shared (`7f737c4`): XOR-swizzled 16-half weight panels, `load8/store8/
  load_full` helpers, and `__launch_bounds__` on WMMA kernels; verified
  gfx11/gfx12 builds and no scratch spills in checked HSACOs.
- ESRGAN (`38b2290`): quadrant-folded `upconv_nearest2x`, fused
  `hr_conv1_unpack`, strip-tiled tail with smaller tail arena. 2x-1300:
  17.58 ms/tile, PSNR 67.159 dB, SSIM2 90.085/89.714, 255.0 MiB above bg
  (old 302.9); 4x-1300: 55.26 ms/tile, PSNR 59.561, SSIM2 87.144/86.800,
  309.0 MiB (old 490.9).
- FDAT (`2c5891d`): WMMA Gram, register-softmax spatial attention, fused fc2 +
  LayerNorm/residual, conv3 OutTiles/upsampler wrappers, 16x16 depthwise, fast
  activations; small parity 68.4/64.7 dB mixed/fp16; Pass 4 aliases measured
  66.97 ms M-4x / 325.36 ms XL-4x, VRAM -21% / -23.5%.
- DAT2 (`fbb5f18`): channel-map sigmoid, fused FC1+sg_norm, conv3 OutTiles,
  spatial-attention/gram/apply cleanup, 16x16 depthwise; small parity
  75.7/71.1 dB; Pass 4 aliases measured 164.24 ms/tile, VRAM 642.7 -> 364.7
  MiB (-43.2%).
- MoSR (`54102fa`): half-LDS k7, 256-thread two-row sliding half2 k17, half2
  DySample. MoSR 120.44 -> 104.23 ms, MoSR-L 158.73 -> 134.65, MoSR-T
  25.52 -> 21.51; MoSR page PSNR 67.672, SSIM2 87.368/86.195; stress finite.
- MoESR (`2dddd7c`): resident-halo multi-chunk fused expand WMMA,
  13 KiB LDS tiled branch gate, fused projection + Mish + residual + next
  LayerNorm/state. 49.37 -> 46.76 ms/tile (-5.3%), batch 3.655 -> 3.404 s,
  PSNR 67.294, SSIM2 87.187/87.038, VRAM 458.1 MiB above bg.
- FiGSR (`b409535`): fused two-tap K=16 spatial branch kernel replacing
  split+conv8+gate for 13x13/1x17/17x1; 23.92 -> 21.20 ms/tile (-11.4%),
  PSNR 65.707, SSIM2 88.337/87.248, VRAM 302.9 MiB above bg.
- GFISRv2 (`113c47a`): 8x8 LDS-tiled spectral 3x3 depthwise; FP16 25.47 ->
  24.57 ms, mixed 32.06 -> 31.53 ms, identical PSNR/SSIM2; rejected 16x16
  LDS tile (27.2-28.0 ms), LDS spectral projection (25.47 -> 25.84), and
  2D-halo expand/project with 40-53 KiB LDS (38.9 ms).
- SMoSR (`505bf3b`): double-buffered per-tap LDS weights; 2.920 -> 2.786
  ms/tile, PSNR/SSIM2 unchanged. Rejected 256-thread/2-row variants for
  SPAN/SMoSR (2.38 -> 2.74, 2.92 -> 3.34) and SPAN double-buffer
  (2.375 -> 2.424); all reverted.
- GateRV3 (`1685fc5`): fused concat+1x1 kernel and generic 32x2 halo grids
  (static 128 retained). Original 4.788 -> 3.965 ms/tile, batch16 1,153.7 ->
  1,012.1 ms, MPx/s 7.30 -> 8.32, VRAM 475.1 -> 446.7 MiB, PSNR 85.771,
  SSIM2 92.314/91.064; IDC 2.561 -> 2.503 ms/tile, VRAM 392.3 -> 384.5 MiB.
  In-place Inception aliasing remains deferred (needs in-place-safe kernel).
- GateRV2: tested branch-homogeneous `inception_gate32_128` and warp-reduced
  attention; both regressed batch-16 throughput (0.818 -> 0.97 s) and were
  reverted.

## Pass 2 - gfx10 scalar/no-matmul (`b7af4d0`)

Vectorized 4-channel epilogue stores, `__launch_bounds__` on all halo/SPAN/
SMoSR gfx10 wrappers, single-launch no-matmul channel handling for
MoSR/MoESR, and GateRV3 concat fusion disabled on the gfx10 module. Measured:
MoSR 232.81 -> 214.92 ms, MoSR-L 270.49 -> **242.86 ms** (beats
vk-nocm-acc16 260.25 -> 10/10), MoSR-T 46.55 (unchanged), MoESR 137.75 ->
136.35, FiGSR 33.48 -> 32.94, GFISRv2 64.07 -> 62.19; SMoSR/SPAN launch-bounds
only. Reports under `hip-fp16-p2-nomm*`.

## Pass 3 - FP32 reference sweep (`d1651bc`)

Coalesced GEMM/conv shared loads, striped conflict-free accumulators, 4-channel
vectorized depthwise with `__launch_bounds__(256)`, and FiGSR grouped FPE
dispatch to shared depthwise. SPAN 2x FP32: 32.44 -> 24.82 ms/tile (-23.5%);
ESRGAN 2x-1300 FP32: 287.33 -> 195.69 ms/tile (-31.9%); small probes for
GateRV3/MoSR/GFISRv2/FiGSR finite and in prior value ranges.

## Pass 4 - VRAM, page tiler, build size and Rust cleanup

Kept:
- Parallelized `crates/pemulih-gambar-hip/build.rs` with scoped threads over
  all family/arch jobs: single-arch full rebuild dropped from ~57-59 s to
  ~29-30 s.
- Module-level kernel-handle cache in `pemulih-gambar-hip::Module`, removing
  repeated `hipModuleGetFunction` lookup per tile page launch.
- `hipGraphUpload` + capture stream sync in `Stream::capture`.
- Shape cache capacity 2 -> 4 across all HIP family sessions.
- FP16/mixed arena aliasing for DAT2 and FDAT (see family docs): measured
  DAT2 VRAM -43%, FDAT M-4x -21%, FDAT XL -24% with lower latency; outputs
  remain finite within the pre-existing atomic channel-sum noise floor.
- Shared `From<pemulih_gambar_hip::Error> for InferError` conversion.

Deferred/not done in this pass (documented in the plan): lazy per-session
pinned host staging (currently still plan-owned), session-shared arena/FFT
wrappers for the remaining four families, dual-stream async strip download,
`--offload-compress`/standalone tiling/fp32 modules, dead-kernel purge, and
the remaining family-specific Rust scaffolding dedup. The existing shared page
walker and kernel cache are in place; `gaterv3/hip/page.rs` remains until the
larger tiling refactor.
