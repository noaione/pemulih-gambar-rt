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

## Pass 4 - VRAM, page tiler, build size and Rust cleanup (`2632726` + completion commit)

Kept:
- Parallel `crates/pemulih-gambar-hip/build.rs` with scoped threads over all
  family/arch jobs (single-arch rebuild ~57-59 s -> ~29-30 s), plus
  `--offload-compress` for embedded HSACOs; `Module` caches kernel handles and
  `Stream::capture` uses `hipGraphUpload` + capture stream sync.
- Standalone shared HSACO modules compiled once per arch:
  `TILING_IMAGES` (`tiling/kernels.hip`, 5 page kernels) and
  `FP32_COMMON_IMAGES` (`fp32_common/kernels.hip`, 3 shared FP32 kernels).
  Family HSACOs no longer embed the 44 duplicated tiling/FP32 copies; the
  runtime loads the tiling module lazily per page session and the common FP32
  module lazily on the first `pgrt_f32_*` launch.
  Measured gfx1200 embedded images: **4,123,184 -> 699,371 B (-83.0%)**;
  native `.so`: **10,986,432 -> 7,579,568 B (-31.0%)**
  (`output/hip/pass4-measurements/size-kernels.txt`).
- Dead/duplicate kernel purge: **627 -> 431 global kernel symbols** on gfx1200
  (-196, -31.3%), counted with `llvm-nm` after unbundling. Removed GateRV3
  unused `fp16.cuh` / CUDA-only `*16` kernels and dead `*_norm16_` / nested
  variants on HIP; GateRV2 24 old WMMA kernels, `_lds_` N=5/7, and unused
  `weights_to_half`; ESRGAN dead `rdb_residual`/`rrdb_residual`/`add_nhwc`
  and WMMA `OutTiles` 3,5,6,7,8 (now {1,2,4}); FiGSR obsolete generic kernel
  and template tiles 3,4,6,7,8; GFISRv2 unreachable `conv3_h_4/8`; DAT2 unused
  `dat2_gemm_f32`, `dat2_residual_norm`, `dat2_group_conv_input`.
- Lazy session-level pinned staging (`hip_staging.rs::HostStaging`): all 11
  HIP family plans no longer own `host_input`/`host_output`; buffers are
  allocated only when `run_host` executes and reused across cache entries.
  Measured on `dat2-4x` after `prepare((16,3,128,128))`: RSS increase from
  session open **28.5 -> 2.7 MiB**; second shape **+32.6 -> +3.6 MiB**
  (`output/hip/pass4-measurements/prepare-vram-rss.jsonl`).
- Session-shared activation arena and FFT workspace: `fdat`/`dat2` share one
  arena across cached plans; `figsr`/`gfisrv2` share arena + FFT workspace.
  Growing clears cached graphs after stream sync so capture addresses remain
  valid. Preparing two shapes (`256x256`, then `128x256`) measured VRAM after
  the second shape: FiGSR **314.76 -> 282.62 MiB (-32.1)**, GFISRv2
  **318.59 -> 290.51 MiB (-28.1)**, FDAT **285.01 -> 254.94 MiB (-30.1)**,
  DAT2 **443.10 -> 369.00 MiB (-74.1)**; DAT2 pinned-shape run also dropped
  prepare2 VRAM **913.18 -> 833.08 MiB**.
- Shared HIP page walker unification: GateRV3 implements `HipTilerSession`
  and `gaterv3/hip/page.rs` (-231 LOC) is deleted. `HipTilerSession` now has
  shared `page_state`/launch/take/restore defaults, `PageMemory` owns the
  lazily loaded tiling module and five cached `KernelHandle`s (no string
  lookup per tile launch), and a persistent second `downloads` stream performs
  asynchronous strip D2H copies with per-strip `Event`s and pinned-buffer host
  offsets (`Stream::upload_at`/`download_at` gained host offsets;
  `PinnedBuffer` gained safe slice access; `DeviceBuffer`/`PinnedBuffer` zero
  sizes are safe). Shape cache capacity is 4 across all family sessions.
  Interleaved ring-strip page benchmark (2000x1404, tile 128, batch 4/2,
  overlap 19 centered, uint8) old -> new medians: SPAN **112.35 -> 108.68 ms**
  (24.99 -> 25.84 MPx/s), FDAT **857.39 -> 854.21 ms**, FiGSR
  **1407.77 -> 1407.37 ms**. Standalone tiling module adds ~14.7 MiB page peak
  on SPAN/FDAT in the single-session VRAM probe (second loaded HSACO); FiGSR
  is unchanged (`output/hip/pass4-measurements/tiled-interleaved.jsonl`).
- Rust host scaffolding dedup: added `kernels/hip_common.rs` with shared
  `HipArg` (address/int/float) and `HipLaunches` (deduplicating 7 family
  launch queues), removed 13 duplicate `hip_error` functions in favor of
  `From<pemulih_gambar_hip::Error>`, moved page memory/trait boilerplate into
  `hip_page.rs` (10 family copies removed), and removed duplicate
  `arena_layout`/`network.clone()` in FDAT/DAT2. Net Rust diff for the pass:
  ~680 insertions / ~2,219 deletions (~1.54k LOC).
- FP16/mixed FP16 arena aliasing for DAT2/FDAT from `2632726` remains:
  DAT2 164.24 ms/tile, VRAM 642.7 -> 364.7 MiB above bg (-43.2%); FDAT M-4x
  66.97 ms / 414.8 MiB (-21.2%), XL-4x 325.36 ms / 547.0 MiB (-23.5%).

Verification (sequential GPU):
- All 11 families fp16 smoke + fp32 shared-module smoke finite; all 11 families
  page-tiled raw/uint8 with overlap 0 and ring-strip overlap 19 finite.
- Old-vs-new output check (`output/hip/pass4-measurements/verify-old-vs-cur.txt`):
  ESRGAN/FDAT direct, SPAN, FiGSR, GFISRv2, GatERV2/V3, MoSR/MoESR/SMoSR and
  all tiled outputs except DAT2/FDAT atomic sums are bit-identical (infinite
  PSNR); DAT2 direct 71.11 dB, FDAT tiled raw 67.85 dB / uint8 max 1 LSB,
  matching the pre-existing atomic depthwise noise floor (DAT2 same-input
  repeat 71.23 dB). No kernel math changed, so prior PSNR/SSIMULACRA2 values
  remain valid.
- `PGRT_HIP_ARCHES=gfx11-generic,gfx12-generic,gfx10-1-generic,gfx10-3-generic
  cargo check -p pemulih-gambar-rt --features hip --no-default-features`
  passed (57.9 s) after the purge.

Rejected/deferred with reasons:
- Session-shared input/output `DeviceBuffer`s were left plan-owned: captured
  graphs bind those addresses, the remaining buffers are small compared with
  the shared arenas/FFT (the measured multi-shape wins above), and sharing
  them would add grow invalidation complexity across all 11 plan types.
- Remaining startup/loader polish from the original Phase 4 wishlist (extra
  DLL search paths, `SessionOptions::dll_dirs`, dynamic shared-memory launch
  argument, `hipfftEstimateMany`, `require_device_memory` OOM-eviction hooks)
  was not needed for the deferred Pass 4 scope and remains optional follow-up.
- Family-specific forward-builder merging and `common.hpp` device-header
  factoring beyond the shared WMMA/FP32/non-matmul headers is left as optional
  cleanup; no performance or VRAM impact.

## Pass 5 - Deep architectural fusions

Kept:
- DAT2 192-col mega-linears (`dat2/mega.hpp`, `dat2/hip.rs`): 384-thread /
  12-wave blocks covering 64 tokens x 192 columns with FP32 WMMA accumulators,
  XOR-swizzled 16-half panels, and 48 KiB shared staging. `dat2_ln_qkv_{fp16,
  mixed}` fuses group start + QKV, `dat2_proj_fc1_{fp16,mixed}_{spatial,
  channel}` fuses interaction + proj + norm + FC1 + GELU, and
  `dat2_fc2_ln_qkv_{fp16,mixed}` fuses residual FC2 + norm + next QKV; the
  `no_matmul` scalar path is unchanged.
  Full official benchmark (`dat2-4x`, batch 1, RX 9060 XT):
  FP16 **164.24 -> 139.70 ms/tile** (p4 -> p5, -14.9%), throughput
  **0.308 -> 0.362 MPx/s** (+17.5%), PSNR **68.87 dB**,
  SSIMULACRA2 mean **87.38** (vs 68.84 / 87.30 baseline), peak background VRAM
  unchanged at 364.8 MiB; mixed **189.29 -> 149.12 ms/tile** (-21.2%),
  throughput **0.267 -> 0.339 MPx/s** (+27.0%), PSNR **73.37 dB**,
  SSIM2 **87.51** (vs 87.42). Reports:
  `output/hip/dat2-baseline/dat2-4x/batch-1/{hip-fp16,hip-mixed}-p5-final/report.json`,
  profile `output/hip/dat2-profile-p5-mega/`.
- FDAT fused linear mega-kernels (`fdat/mega.hpp`, `fdat/hip.rs`):
  `fdat_ln_qkv_h{4,6}`, `fdat_proj_fc1_h{4,6}_{spatial,channel}`,
  `fdat_fc2_qkv_h{4,6}`, `fdat_fc2_h{4,6}` (64 tokens x `32*heads` columns,
  8/12 warps for 4/6 heads, FP32 accumulators, 48-60 KiB shared, shared panel
  layouts). Also rewrote the half depthwise pixel loop row-major with pointer
  increments and replaced the GELU reciprocal division with `__frcp_rn`.
  Full official benchmarks, batch 1, FP16:
  `fdat-m-2x` **16.24 -> 12.68 ms/tile** (-21.9%), throughput
  **2.935 -> 3.757 MPx/s**, PSNR 71.28 dB, SSIM2 89.05;
  `fdat-m-4x` **75.19 -> 66.97 (pass 4) -> 61.42 ms/tile** (-18.3% from
  baseline, -8.3% from pass 4), throughput **0.673 -> 0.824 MPx/s**,
  PSNR 68.34 dB, SSIM2 87.37;
  `fdat-xl-4x` **354.51 -> 325.36 (pass 4) -> 279.81 ms/tile** (-21.1% from
  baseline, -14.0% from pass 4), throughput **0.143 -> 0.181 MPx/s**,
  PSNR 68.61 dB (baseline 68.63), SSIM2 86.29 (baseline 86.37), peak
  background VRAM 547.1 MiB (unchanged from alias pass 4). Reports:
  `output/hip/fdat-baseline/*/batch-1/hip-fp16-p5-final/report.json`;
  profiles `output/hip/fdat-profile-p5/` (326.09 ms pre-mega sum) and
  `output/hip/fdat-profile-p5-mega/` (291.79 ms post-mega-linears sum, before
  the depthwise/GELU retune that took XL to 279.81 ms/tile).
  Small-shape parity vs Torch FP32 stayed finite/high (FDAT M 16x16 fp16
  65.2 dB / mixed 68.0 dB, XL fp16 64.6 dB / mixed 69.2 dB; DAT2 16x16
  fp16 71.5 dB / mixed 76.0 dB).

Rejected / not taken (honest evidence):
- Selective `HalfAcc` WMMA (`__builtin_amdgcn_wmma_f16_16x16x16_f16_w32` /
  `..._gfx12`): the builtin works and matches FP32 result layout/an
  implementation was prototyped, but on gfx1200 f16-accum WMMA is slower than
  f32-accum: synthetic 8-WMMA chain microbenchmark 256/384-thread blocks gave
  **66.85 / 72.57 TFLOP/s** (f16 accum) vs **76.25 / 77.58 TFLOP/s** (f32
  accum); in the Winograd prototype f16 accum also dropped one-tile PSNR from
  63.3 dB to 58.0 dB vs direct. Not enabled; remains a rejected tuning knob.
- FDAT full 8x8 window mega-kernels and strip ring buffers: the fused linears
  captured the major linear/interaction traffic, but remaining time is still
  dominated by spatial attention (39.8 ms), depthwise (~50 ms), fc2+qkv/qkv
  linears (74.7+4.6+3.6 ms) and semantic attention gram/apply (~28 ms) in the
  XL profile. Completing window-aligned LDS attention + depthwise mega-kernels
  and strip rings is a much larger rewrite; not implemented in this pass after
  the measured linears win, and peak VRAM remains 547 MiB (CUDA 186 MiB).
- ESRGAN WMMA Winograd F(2x2, 3x3) prototype: ported a 4x8-tile, 256-thread
  WMMA prototype using packed `winograd_offset` weights and fused leaky/RDB/
  RRDB/body epilogues. On `2x-1300` it was slower and lower quality:
  **26.51 ms/tile** vs 17.58 direct (+50.8%), throughput 1.909 vs 2.879 MPx/s,
  PSNR **65.21 dB** vs 67.16 (-1.95 dB), SSIM2 mean 89.99 vs 90.08, peak
  background VRAM 310.8 vs 255.0 MiB (+55.8 MiB from Winograd weights).
  One-tile profile: winograd kernels 27.36 ms vs direct 17.78 ms
  (`output/hip/esrgan-wino-profile-{0,1}/`); report
  `output/hip/esrgan-baseline/2x-1300/batch-1/hip-fp16-p5-wino/report.json`.
  The prototype was reverted (no shipped kernel option or dead kernels).

Verification (Pass 5):
- Sequential GPU full benchmarks for kept changes: DAT2 fp16/mixed and FDAT
  M2x/M4x/XL4x reports under `output/hip/{dat2,fdat}-baseline/.../hip-*-p5-final/`;
  small-shape parity vs Torch FP32 finite (DAT2 16x16 fp16/mixed 71.5/76.0 dB;
  FDAT M 16x16 65.2/68.0 dB, XL 16x16 64.6/69.2 dB).
- `PGRT_HIP_ARCHES=gfx11-generic,gfx12-generic,gfx10-1-generic,gfx10-3-generic
  cargo check -p pemulih-gambar-rt --features hip --no-default-features`,
  `cargo fmt --all -- --check`, `ruff format scripts src`, `ruff check scripts src`,
  and `pyrefly check` all passed.

## Pass 6 - Register epilogues and WMMA interaction

- DAT2 192-column mega-linears: replaced scalar per-token interaction gate
  (11 dot/GELU values per token) with an FP16 shared WMMA `W1 * x` pass and
  vectorized result construction; replaced both shared-staging normalization
  epilogues in `dat2_proj_fc1` with register reductions (small shared stats,
  direct input-panel stores, vectorized residual/bias/gamma/beta/cmap/hidden
  I/O). Also shared-staged depthwise rows in a sliding 2-row x 3-column window.
  Official `dat2-4x` FP16 **139.70 -> 119.26 ms/tile** (-14.6%), throughput
  **0.362 -> 0.424 MPx/s**, PSNR 68.87 dB, SSIM2 87.43; mixed **149.12 ->
  135.19 ms/tile** (-9.3%), PSNR 73.37 dB, SSIM2 87.46. DAT2 4x now beats
  Vulkan `coop-acc32` (119.26 vs 128.59 ms/tile). Reports:
  `output/hip/dat2-baseline/dat2-4x/batch-1/{hip-fp16,hip-mixed}-p6-final/`.
- FDAT mega-linears: same register-reduction/epilogue rewrite for
  `fdat_proj_fc1_h{4,6}_{spatial,channel}` and `fdat_fc2_qkv_h{4,6}` with
  vectorized residual/hidden/norm access. Official FP16 **fdat-m-2x 12.68 ->
  10.69 ms/tile** (-15.7%), **fdat-m-4x 61.42 -> 54.34** (-11.5%), **fdat-xl-4x
  279.81 -> 243.82 ms/tile** (-12.9%); PSNR 71.27 / 68.31 / 68.59 dB, SSIM2
  89.04 / 87.45 / 86.24; mixed p6 M2x 12.05 ms / 74.61 dB / 89.23, XL 280.70 ms
  / 72.37 dB / 86.67. FDAT-M 2x now beats Vulkan `coop-acc32` (10.69 vs 12.48
  ms/tile); M4x/XL gaps narrowed to 18.6%/14.6%.
  Reports: `output/hip/fdat-baseline/fdat-{m-2x,m-4x,xl-4x}/batch-1/hip-fp16-p6-final/`
  and `hip-mixed-p6-final` for M2x/XL.
- Verification: official full-page reports above, small-shape fp16-vs-mixed
  parity (DAT2 2x3x34x50 73.09 dB; FDAT M2 71.41 dB, XL 70.92 dB), `cargo fmt
  --all -- --check`, `PGRT_HIP_ARCHES=gfx11-generic,gfx12-generic,gfx10-1-generic,gfx10-3-generic
  cargo check -p pemulih-gambar-rt --features hip --no-default-features`, and
  default-feature `cargo test -p pemulih-gambar-rt --lib` all passed.

## Pass 7 - Window-fused FDAT fc2/depthwise and all-heads attention blocks

- FDAT XL profile after Pass 6 still had `fdat_fc2_qkv_h6` 60.7 ms, separate
  hidden+branch `fdat_depthwise` 48.8 ms, `fdat_spatial_attn` 39.6 ms,
  `fdat_proj_fc1_*` 43.5 ms, `fdat_gram` 18.2 ms and `fdat_channel_apply`
  10.1 ms. Vulkan's `window.comp` stages fuse hidden depthwise, fc2, next
  norm/QKV and attention/Gram on 8x8 tiles in shared memory; HIP still paid
  the `mix` global write/read and four-warp attention/apply blocks.
- `fdat_fc2_qkv_h{4,6}` and `fdat_fc2_h{4,6}` now process 8x8 token windows and
  compute both hidden depthwise planes from a 10x10 shared halo directly into
  WMMA input (row-major `input_operand_window`), scattering residual, norm and
  QKV by window token index. The idle FP32 projection region holds hidden and
  mix uses the dead k/v region, so hidden can be read while q/k/v are written.
  `fdat_spatial_attn` and `fdat_channel_apply` put all heads of a window in one
  workgroup (`128 * heads` threads, per-head shared slices) so 4-warp blocks
  become 16/24-warp blocks; scalar `no_matmul` kernels are unchanged.
- Rejected: fusing branch depthwise into `proj_fc1_channel` was slower
  (+3 ms XL) because only one warp column group is active per 64-channel
  group; parallelizing Gram norms and `__expf` in place of `exp2f` gave no
  speedup and changed rounding, so both were reverted.
- Official FP16 batch-1: `fdat-m-4x` **54.34 -> 42.39 ms/tile** (-22.0%),
  throughput **0.932 -> 1.194 MPx/s**, PSNR 68.34 dB, SSIM2 87.40;
  `fdat-xl-4x` **243.82 -> 197.84 ms/tile** (-18.9%), throughput **0.208 ->
  0.256 MPx/s**, PSNR 68.58 dB, SSIM2 86.28. Both now beat Vulkan
  `coop-acc32` (44.25 and 208.26 ms/tile). Mixed p7: M4x 49.15 ms / 70.82 dB /
  87.37; XL **280.70 -> 224.21 ms** (-20.1%) / 72.31 dB / 86.66. Reports:
  `output/hip/fdat-baseline/fdat-{m-4x,xl-4x}/batch-1/hip-{fp16,mixed}-p7-final/`.
- Verification: small-shape Torch FP32 parity M4x 16x16 fp16/mixed
  64.74/67.08 dB, 5x9 65.07/68.14; XL 16x16 64.59/69.55, 5x9 65.42/69.84;
  batch-2 odd shapes finite/high (M4x 2x3x34x50 64.91/67.96, XL 64.58/69.67);
  scalar no-matmul 16x16 finite (M4x 64.94/67.63, XL 64.68/69.73). `cargo fmt
  --all -- --check`, all-four-architecture `cargo check --features hip
  --no-default-features`, `cargo test -p pemulih-gambar-rt --lib`, and
  `ruff`/`pyrefly` all passed.

## CI integration (AMD HIP)

- The Linux `manylinux_2_34` wheel and Linux standalone CLI are now built with
  `--features hip`, so they ship CUDA, Vulkan, and the AMD HIP backend together.
  Windows and macOS wheels keep HIP disabled.
- CI installs `rocm[devel]==10.2.0` from
  `https://stable.repo.amd.com/rocm/whl-next/` (plus PyPI for the sdist build
  dependency), expands it with `rocm-sdk init`, and compiles HIP kernels for
  `gfx11-generic`, `gfx12-generic`, `gfx10-1-generic`, and `gfx10-3-generic`
  using `PGRT_HIP_ROOT`/`HIPCXX` before packaging. The wheel verification also
  checks the HIP runtime loader symbol, absence of the no-HIP stub, embedded
  code-image arch markers, CLI HIP loader strings, and the manylinux 2.34 ELF
  baseline. Build SDK files are removed before artifact verification/upload.
