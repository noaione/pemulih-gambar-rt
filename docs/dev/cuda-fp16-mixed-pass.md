# CUDA FP16 and mixed pass

Work through the backlog in `sandbox/cuda-fp16-mixed-ideas.md`. Phases 1-3
(shared runtime, GateRV3 quick fixes, FP16 fidelity) and their follow-ups are
done. So is phase 4 (per-family kernels, items 7-14); its plan and results are
at the end.
Every claim below is measured on the host below or marked as computed.

## Tracker

Status of every backlog item (numbers are the backlog table, `§` its sections).
Return order after phase 3: the VRAM follow-ups first (3, 15, §2.5 GFISRv2
workspaces and the FiGSR cap bug, the item 6 VRAM part), then the rest.

| Item | Status | Notes |
|---|---|---|
| 1 Zero-copy graph I/O | **Landed** (phase 1) | Measured -2 to -28 MiB in-page VRAM, output identical |
| 2 Cache arena, staging, events, NVML handle | **Rejected** (phase 1) | Measured costs too small for the VRAM held; see below |
| 3 2-strip output ring + async D2H (also `overlap=0`) | **Landed** (phase 1 follow-up) | CUDA 8-bit pages: -166 MiB device and pinned on a 6932x10400 page, output identical, time unchanged |
| 15 `clone_shared()` for DAT2/FDAT | **Landed** (phase 1 follow-up) | Variable tiling: -32 MiB (FDAT-M-2x), -80 MiB (DAT2-4x), output within run-to-run spread |
| 15 Shared edge-session arenas | **Landed** | Variable tiling: -54 to -204 MiB in-page on the 256 px models, -8 to -10 MiB on the others; output identical |
| §2.4 Tiling kernels (LUT, 32-bit index math, running ring row, one reciprocal) | **Rejected** | Tiling is 0.1-2.2% of GPU time on pages; no variant beat the noise, the LUT is 21-30% slower |
| §2.2 Lazy pinned `run_host()` staging in 10 families | **Rejected** | `run()` gets 1-2.5% slower: the extra CPU copy costs more than the faster transfer saves |
| §2.5 GFISRv2 one cuFFT work area for R2C and C2R | Landed | cuFFT workspace halves (91 to 46 MiB at 512x389); output identical. cuDNN scratch not folded in |
| §2.5 FiGSR `tune_conv` workspace cap bug | Landed | Opt-in tuning only; FiGSR-2x mixed 512: -1.3% time, +16.5 MiB workspace |
| §2.5 cuDNN plan workspace tie-breaker | **Rejected** | The chosen plans use no workspace (0.5 MiB on GateRV3), so there is nothing to save |
| §2.5 Mixed cuDNN virtual `y` as FLOAT | **Rejected** (phase 3) | ESRGAN-4x mixed +0.005 dB; only ESRGAN (and opt-in GateRV3 `fuse_silu`) builds such graphs |
| §2.5 `--extra-device-vectorization` | **Rejected** | Cubins of all 12 modules are byte-identical on all four targets |
| §2.5 `compute_120` PTX | Not taken, not measurable here | `sm_120` has its own cubin; only GPUs newer than that would use it |
| §2.1 Graph exec patching / graph-captured batch step | Open | Item 1 already removes the copies they target |
| §2.5 `CUDNN_HEUR_MODE_B` | **Rejected** | Within 0.6% on four cuDNN-heavy sessions, like two copies of one build |
| §2.5 cuBLASLt GELU epilogues, shared GEMM tuner | Open | |
| 5a GateRV3 strided 1x1 dispatch | **Landed** (phase 2) | Bit-identical; FP16 batch-1 tile latency -1.5% |
| 5b GateRV3 skip fused conv3x3 output slots | **Rejected** (phase 2) | Measured 0 MiB saved at every shape |
| 5c GateRV3 L1-L3 in-place inception | **Rejected** | L1-L3 peak at 4.75 MiB per 128 px tile; full resolution sets the arena at 6.0 MiB |
| GateRV2 CUDA launch failure (found in phase 1) | **Fixed** | Kernel table off by one since v0.2.0; see below |
| 4 FP16 fidelity: GateRV3 | **Landed** (phase 3) | FP32 output gamma + FP32-accumulated RGB bookends: +2.3 to +6.7 dB FP16 PSNR |
| 4 FP16 fidelity: GateRV3 RMSNorm, pooling, attention, 1x1 GEMMs in FP32 | **Rejected** (phase 3) | Measured <= 0.03 dB each |
| 4 FP16 fidelity: GateRV3 `fp16_conv_accum` | **On by default** (phase 4) | Batch-16 -4.6%, batch-1 -3.7% for <= 0.011 dB on pages |
| GateRV3 `fuse_gate_pool=1` | Superseded (phase 4) | Every gate now pools, in FP32; the option has no effect |
| GateRV3 `fuse_silu=1` | **Retired** (phase 4) | Matched nothing: `conv3x3_32_silu` already takes every site; the option has no effect |
| GateRV3 `tune_projections=1` | Opt-in, keep | No gain on an RTX 3050 (within 0.5%); kept for other GPUs |
| 4 FP16 fidelity: DAT2 | **Landed** (phase 3) | FP32 compute on `before_up`, `up0`/`up1`, `last_w`: +6.4 dB for +1.8% batch-1 |
| DAT2 body convs (192->192) in FP32 | **Rejected** (phase 3) | +0.7 dB more for +3.6 to +4.4%; not worth an option |
| 4 FP16 fidelity: FDAT | **Landed** (phase 3) | FP32 compute on `conv_first`: +1.6 dB (M 2x), +0.8 dB (M 4x), no measurable cost; body convs rejected (+0.2 dB for 3-4%) |
| 4 FP16 fidelity: MoESR | **Landed** (phase 3) | FP32 compute on the RGB stem and tail: +4.7 dB, +0.3% time; single-rounding residual add rejected (+0.001 dB) |
| 4 FP16 fidelity: SPAN | **Rejected** (phase 3) | FP32 `conv_mix` accumulation: +2.1 dB for +2.7% GPU time, over the ~2% bar |
| 4 FP16 fidelity: FiGSR | **Landed** (phase 3) | FP32 compute on the RGB head and tail: +0.6 dB, ~0.2% GPU time; RMSNorm and pointwise `round_half` removal rejected (<= +0.2 dB) |
| 4 FP16 fidelity: MoSR | **Landed** (phase 3) | FP16 folds the GPS tail by default and runs it with FP32 compute: +0.75 dB, -2.9% batch-1 time, -40 MiB peak; mixed keeps `fold_gps=0` (folding there: -0.6 dB for -3%) |
| 4 FP16 fidelity: GateRV2 | **Landed** (phase 3) | FP32 compute on the full-resolution decoder skip-fusion GEMM: +0.64 dB, batch-16 +0.6%, batch-1 -0.4% |
| 4 FP16 fidelity: ESRGAN | **Landed** (phase 3) | FP32 compute on `conv_first`: +0.7 dB (4x), +0.9 dB (2x), no measurable cost; `hr_conv0` rejected (+0.13 dB for +2.8%) |
| 4 FP16 fidelity: GFISRv2 | Not landed | `fp32_project_accum` +2.5 dB for +10%; needs item 8 |
| 6a FDAT batch-adaptive `gram_splits` (half modes) | Landed | FDAT-M b16 128 px: -28 MiB arena, fp16 -18% and mixed -12% batch time; batch 1 unchanged |
| 6a FDAT upsample strips `[23, 9]` -> `[16, 16]` | **Rejected** | Arena unchanged (the trunk sets the peak); mixed b16 about 1.5% slower |
| 6b SM-adaptive Gram width (128 -> 256) | Open, not measurable here | Speed claim is for `sm_89`/`sm_120`; this host is `sm_86` |
| §2.5 L2 persistence, `sm_120` `stmatrix` | Open, not measurable here | Ada/Blackwell only |
| Decouple HIP from the CUDA sources | **Done** | HIP has its own `gaterv3/common.hpp` and `hip/tiling`; no HIP source includes the CUDA tree |
| 8 GFISRv2 `cp.async` wait split, `a_frag` spill fix | **Rejected** (phase 4) | No change measured; no spills exist; both kernels run at 75-94% of tensor-core peak |
| 8 GFISRv2 mixed spectral projection loads | **Landed** (phase 4) | 16-byte loads: kernel -16%, mixed GPU time -1.3%, bit-identical |
| 13 MoSR fp16 `project_res_norm` occupancy | **Landed** (phase 4) | `__launch_bounds__(256, 2)`: kernel -24.5%, batch-1 tile latency -6.3%, PSNR unchanged |
| GFISRv2 mixed `project_res_norm_f32` occupancy | **Landed** (phase 4) | 2 -> 3 blocks/SM: kernel -14.5%, batch -3.0%, batch-1 tile latency -3.5%, bit-identical |
| MoSR mixed `expand_gate` at 2 blocks/SM | **Rejected** (phase 4) | Spills 144 B/thread at 80 registers: +67% |
| Step 2: early `cp.async` waits in MoSR, MoESR, ESRGAN | **Rejected** (phase 4) | MoSR measured flat; ESRGAN's proposed reorder keeps the same 2-tap overlap; MoESR not tried after GFISRv2 and MoSR |
| GateRV2 `local_gate` at 3 blocks/SM | **Rejected** (phase 4) | Spills at 80 registers: 3.4-7.4x slower |
| 10 MoESR mixed `expand_gate` N-pass rewrite | **Rejected** (phase 4, computed) | Runs at ~90% of the FP32-accumulate peak; the claimed 1.4-1.7x cannot exceed ~1.1x here |
| 9 FiGSR `fuse_expand_gate` + `fuse_spatial_branch` default on | **Landed** (phase 4) | fp16 -12.3%, mixed -27.1% batch and batch-1 tile latency; -16 MiB; PSNR -0.02 / +0.05 dB |
| 9 FiGSR `expand_gate` split by accumulation type | **Landed** (phase 4) | 2 -> 3 blocks/SM in both modes: kernel -12.5% fp16, -6.1% mixed; pages ~-2%; bit-identical |
| 9 FiGSR spatial branches in one launch | **Landed** (phase 4) | 13x13, 1x17, 17x1 kernels -44%; pages -10.3% fp16, -7.4% mixed; +2 MiB; bit-identical |
| 9 FiGSR projection + residual + norm in one kernel | **Landed** (phase 4) | Replaces cuDNN and `residual_norm`: pages -14.9% fp16, -6.8% mixed; PSNR +0.02 / -0.05 dB |
| 9 FiGSR Fourier filter in one FP32 kernel, FFT buffers aliased | **Landed** (phase 4) | Pages -6.4% fp16, -5.1% mixed; -12 / -10 MiB; page PSNR flat |
| 9 FiGSR `inverse_norm` in the spatial launch, one epilogue | **Landed** (phase 4) | GPU time -2.7% fp16, -2.4% mixed; pages -4.1% / -1.7% |
| 9 FiGSR, all of phase 4 | **Done** | Pages -39.8% fp16, -44.1% mixed; -26 / -24 MiB; PSNR +0.07 / +0.04 dB |
| 7 DAT2 `proj_fc1` interaction and output write | **Landed** (phase 4) | GPU time -5.6% in both modes; pages -6.3% fp16, -4.5% mixed; PSNR flat |
| 7 DAT2 register-resident residual/LayerNorm epilogue (the HIP port) | Not taken (phase 4) | That stage costs at most 4% of fp16 `proj_fc1` here |
| 11 GateRV2 fast `mish` | **Landed** (phase 4) | GPU time -1.4%; batch-16 -1.5%, batch-1 latency -2.9% (fp16); PSNR flat. The plan expected 10-18% |
| 11 GateRV2 latent `fc1` tail folded into `qkv` | **Landed** (phase 4) | -12 MiB peak VRAM, GPU time -0.5% to -0.9%, PSNR flat; +50 ms session creation |
| 11 GateRV2 32-channel kernels at any tile size | **Landed** (phase 4) | Pages at 256 and 192 px tiles -10% to -11%; 128 px unchanged; byte-identical |
| 11 GateRV2 fast `pixel_norm` reciprocal | Rejected (phase 4) | No gain |
| 7 DAT2 half-mode window attention, no runtime divisions | **Landed** (phase 4) | Kernels -10% fp16, -11% mixed; GPU time -1.0%; bit-identical |
| 7 FDAT-M fused kernels at 3 blocks/SM | **Landed** (phase 4) | Pages -7.6% fp16, -4.4% mixed (2x); -9% to -10%, -5.8% (4x); kernels bit-identical |
| 7 FDAT branch in shared memory, 16-byte residual write | Rejected (phase 4) | Within the spread |
| 9 FiGSR `expand_gate` 8-row tile, reordered weights | Rejected (phase 4) | At most -4.5% of the fp16 kernel, within run-to-run spread |
| 13 MoSR depthwise gate, four rows per thread | **Landed** (phase 4) | 17x17 kernel -25%: MoSR-L pages -10% fp16, -9% mixed; 7x7 within the spread; kernels bit-identical |
| 13 MoSR per-column FP32 sums for 17x17 fp16 | Rejected (phase 4) | Kernel error 3.5x lower, page PSNR no higher, +2% page time |
| 13 MoSR prepacked depthwise weights | Rejected (phase 4) | Removing the weight reads entirely saves at most ~5% of the kernel |
| 13 MoSR 16-byte pointwise kernels | Rejected (phase 4) | 0 to -7% of kernels that total ~3% of fp16 |
| 13 MoSR `gps_shuffle` per run of pixels | Rejected (phase 4) | fp16 kernel -30% (~0.35% of the total), mixed kernel 6x slower |
| 13 MoSR `8x16` `project_res_norm` tile | Not taken (phase 4, computed) | Same 512 threads per SM here, more halo and weight reads; needs a wide GPU to judge |
| 13 MoSR DySample in 8-byte reads | **Landed** (phase 4) | Kernel -72%: MoSR-T pages -8% fp16, -5% mixed; bit-identical |
| 13 MoSR one convolution for `dys_offset` and `dys_scope` | **Rejected** | Each is 0.9% of MoSR-T fp16, so merging saves less than that; other MoSR models have neither |
| 12 GateRV3 gate with built-in pooling, all levels | **Landed** (phase 4) | Gate + pool -54% to -58% fp16, -40% mixed; kernel bit-identical |
| 12 GateRV3 `inception` in whole-pixel tiles, C = 32 and 64 | **Landed** (phase 4) | 32 channels about -48% to -53%, 64 about -24% to -36%; bit-identical |
| 12 GateRV3, both | **Done** | Batch-16 -10.4% fp16, -9.6% mixed; batch-1 tile latency -7.5% / -8.3%; PSNR flat |
| 12 GateRV3 straight port of the GateRV2 kernels | Rejected (phase 4) | They run no faster than what GateRV3 had |
| 14 ESRGAN 16-byte epilogue in `conv64_res` | **Landed** (phase 4) | Page throughput fp16 +1.0% (4x), +0.5% (2x); mixed +0.1% / +0.8%; bit-identical |
| 14 ESRGAN 16-byte epilogue in `direct_3x3` | Rejected (phase 4) | Kernel 0.5-2% slower |
| 14 ESRGAN FP16 accumulation in `upconv_nearest2x_leaky` | Rejected (phase 4) | -1% total for up to 0.2 dB; FP32 is better in 11 of 14 cases |
| 14 ESRGAN tail strip batching, `hr_conv1` tile, `hr_conv0` / `conv_first` kernels | Not taken (phase 4) | Computed: no free memory, near the memory floor, under 0.6% |
| 10 MoESR `project_k16_3tap` in 16-byte accesses | **Landed** (phase 4) | Reduced kernels -11% fp16, -5% mixed; full ones about -2% |
| 10 MoESR `gate_branch_tiled` shared tile in two planes | **Landed** (phase 4) | Kernel -8% full, -5% reduced; bit-identical |
| 10 MoESR, both | **Done** | Page throughput +1.4% fp16, +0.8% mixed; batch-1 tile -1.3% / -2.0%, fp16 at 128 px -2.9%; PSNR flat |
| 10 MoESR branch weights in tap order; 8-byte branch writes in `expand_gate` | Rejected (phase 4) | Weights: kernel 9-11% slower. Writes: -0.9% to +0.3% of a tile |
| 10 MoESR transition and cuDNN convolutions, `8x16` `project` tile | Not taken (phase 4, computed) | The transitions are about 6% of fp16 and near their limits; the tile only matters below 128 px or on wide GPUs |
| 7-14 Per-family kernel rewrites | **Phase 4, done** | Apart from the low-priority MoSR row above, every item landed, was rejected with a measurement, or was ruled out by a computed limit |
| §5.10 SMoSR `stem` in 16-byte writes, 8-byte weight reads | **Landed** | Kernel -85%; it was 11-13% of fp16; bit-identical |
| §5.10 `conv_gate` (SMoSR, SPAN) and FP16-accumulating SPAN/SMoSR `store_outputs` in 16-byte accesses | **Landed** | SMoSR gate -7.5% fp16, SPAN gate -11% fp16; FP32 accumulation -0.5% to -3% |
| §5.10 SMoSR tail launched over the unpadded extent | **Landed** | Kernel -10%; bit-identical |
| §5.10, all of it | **Done** | Page throughput: SMoSR +13.5% fp16, +7.9% mixed; SPAN +6.2% fp16, +0.5% mixed |
| §5.10 RGB convolution straight from the image, 27 inputs in 2 MMA steps | Not taken | Works: SMoSR kernel -12%, SPAN -31% with `pack`, but 1% or less of the total for a new kernel |
| §5.10 taller tiles, one-tap tail weights, paired tail stores, 16-byte FP32 `conv_silu` | Rejected | No gain or slower |
| §2.5 FP16 cuFFT, custom FFT, Winograd | Open, experimental | |

## Host and method

- RTX 3050 Laptop (`sm_86`, 4 GiB, WDDM, driver 610.62), Windows 11,
  `C:\Python314\python.exe`; extension built with
  `VIRTUAL_ENV=C:/Python314 maturin develop --release --skip-install`.
- Packages: `python -m pemulih_gambar export <checkpoint> -o
  output/cuda-fp16-mixed/models/<name>.ummodel`. Plan cache
  `output/cuda-fp16-mixed/cache`, shared by both builds of every A/B.
- A/B: baseline and candidate builds are copied to separate package folders
  and run alternately in fresh processes on the same inputs.
- Output check: SHA-256 of the `run_tiled` u8 page. For DAT2 and FDAT, which
  are not deterministic run to run, the candidate is compared against the
  difference between two baseline runs.
- In-page VRAM: `get_session_info()["diagnostics"]["tiler_page_device_used_bytes"]`,
  device memory in use (`cuMemGetInfo`, in process) after the page's arena,
  edge sessions and tile buffers are allocated, which is the page's peak. The
  baseline was rebuilt with only this diagnostic added.

### Measurement limits on this host

- **NVML lags allocations on WDDM.** A probe that allocated 141 MiB with
  `cuMemAlloc` saw no change in `nvmlDeviceGetMemoryInfo` "used" until later;
  `cuMemGetInfo` tracked every allocation exactly. Samples from NVML miss
  short-lived buffers such as the tiler arena.
- **The bindings hold the GIL for all of `run`/`run_tiled`**, so a Python
  sampler thread (`scripts/reference/nvml.py`'s `NvmlSampler`) only sees memory
  before and after a call. Releasing the GIL as is would deadlock: a second
  thread blocked on the session mutex keeps the GIL the call needs back.
- **`cuMemGetInfo` is per process on WDDM**; another process cannot sample it.
  Hence the in-process diagnostic above.
- Page time drifts up to 20% between processes under sustained load (GateRV3 b16
  totals 1645-2032 ms in one session, 1545-1560 ms in another). Effects under
  ~1% are not resolvable.

## Phase 1: shared tiler and runtime

### Measured costs behind item 2

| Operation | Cost here | Backlog claim |
|---|---:|---|
| `nvmlDeviceGetHandleByUUID` | 0.9 us | 0.5-3 ms per allocation |
| `nvmlDeviceGetMemoryInfo` | 1.6 us | - |
| `cuEventCreate` + destroy | 1.5 us | worth pooling |
| `cuMemAlloc` + free | ~45 us/MiB (8 MiB 0.55 ms, 128 MiB 5.6 ms, 512 MiB 16 ms) | 3-15 ms per page |
| `cuMemAllocHost` + free | ~250 us/MiB | 2-10 ms per raw page |

### Landed: zero-copy CUDA graph I/O (item 1)

`KernelSession::device_io(&self, shape)` returns the device buffers the
session's CUDA graph reads and writes, or `None` unless the session is prepared
for exactly `shape` and has a graph. It never prepares or allocates. `PageTiler`
calls it after preparing each group's session and extracts into and blends from
those buffers, removing two full-batch `cuMemcpyDtoDAsync` per batch and the
tiler's own `tile_input`/`tile_output`.

- Every family compares the converted request with its prepared shape (the same
  test its `prepare` uses). GateRV3 also returns `None` for padded shapes, whose
  pad/crop kernels need separate buffers.
- Without graph buffers (`enable_cuda_graph=False`, failed capture, padded
  GateRV3 edge tiles), the tiler allocates a fallback sized to that group's
  tiles. On out-of-memory it evicts the older edge sessions, never the one
  about to run, and retries. The buffer is freed when the page ends.
- DAT2/FDAT `stage_in`/`stage_out` live inside the activation arena. This is
  safe because a batch's extract, graph launch and blend are all ordered on the
  tiler's one stream.
- Test: `device_io_only_matches_the_prepared_shape` (ignored, needs a GPU) opens
  every package in `output/cuda-fp16-mixed/models` and checks `None` before
  prepare, `Some` for the prepared shape, `None` for another shape, and no
  change after a query. Passes for dat2, esrgan, fdat, figsr, gaterv3, gfisrv2,
  moesr, mosr, smosr, span, and gaterv2 after its fix below. It also checks
  `None` for every family opened with `enable_cuda_graph=False`, and for a
  padded GateRV3 shape (120 px, run as 128). Removing GateRV3's shape check
  makes it fail.

```powershell
$env:PEMULIH_TEST_DLL_DIRS = "C:\Python314\Lib\site-packages\nvidia\cudnn\bin;C:\Python314\Lib\site-packages\nvidia\cu13\bin\x86_64"
cargo test -p pemulih-gambar-rt --release device_io_only_matches -- --ignored
```

Output against the baseline build (fp16 unless noted):

| Family, workload | Result |
|---|---|
| GateRV3 128 b16: even ov0, ov16, variable, no graph, mixed | identical hashes |
| SPAN-2x 256 b1 ov32; ESRGAN-4x 256 b1 ov48 | identical hashes |
| FiGSR-2x 256 b1; GFISRv2-4x 256 b2 ov32; MoESR-4x 256 b2; MoSR-4x 512 b1; SMoSR-2x 256 b1 | identical hashes |
| FDAT-M-2x 128 b2 ov16 | base vs base max 1 LSB on 0.8845% of values; base vs candidate max 1 LSB on 0.8877% |
| DAT2-4x 128 b1 ov16 | base vs base max 1 LSB on 2.3644%; base vs candidate max 1 LSB on 2.3643% |

In-page VRAM above the pre-session background (measured, MiB; the driver
allocates in 2 MiB steps). Computed saving is `batch x 3 x (tile^2 + (scale x
tile)^2) x 2 B`:

| Workload | Baseline | Candidate | Measured | Computed |
|---|---:|---:|---:|---:|
| GateRV3 1x 128 b16 | 200 | 198 | -2 | -3.0 |
| GateRV3 1x 128 b16 ov16 | 278 | 274 | -4 | -3.0 |
| SPAN 2x 128 b16 | 222 | 214 | -8 | -7.5 |
| MoSR 4x 128 b16 | 480 | 452 | -28 | -25.5 |
| ESRGAN 4x 256 b1 ov48 | 200 | 194 | -6 | -6.4 |

Resident memory between pages is unchanged (arenas are per page). Speed: the
copies removed are ~66 MiB (GateRV3) and ~165 MiB (SPAN 2x b16) of DRAM traffic
per 2000x1404 page, ~0.1% and ~0.25% of page time. The A/B medians (GateRV3 1750
vs 1750 ms, SPAN 465 vs 456 ms) are within the host's drift; no speed gain is
claimed.

### Landed: two-strip output ring (item 3)

**Before:** with overlap, `sums`/`weights` were already a ring of
`strip_height` rows, but the 8-bit `destination` and the pinned staging buffer
held the whole output page. Without overlap (the Python default), tiles were
copied into that full page and it was downloaded once at the end.

**Change (CUDA only):**
- `destination` and pinned staging hold `min(out_height, 2 x strip_height)`
  rows, indexed `y % ring_rows`. The tiling kernels' bodies gain a `ring_rows`
  argument through new `copy_tiles_ring`, `blend_tiles_ring` and
  `finish_strip_ring` entry points. The old entry points pass 0, so HIP, which
  compiles the same `kernels.cu` (and cannot be built on this host), runs the
  same code as before.
- Each flush downloads its rows on the `downloads` stream into the matching
  pinned ring rows, split in two at the wrap. After the flush, the CPU drains
  every strip that started more than one strip above the flushed end: it waits
  for the strip, copies it into the page and, with overlap, clears those ring
  rows on the tiler stream. Why this is safe: `PageWalk` already refuses any
  batch that writes more than `strip_height` rows past the flushed end, and a
  flush covers at most `strip_height` rows (now checked). So with a two-strip
  ring, no row still being written or flushed wraps onto a strip in flight.
- 8-bit pages without overlap get the same strip height and flushes
  (`PagePlan::strip_copies`, called only by the CUDA tiler); `finish_strip`
  then only downloads. Raw FP32 output keeps the full page.
- `estimate_tiled_memory` counts the ring instead of the page for CUDA 8-bit
  output: -165.6 MiB for the page below, matching the measurement.

**Output:** identical page hashes against the previous build for:
- GateRV3 128 b16 (`overlap` 0 fixed and variable, 16 fixed and even; 120 px
  padded tiles without CUDA graphs);
- GateRV2 128 b16 ov0;
- SPAN-2x 256 b4 ov32 variable;
- ESRGAN-4x 256 b1 (ov0 fixed, ov48 even and variable, ov48 variable without
  CUDA graphs);
- MoESR-4x 256 b2 ov0 variable;
- the 6932x10400 page below;
- raw FP32 SPAN-2x ov0 and ov32;
- Vulkan SPAN-2x ov0 and ov32, fixed and variable.

FDAT-M-2x 256 b2 (ov0, ov32): two baseline runs differ by up to 2 levels on
2.72% of values (63.78 dB u8 PSNR). The ring build is 63.77 dB from either
baseline (ov0); ov32 gives 2.66 to 2.67% in both comparisons.

**Memory and time,** ESRGAN-4x on a 1733x2600 page (output 6932x10400, 206
MiB; 256 px, batch 1, 2 rounds per build):

| | ov0 base | ov0 ring | ov48 base | ov48 ring |
|---|---:|---:|---:|---:|
| In-page device memory in use (MiB) | 1098 | **932** | 1206 | **1040** |
| Process private bytes after pages (MiB) | 2245 | 1911 | 2222 | 2020 |
| Page time (ms), per round | 9468 / 9545 | 9489 / 9501 | 14392 / 14443 | 14428 / 14468 |

The device saving equals the computed one: 206 MiB of page against 2 x 1024
rows x 6932 x 3 B = 41 MiB of ring. Pinned staging shrinks by the same amount
(computed). Private bytes also include the output arrays and Python's
allocator, so they move more than that. Smaller pages save less:
-4 to -6 MiB for GateRV3 1x pages, -14 to -36 MiB for 2x/4x 4x-test and 2x-test
images. Page times match within 0.3% (SPAN variable: 297.5 / 298.1 vs 297.4 /
297.9 ms over 5 rounds).

### Landed: `clone_shared()` for DAT2 and FDAT (item 15, first half)

Variable tiling opens up to three edge sessions for the edge tile shapes. The
other nine CUDA families build them with `clone_shared()`, which shares the
weights and kernel module. DAT2 and FDAT had none, so each edge session
reopened the package: it uploaded a second copy of the weights and loaded the
module again. Both already kept the module, functions, weights and a cuDNN
handle in `Arc<SharedResources>`. Their `clone_shared()` shares that and gives
the edge session its own cuDNN and cuBLASLt handles, stream, events, arenas and
plans, as ESRGAN's does. The shared cuDNN handle therefore stays exclusive to
the base session, which the existing `Sync` note relies on.

| Variable tiling, fp16 | In-page device memory (MiB) | Resident after pages (MiB) | First page (s) | Page median (ms) |
|---|---:|---:|---:|---:|
| FDAT-M-2x 256 b2 ov32, 2x-test page: before | 1066 / 1064 | 192 / 190 | 3.20 / 1.90 | 1805 / 1720 |
| after | **1032 / 1032** | **158 / 158** | 1.90 / 1.90 | 1718 / 1725 |
| DAT2-4x 128 b1 ov0, 900x1350: before | 1048 / 1046 | 242 / 240 | 7.96 / 4.94 | 4572 / 4608 |
| after | **966 / 966** | **160 / 160** | 4.81 / 5.18 | 4584 / 4605 |

Two runs per build. The DAT2 medians are from 5-round runs; the first-page
times include plan-cache loads and vary. DAT2 at 128 b1 ov16 on the same image
plans no edge shape and is unchanged (902 MiB). Output (DAT2 and FDAT are not
deterministic): baseline vs baseline differs by 1 level on 0.957% (DAT2) and
2.668% (FDAT) of values; baseline vs candidate on 0.954 to 0.956% and 2.661 to
2.665%.

The rest of item 15, one activation arena shared by the base and edge sessions,
landed later; see "Shared edge-session arenas".

### Landed: one GFISRv2 cuFFT work area (§2.5)

GFISRv2 gave its R2C and C2R plans separate work areas. Both plans run on the
session's one stream, one after the other, so they now share a single buffer of
the larger size. `estimate_memory()` counts the larger size instead of the sum.

| GFISRv2-4x fp16, prepared shape | cuFFT + cuDNN workspace before (MiB) | after (MiB) |
|---|---:|---:|
| 2x3x256x97, 2x3x97x256, 1x3x250x250 | 0.0 | 0.0 |
| 2x3x256x202 | 23.7 | **11.8** |
| 1x3x512x389 | 91.2 | **45.6** |

Smooth sizes need no cuFFT work area. The halving is exact, so cuDNN scratch is
0 bytes at these shapes in fp16. Output hashes are identical before and after
in fp16 and mixed at 2x256x202, 1x512x389 and 1x256x256.

Not done: folding cuDNN scratch into the same buffer. At the measured fp16
shapes it is empty, so the saving is zero. It also grows with `ensure_scratch`,
which moves it, and the cuFFT plans and captured graph would then need new
pointers.

### Landed: FiGSR tuning searches its workspace cap (§2.5)

With `tune_convolutions=1`, `tune_conv` asked cuDNN for candidates no larger
than `conv_bytes`, the workspace of the untuned heuristic plans. It was meant to
search up to `cap` (half the free VRAM, at most 256 MiB). The limit is now
`cap`. Timing grows the workspace to the largest candidate tried, so after
tuning it is cut back to what the chosen plans need, and the variant packs that
hold its address are rebuilt. The default (untuned) path is unchanged. Old
tuned caches stay valid and keep their earlier choices.

| FiGSR-2x, tuned, 1 image | Before | After |
|---|---:|---:|
| fp16 256 / 512: workspace (MiB) | 0.0 / 8.25 | 0.0 / 8.25 |
| fp16 512 tile (ms), 3 tunings | 168.0 / 168.2 / 173.7 | 172.7 / 169.1 / 174.0 |
| mixed 256: workspace (MiB), tile (ms) | 0.0, 54.8 to 55.1 | 0.0, 54.9 |
| mixed 512: workspace (MiB) | 8.25 | **24.76** |
| mixed 512 tile (ms), cached plans, 4 alternating pairs | 210.9 / 211.1 / 211.1 / 219.9 | **208.2 / 208.2 / 208.4 / 213.3** |

The fp16 tuner picks different plans from one run to the next in both builds,
with hashes changing between runs, and shows no clear difference. Mixed 256 is
hash-identical. Mixed 512 picks the same plan set on every tuning in each build:
before (c643...) and after (31fd...). Timed from saved caches, the new set is
1.3% faster in all four pairs, for 16.5 MiB more workspace. Tuning itself can
now touch up to `cap` while it times candidates, a peak during setup only.

### Landed: batch-adaptive FDAT Gram splits (6a)

Each FDAT channel Gram was summed in 128 partial sums per batch item, so the
fp16 and mixed `fc2_gram` kernel ran 128 blocks per item. At batch 16 that is
2048 blocks with about two windows each. The kernel reads and writes the 30 MiB
partial buffer (16 x 4 heads x 128 x 960 floats, computed) once per FFN strip,
and `channel_softmax` reduces 128 partials per row. The split count is now a
kernel argument: `128 / n`, at least 8. That keeps about 128 Gram blocks in all,
the batch-1 count. FP32 keeps 128 splits: its separate Gram kernel went from
about 293 to 305 ms per batch-16 run with 8.

| FDAT-M fp16/mixed, 16x3x128x128 | Before | After |
|---|---:|---:|
| Arena, 2x fp16 / mixed (MiB) | 112.2 / 144.2 | **84.1 / 116.1** |
| Arena, 4x fp16 / mixed (MiB) | 354.2 / 482.2 | **326.1 / 454.1** |
| Batch-16 run, 2x fp16 / mixed (ms) | 97.2 / 112.8 | **79.2 / 99.5** |
| Page, 2x fp16 128 b16 (ms, 2 runs) | 1051 / 1056 | **890 / 861** |
| Page, 2x mixed 128 b16 (ms) | 1205 / 1211 | **1019 / 1005** |
| Page, 4x fp16 128 b16 (ms) | 3499 / 3483 | **3377 / 3334** |
| In-page device memory, 2x fp16 / 4x fp16 (MiB) | 942 / 1220 | **914 / 1192** |

Batch 2 saves 1.9 MiB. Batch 1 runs exactly as before (128 splits). A sweep on
FDAT-M-2x fp16 found no better rule:
- Batch 16 pages take 840 to 851 ms with 2 to 8 splits, and 866 to 905 ms with
  16 or 32.
- Batch-1 128 px tiles are fastest at 128 splits: 5.54 ms, against 5.95 ms at
  32.
- Batch 2 and 4 are flat across 32 to 64 and 8 to 32 splits.

The backlog called the change bit-exact. It is not: the FP32 sums run in a
different order. Raw-float PSNR against FP32 on 16 page tiles stays inside the
run-to-run spread:

| PSNR vs FP32 (dB), 2 runs | Before | After |
|---|---:|---:|
| FDAT-M-2x fp16 / mixed | 72.291, 72.299 / 76.315, 76.319 | 72.255, 72.312 / 76.328, 76.329 |
| FDAT-M-4x fp16 / mixed | 69.650, 69.534 / 74.833, 74.825 | 69.578, 69.570 / 74.860, 74.835 |

HIP and Vulkan keep 128 splits in their own kernels. Not measured: GPUs with
more SMs, where 128 blocks at batch 16 may be too few. The code carries a
`shortcut:` note to scale by SM count there.

**Balanced upsample strips, rejected.** `[16, 16]` instead of `[23, 9]` shrinks
the upsample ring, but the arena is unchanged at every measured shape (1x256,
2x256, 1x512, 16x128, 16x256): the trunk sets the peak. Tile times, alternating
builds three times:
- fp16 at batch 1 and batch 16: no difference.
- mixed at batch 16: 95.3 to 96.0 ms before, 96.8 to 97.9 ms after.

### Rejected (item 2)

- **NVML handle cache**: the lookup it removes costs 0.9 us.
- **`CudaEvent` pool**: 1.5 us per pair, two pairs per strip.
- **Cached tiler arena**: implemented, measured, reverted. It saves one
  allocation per page (~0.9 ms of a 520 ms GateRV3 page, 0.17%; A/B within
  noise) but keeps the arena resident between pages: +18 MiB for GateRV3, about
  150 MiB or more for 4x pages.
- **Pinned staging reuse for raw FP32 pages**: same trade at ~250 us/MiB, and
  the kept buffer would be up to 1.6 GiB of pinned RAM for a 4x 4K page. Raw
  output is a benchmark path.

### Other findings

- GateRV2 CUDA failed every `run` and `run_tiled` with `cuLaunchKernel:
  invalid argument`, in 0.2.0 and 0.2.1 too. Fixed; see the next section.
- DAT2 and FDAT CUDA FP16 are not deterministic run to run (±1 LSB on 0.9-2.4%
  of u8 values).
- `estimate_tiled_memory` still counts the tile buffers, so for graph sessions
  it overestimates by the amounts above (safe direction).

## Phase 2: GateRV3 quick fixes (item 5)

Workload (AGENTS.md baseline): `samples/input/page-00{1,5,9}.png`, 128 px tiles
without overlap (176 per page, 528 total), batch 16, replicate-padded edges as
in `scripts/benchmark.py`. Reference: Torch CUDA FP32 on the same tiles. Batch-16
time is `run()` wall time per page summed over the 3 pages, including host
copies. Batch-1 latency times all 528 tiles, each in its own synchronized
`run()` on a separate batch-1 session. Per-image results, per-tile latencies
with coordinates, and renders: `output/cuda-fp16-mixed/phase2/`.

### Landed: strided 48->32 1x1 dispatch (5a)

The C++ runtime ran the level-0 `fc2` 1x1 convolutions (48->32, reading 48 of the
96 channels per pixel of the in-place inception buffer, `ld_in = 96`) with
`strided_conv1x1_48_32[_16]`; the Rust port kept the kernels and their launch
code but dropped the selection, so they went to cuBLASLt. `plan.rs` selects them
again under the C++ condition. A debug build confirmed 4 sites (ops 49, 59, 385,
395). FP32 sessions resolve without in-place inception, so `ld_in` is never 96
there.

Output is bit-identical to the cuBLASLt path in FP16 and mixed: identical PNGs
and raw-float values, and identical `run_tiled` page hashes for even, overlap
16, variable, mixed, and 256 px batch 4 tiling.

| Precision | Image | PSNR vs FP32 (dB) | SSIMULACRA2 |
|---|---|---:|---:|
| FP16 | page-001 / 005 / 009 | 71.826 / 71.760 / 71.204 | 94.107 / 90.759 / 90.929 |
| Mixed | page-001 / 005 / 009 | 76.257 / 87.208 / 81.372 | 94.385 / 91.038 / 91.407 |

(Same values in both builds.)

Speed, medians over 3 interleaved process pairs (each pair: 3 batch-16 rounds,
528 batch-1 tiles):

| | Baseline | Candidate | Change |
|---|---:|---:|---:|
| FP16 batch-1 tile latency, median of samples | 4.031 ms | 3.970 ms | -1.5% |
| FP16 batch-1 tile latency, mean of samples | 4.324 ms | 4.090 ms | -5.4% |
| FP16 batch-16, 528 tiles | 1635 ms (323 tiles/s) | 1618 ms (326 tiles/s) | -1.0% |
| Mixed batch-1 tile latency, median of samples | 4.428 ms | 4.406 ms | -0.5% |
| Mixed batch-1 tile latency, mean of samples | 4.552 ms | 4.548 ms | -0.1% |
| Mixed batch-16, 528 tiles | 1875 ms (282 tiles/s) | 1841 ms (287 tiles/s) | -1.8% |

Per-run batch-1 means: FP16 4.324 / 4.144 / 4.350 -> 4.090 / 4.296 / 4.084 ms,
mixed 5.206 / 4.531 / 4.552 -> 5.015 / 4.458 / 4.548 ms. The means swing with a
few slow outlier tiles per run, so the -5.4% is not a claim; the median is.

Batch-16 per image (each 2000x1404 = 2.808 MPx, 176 tiles; median of runs):

| Precision | Image | Baseline ms (MPx/s) | Candidate ms (MPx/s) |
|---|---|---:|---:|
| FP16 | page-001 | 547 (5.135) | 536 (5.243) |
| FP16 | page-005 | 542 (5.177) | 537 (5.228) |
| FP16 | page-009 | 546 (5.141) | 536 (5.237) |
| Mixed | page-001 | 626 (4.484) | 618 (4.547) |
| Mixed | page-005 | 632 (4.447) | 612 (4.586) |
| Mixed | page-009 | 625 (4.491) | 613 (4.580) |

The FP16 batch-1 median was lower in all 5 pairs run (two earlier pairs: 4.018,
4.019 vs 3.978, 3.971 ms); the other rows are inside the host's drift. Four
small convolutions out of ~140, so a ~1% effect is the expected size. Plan
setup time is unchanged with a warm plan cache.

### Rejected: skipping fused conv3x3 output slots (5b)

Implemented in `resolve_with`: the 18 level-0 32-channel 3x3 convs fused with
SiLU/Span never write their output, so their arena slots were skipped (input
lifetime extended through the fused op). The arena stayed the same size at
every shape tried:

| Shape (n x tile) | 1x128 | 4x128 | 16x128 | 1x256 | 4x256 | 1x512 | 1x1024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Activations, both builds (MiB) | 6 | 24 | 96 | 24 | 96 | 96 | 384 |

The arena peak is set elsewhere (the 96-channel inception tensors); the
one-op-lived conv outputs already sat in gaps. The backlog's -16 to -24 MiB does
not happen for this checkpoint, so the extra lifetime rule was reverted.

Latent: `strided_conv1x1_48_32_impl` (`kernels.cu:960`) indexes `x + p * ld_in`
in 32-bit `int`, like `concat_conv1x1_32_impl`. With `ld_in = 96` it overflows
past ~22.4M pixels per launch (batch x height x width), far above any tile batch.
Cast to `size_t` when the kernel is next edited.

## GateRV2 CUDA launch fix

**Cause.** `KernelFn` indexes `KERNEL_NAMES` (the loaded `CUfunction`s), but
`10a95df` (before v0.2.0) removed `weights_to_half` (index 4) from the table
and left the enum's explicit discriminants, which still skip 4. Every kernel
from `NormCopy` on launched the next table entry: the first mismatch to fail,
`PoolProject`, launched `inception_gate` with `pool_project`'s 8 parameters,
and `ShuffleConcat` (21) had a null handle. Found by logging the failing call
site, grid and block (`(n, 4, 1)` x 256 = `pool_project`).

**Fix.** Default discriminants (the variants were already in table order), the
function array sized by `KERNEL_NAMES.len()`, and a compile-time assert that the
last variant is the table's last entry. HIP and Vulkan look kernels up by name
and were unaffected.

**Check.** `scripts/benchmark_architectures.py gaterv2` (Watanare pages 085 and
086, 128 px, batch 16, 630 tiles; reference eager CUDA FP32; results in
`output/cuda-fp16-mixed/gaterv2-fix/`):

| Precision | Raw PSNR (dB) | SSIMULACRA2 mean / min | Batch-16 s | Mean batch-1 tile ms | Last working CUDA run (`handoff-gaterv2.md`) |
|---|---:|---:|---:|---:|---|
| FP16 | 73.846 | 90.436 / 90.131 | 1.751 | 4.165 | 73.845 dB, 90.411 / 90.164 |
| Mixed | 77.922 | 90.569 / 90.374 | 1.997 | 4.313 | 77.920 dB, 90.541 / 90.285 |

PSNR is within 0.002 dB of the last working build; the stress cases
(rectangular 65x79 and 128x160 tiles, distinct-batch) pass. `run_tiled` gives
identical page hashes for even, variable and no-graph tiling. Batch 1 and 4
differ from batch 16 by at most 1 u8 level on 1.3-2.0% of values, while two
batch-16 runs are identical: per-shape plan choice, not a launch error.

## Phase 3: FP16 fidelity

### GateRV3

Same workload and harness as phase 2. FP16 sessions take and return `float16`,
so their ceiling is not the mixed result. Running the mixed session with its
input and output rounded to FP16 gives that ceiling:

| Page | FP16 before | FP16 after | Mixed with FP16 I/O | Mixed | FP32 reference rounded to FP16 |
|---|---:|---:|---:|---:|---:|
| page-001 | 71.826 | **74.097** | 74.215 | 76.257 | 79.523 |
| page-005 | 71.760 | **78.495** | 78.555 | 87.208 | 79.780 |
| page-009 | 71.204 | **74.724** | 74.779 | 81.372 | 77.283 |

(Raw-float PSNR in dB against Torch CUDA FP32, peak 1.) The FP16 result is now
within 0.12 dB of that ceiling on every page.

**Where the error was.** A diagnostic build (not committed) switched one
category at a time to its mixed kernel inside an FP16 session. Before the
gamma fix, every category moved PSNR by at most 0.3 dB, and all of them
together (mask 255) only reached 72.07 / 71.97 / 71.55 dB. The remaining term
was the output tail: `rgb16` computed `gamma * input + residual` with gamma
rounded to FP16. This checkpoint's gamma is 1.00223 / 1.00023 / 1.00094, where
an FP16 step is 2^-10, so rounding moves it by -2.77e-4 / -2.30e-4 / +3.8e-5.
On white pixels (input ~1) that is a constant colour offset, a 73.7 dB ceiling
by itself. With FP32 gamma, the categories measured:

| Switched to the mixed path (FP32 gamma in all rows) | page-001 | page-005 | page-009 |
|---|---:|---:|---:|
| Nothing | 73.839 | 77.940 | 74.125 |
| cuBLASLt 1x1 GEMMs: FP32 compute | +0.024 | +0.016 | +0.005 |
| cuDNN convolutions: FP32 compute | +0.286 | +0.565 | +0.606 |
| ...only the 8-channel RGB stem and tail | +0.258 | +0.555 | +0.599 |
| RMSNorm (`rms16`, `*_norm16`) | +0.010 | +0.014 | +0.014 |
| Spatial pooling (`mean_partial16`, `mean_project16_split`, FP16 partials) | -0.003 | 0.000 | 0.000 |
| Local gate / inception | +0.019 | +0.015 | 0.000 |
| 64-token attention (`attend<float>`) | 0.000 | 0.000 | 0.000 |
| Elementwise (bias, skips, SiLU, span gate, depthwise, gate, add) | +0.001 | +0.001 | -0.003 |
| Custom concat / strided 1x1 (`_16`, half accumulation) | -0.005 | +0.010 | +0.006 |
| All of the above | +0.376 | +0.615 | +0.654 |

The backlog's GateRV3 causes (FP16 RMSNorm, pooling, attention) measure under
0.03 dB each and stay FP16.

**Landed (default on, FP16 sessions only):**

- `rgb16` reads the FP32 gamma the schedule already stores (mixed's `rgb` used
  it) and does the FMA in FP32.
- The two cuDNN bookend convolutions (8->32 stem, 32->8 tail) use FP32 compute.
  The other cuDNN convolutions keep FP16 compute: all of them in FP32 cost +4.0%
  batch-16 for +0.007 to +0.028 dB over the bookends alone.

Mixed output is bit-identical (same PNGs). FP32 sessions do not reach either
changed line (`fp16` is false there; not re-run). `run_tiled` FP16 pages hash
the same for even, variable and no-graph tiling; overlap 16 and 120 px (padded)
batch-4 tiling run. The kernel image changed, so old plan caches do not match.

| Page | SSIMULACRA2 before | after | mixed |
|---|---:|---:|---:|
| page-001 | 94.107 | 94.241 | 94.385 |
| page-005 | 90.759 | 90.736 | 91.038 |
| page-009 | 90.929 | 91.217 | 91.407 |

Speed, 6 interleaved process pairs (FP16):

| | Before | After |
|---|---:|---:|
| Batch-16, 528 tiles, median of runs | 1646 ms (321 tiles/s) | 1575 ms (335 tiles/s) |
| Batch-16 per image, MPx/s (001 / 005 / 009) | 5.136 / 5.162 / 5.051 | 5.349 / 5.332 / 5.339 |
| Batch-1 tile latency, median of samples | 3.984 ms | 4.090 ms |
| Batch-1 tile latency, mean of samples | 4.054 ms | 4.284 ms |

Per-run batch-1 medians: 4.092 / 3.993 / 4.554 / 3.941 / 3.961 / 3.976 ->
4.319 / 4.051 / 4.219 / 4.129 / 4.022 / 4.025 ms; 4 more pairs with the GPU
otherwise idle gave paired differences of +0.70 / -0.28 / +0.28 / +0.08 ms.
Wall-clock cannot resolve this on this host, so the kernels were timed with
Nsight Systems (`nsys profile -t cuda --cuda-graph-trace=node`, 320 batch-1
runs of one 128 px tile per build):

| Kernel, GPU time per batch-1 tile | Before | After |
|---|---:|---:|
| Stem 8->32 conv (cuDNN `..._128x16x32`, now `f16f32`) | 18.28 us | 21.08 us |
| Tail 32->8 conv (cuDNN `..._128x32x64`, now `f16f32`) | 10.12 us | 13.55 us |
| `rgb16` | 2.61 us | 2.65 us |
| All kernels | 3802 us | 3960 us |
| ...of which cuBLASLt GEMMs (code unchanged) | 1218 us | 1275 us |

The change costs ~6.3 us per batch-1 tile (0.17%). The rest of the 158 us gap
is GEMM algorithm choice: each build tuned its own plan cache (the kernel
image is in the cache key) and picked different cuBLASLt kernels for code this
change does not touch. Plan tuning, not the fix, is the batch-1 variance
between builds; it deserves its own look (stable tie-breaking, item §2.5). The
batch-16 gain is inside the drift and not claimed. Some runs failed to load
while another program held ~2.7 GiB of the 4 GiB GPU; they were re-run.

### DAT2

Workload: `scripts/benchmark_dat2.py` (`samples/4x-test`, 4 images, 96
white-padded 256 px tiles at batch 1, each tile its own synchronized call);
reference Torch CUDA FP32 (`output/cuda-fp16-mixed/dat2/batch-1/fp32`). Valid
reports are the `*-ok` folders; the `native-*-p3c` / `native-*-d2c` folders
without `-ok` both ran the candidate (see the note at the end).

**Where the error was.** FP16 sessions ran every cuDNN 3x3 convolution with
FP16 compute (`plan.rs`). A diagnostic build (not committed) switched each
convolution class to FP32 compute; raw pooled PSNR (dB), one run each with a
fresh plan cache:

| FP32 compute on | Pooled | 001 / 002 / 004 / 005 |
|---|---:|---|
| Nothing (current FP16) | 62.770 | 63.088 / 62.302 / 62.574 / 63.175 |
| `conv_first` (8->192) | 62.269 | 62.858 / 61.415 / 62.223 / 62.735 |
| body: 6 group convs + `conv_after` (192->192) | 62.855 | 63.204 / 62.383 / 62.569 / 63.340 |
| `before_up` (192->64) | 64.319 | 64.552 / 64.172 / 63.836 / 64.776 |
| `up0`, `up1` (64->256) | 62.917 | 63.218 / 62.484 / 62.736 / 63.282 |
| `last_w` (64->8) | 65.162 | 65.454 / 64.794 / 64.866 / 65.588 |
| `before_up` + `last_w` | 68.012 | 68.522 / 68.155 / 66.920 / 68.679 |
| `before_up` + up + `last_w` | **69.171** | 69.653 / 69.668 / 68.061 / 69.524 |
| all but `conv_first` | 69.853 | 70.148 / 70.094 / 69.021 / 70.270 |
| all | 69.016 | 69.164 / 69.168 / 68.489 / 69.292 |
| (mixed, for scale) | 73.484 | 73.445 / 73.749 / 72.918 / 73.887 |

The errors add, so single classes understate their share. FP32 compute on
`conv_first` lowers PSNR on all four images, alone and combined, so it stays
FP16. The backlog's `group_conv` suspicion: the body convs give +0.7 dB only
once the tail is fixed.

Cost (sum of 96 batch-1 calls, 3 interleaved rounds, against "nothing"):
`before_up` + `last_w` +0.2 to +0.6%; + up convs +1.6 / +1.6 / +1.6%;
+ body convs +5.3 / +5.4 / +5.4%.

**Landed.** FP16 sessions use FP32 compute on `before_up`, `up0`/`up1` and
`last_w` (default; under the 1-2% bar). `conv_first` and the 192-channel body
convs keep FP16 compute. `PLAN_SCHEMA` 2 -> 3: the change is plan-only, so the
kernel image hash would not invalidate old FP16-compute plans.

**Rejected:** FP32 compute on the body convs too (tested as a `fp32_accum`
kernel option): +0.68 dB pooled for +3.6 to +4.4% batch-1 time, not worth an
option.

| | FP16 before | FP16 after | FP16 + body convs FP32 (rejected) | Mixed |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 62.763 | **69.174** | 69.855 | 73.477 |
| Raw PSNR 001 / 002 / 004 / 005 | 63.088 / 62.289 / 62.563 / 63.176 | 69.664 / 69.677 / 68.054 / 69.525 | 70.159 / 70.086 / 69.029 / 70.270 | 73.454 / 73.729 / 72.905 / 73.885 |
| SSIMULACRA2 mean / min | 87.196 / 86.177 | 87.324 / 86.323 | - | 87.542 / 86.539 |
| SSIMULACRA2 001 / 002 / 004 / 005 | 87.51 / 88.82 / 86.28 / 86.18 | 87.68 / 88.85 / 86.45 / 86.32 | - | 87.88 / 89.13 / 86.61 / 86.54 |
| Batch-1 tile latency, mean / median (ms) | 226.66 / 225.67 | 230.76 / 229.58 | +3.6 to +4.4% over "after" | 280.10 / 278.78 |
| Input MPx/s, all / per image | 0.2234 / 0.2235, 0.2231, 0.2231, 0.2237 | 0.2194 / 0.2198, 0.2196, 0.2190, 0.2192 | - | 0.1807 |
| VRAM above background (MiB) | 158 | 158 | - | 206 |

(Rejected column: `d2abl.py`-style run with the same tiling, 3 interleaved
rounds; PSNR is the same computation.) Mixed with the candidate: 73.482 dB,
87.506 / 86.525, i.e. unchanged within DAT2's run-to-run noise; mixed code
paths are untouched. FP16 is still 18% faster than mixed per tile.

`run_tiled` (128 px, batch 2, overlap 16, image_001): runs; candidate pages
differ from baseline by at most 1 u8 level on 2.55% of values (two baseline
runs: identical); page time 5557 / 5573 -> 5655 ms.

Note: `scripts/benchmark_dat2.py` imports `scripts/benchmark.py`, which puts
the repo's `src/` first on `sys.path`, so `PYTHONPATH` does not select the
build. The baseline was run by swapping `src/pemulih_gambar/_native.pyd`.

### FDAT

Workload: `scripts/benchmark_esrgan.py fdat-m-2x` (`samples/2x-test`, 3 images,
256 px tiles at batch 1, overlap 32, even tiling, centered blending; each tile
its own synchronized call); reference Torch CUDA FP32
(`output/cuda-fp16-mixed/fdat/fdat-m-2x/batch-1/fp32`). Builds were swapped
through `src/pemulih_gambar/_native.pyd` (the script imports `src/` first).

FP16 sessions already ran the RGB tail (`cout <= 8`) with FP32 compute; the
other two cuDNN convolutions, `conv_first` (16 packed lanes -> slots) and the
body (slots -> slots: group convs and `conv_after`), used FP16 compute. The
upsampler is custom kernels in FP16/mixed. Diagnostic build, raw pooled PSNR:

| FP32 compute on | Raw PSNR (dB) | SSIMULACRA2 mean / min | Batch-1 mean (ms) |
|---|---:|---:|---:|
| Tail only (current) | 68.748 | 88.942 / 87.629 | 19.92 |
| + `conv_first` | 70.381 | 88.993 / 87.809 | 19.72 |
| + body | 68.909 | 88.976 / 87.788 | 20.43 |
| + both | 70.617 | 89.012 / 87.819 | 20.54 |
| (mixed) | 74.620 | 89.157 | 23.52 |

Unlike DAT2, FP32 compute on `conv_first` helps here. Timing, current vs
`+ conv_first`, 3 interleaved `--timing-only` pairs (batch-1 mean / median ms):
19.723 / 19.424 vs 19.645 / 19.367; 19.801 / 19.515 vs 19.745 / 19.436;
19.882 / 19.629 vs 19.827 / 19.490. No cost (-0.3%, inside drift).

**Landed:** FP16 sessions use FP32 compute on convolutions with `cin <= 16`
(only `conv_first`: `in_lanes` is the input channels rounded up to 8, i.e. 8 or
16; the body has `32 x heads` slots). `PLAN_SCHEMA` 1 -> 2 (plan-only change).
**Rejected:** body convs in FP32 (+0.24 dB on top for +4%).

| | Baseline run 1 | Baseline run 2 | Candidate run 1 | Candidate run 2 |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 68.749 | 68.751 | **70.381** | 70.381 |
| Raw PSNR per image (dB) | 68.40 / 69.86 / 68.20 | 68.40 / 69.86 / 68.20 | 69.92 / 71.41 / 69.99 | 69.92 / 71.41 / 69.99 |
| SSIMULACRA2 mean / min | 88.952 / 87.715 | 88.891 / 87.662 | 89.006 / 87.800 | 88.948 / 87.767 |
| Batch-1 tile latency mean / median (ms) | 20.00 / 19.41 | 19.67 / 19.41 | 19.95 / 19.57 | 19.77 / 19.41 |
| Input MPx/s | 2.382 | 2.423 | 2.388 | 2.411 |

SSIMULACRA2 moves +0.06, the size of the baseline's own run-to-run spread.
Mixed and FP32 sessions do not reach the changed line. `run_tiled` (256 px,
overlap 32, first 2x-test image): runs; pages differ from baseline by up to 3
u8 levels on 5.0% of values.

FDAT-M 4x (`fdat-m-4x`, IllustrationJaNai V3detail, `samples/4x-test`, 4
images, 256 px batch 1, overlap 32; `in_lanes = 8`), build before the fix vs
after, each on its own fresh plan cache:

| | Before | After |
|---|---:|---:|
| Raw PSNR, pooled (dB) | 66.272 | **67.086** |
| Raw PSNR per image (dB) | 67.31 / 67.64 / 63.75 / 67.86 | 68.53 / 68.52 / 64.58 / 68.14 |
| SSIMULACRA2 mean / min | 87.368 / 86.201 | 87.350 / 86.082 |
| SSIMULACRA2 per image | 87.69 / 88.98 / 86.20 / 86.60 | 87.68 / 88.98 / 86.08 / 86.66 |
| Batch-1 tile latency mean (ms), per round | 76.98 / 76.23 / 76.32 | 76.96 / 76.30 / 76.42 |
| Peak page VRAM above background (MiB) | 100 | 100 |

PSNR rises on every image; SSIMULACRA2 moves -0.12 on image 3, inside the
separately-tuned-cache spread measured under MoSR.

### MoESR

Workload: `scripts/benchmark_architectures.py moesr` (`samples/mscale`, 3 pages,
256 px tiles, batch 2; batch-1 latency per tile in its own call); reference
Torch CUDA FP32 (`output/cuda-fp16-mixed/moesr/moesr/batch-2/fp32`). Builds
swapped through `src/pemulih_gambar/_native.pyd`.

With the default `fused_gate=1`, FP16 sessions have four cuDNN convolutions,
all with FP16 compute: `first` (8 RGB lanes -> 64), `reduce` (64 -> 16),
`expand` (64 -> 256, half resolution) and `last` (64 -> 48). Diagnostic build:

| FP32 compute on | Raw PSNR (dB) | SSIMULACRA2 mean / min | Batch-1 mean (ms) |
|---|---:|---:|---:|
| Nothing (current) | 60.254 | 86.237 / 85.616 | 91.31 |
| `first` | 60.370 | 86.238 / 85.485 | 91.19 |
| `reduce` | 60.279 | 86.262 / 85.649 | 91.18 |
| `expand` | 60.271 | 86.317 / 85.711 | 92.42 |
| `last` | 64.524 | 87.223 / 86.978 | 91.22 |
| `first` + `last` | **64.946** | 87.202 / 87.019 | 91.45 |
| all four | 65.070 | 87.221 / 87.097 | 92.88 |
| (mixed) | 68.215 | 87.287 | 146.95 |

**Landed:** FP32 compute on `first` and `last` in FP16 sessions; `PLAN_SCHEMA`
7 -> 8. Timing, 3 interleaved `--timing-only` pairs (batch-2 s; batch-1 mean
ms): 6.339 / 90.98 -> 6.399 / 91.51; 6.435 / 91.35 -> 6.407 / 91.68;
6.400 / 91.70 -> 6.414 / 91.70. About +0.3%.

**Rejected:** `reduce` + `expand` in FP32 too (+0.12 dB for +1.6%); a single
FP32 rounding in `expand_residual_add_nhwc` instead of `__hadd` after a rounded
sum (the backlog's double rounding): +0.001 dB FP16, +0.012 dB mixed, and it
would also change mixed and HIP output.

| | FP16 before | FP16 after | Mixed |
|---|---:|---:|---:|
| Raw PSNR, pooled (dB) | 60.254 | **64.946** | 68.215 |
| Raw PSNR page 003 / 004 / 005 | 60.89 / 59.64 / 60.33 | 66.39 / 63.67 / 65.21 | - |
| SSIMULACRA2 mean / min | 86.237 / 85.616 | 87.202 / 87.019 | 87.287 |
| SSIMULACRA2 page 003 / 004 / 005 | 86.62 / 86.48 / 85.62 | 87.41 / 87.02 / 87.18 | - |

Mixed with the candidate: 68.214 dB (code path untouched). FP16 is still ~38%
faster per tile than mixed. `run_tiled` (256 px, batch 2, image_001): runs;
4.2% of values change, almost all by 1 level. A 70x80 input-pixel patch of
high-contrast noise texture differs by up to 255 in every precision pair
(baseline, candidate and mixed all render it chaotically); against mixed, the
candidate has fewer values off by 16+ (0.034% vs 0.038% for the baseline).

### SPAN

Workload: `scripts/benchmark_esrgan.py span-2x` (`samples/2x-test`, 3 images,
256 px tiles, batch 1, overlap 32); reference Torch CUDA FP32
(`output/cuda-fp16-mixed/span/span-2x/batch-1/fp32`).

SPAN runs custom convolution kernels, not cuDNN, so there is no plan to key.
`conv_rgb` and the tail already accumulate in FP32 in every session. In FP16
sessions `conv_silu`, `conv_gate` and `conv_mix` (the 3x3 `conv_2` plus the
three 1x1 `conv_cat` inputs, right before the tail) accumulate in FP16. Each
has an FP32-accumulating variant used by mixed sessions; the diagnostic build
swapped them one at a time:

| FP32 accumulation on | Raw PSNR (dB) | Per image (dB) | SSIMULACRA2 mean / min | Batch-1 mean / median (ms) |
|---|---:|---|---:|---:|
| Nothing (current) | 69.517 | 69.97 / 70.70 / 68.30 | 89.035 / 87.897 | 3.982 / 3.945 |
| `conv_mix` | 71.627 | 71.61 / 72.29 / 71.09 | 89.108 / 87.968 | 4.125 / 4.092 |
| `conv_silu` | 70.355 | 70.93 / 71.26 / 69.22 | 89.038 / 87.936 | 5.117 / 4.936 |
| `conv_gate` | 69.823 | 70.13 / 70.97 / 68.73 | 89.065 / 87.914 | 4.404 / 4.232 |
| `conv_silu` + `conv_gate` | 70.566 | 71.19 / 71.55 / 69.35 | 89.020 / 87.881 | 5.328 / 5.067 |
| all three | 73.185 | 73.34 / 73.59 / 72.70 | 89.119 / 88.005 | 5.572 / 5.149 |
| (mixed) | 75.773 | | 89.174 | 5.89 |

`conv_mix` is the only cheap candidate. Interleaved `--timing-only` pairs
(batch-1 mean / median ms, MPx/s): 3.821 / 3.698 / 12.471 vs 3.883 / 3.739 /
12.271; 3.867 / 3.749 / 12.321 vs 3.950 / 3.817 / 12.062; 3.821 / 3.714 /
12.469 vs 3.917 / 3.770 / 12.165. That is +1.6 to +2.5% latency, -1.6 to -2.4%
throughput. Nsight Systems, 320 batch-1 256 px tiles: `conv_mix_f16` 232.8 us
vs `conv_mix_f32` 315.4 us per tile, +82.6 us = **+2.7%** of the 3049 us GPU
time per tile.

**Rejected:** +2.1 dB (SSIMULACRA2 +0.07) for +2.7% is past the ~1-2%
default bar used for DAT2 (+6.4 dB, +1.8%) and MoESR (+4.7 dB, +0.3%), and
too small to justify an opt-in. (It would be one line: select
`KernelFn::ConvMixF32` in `forward_half` for FP16 too.) Also rejected: `conv_silu`
(+0.8 dB, +28%) and `conv_gate` (+0.3 dB, +11%).

### FiGSR

Workload: `scripts/benchmark_architectures.py figsr` (`samples/2x-test`, 3
images, 256 px tiles, batch 1); reference Torch CUDA FP32
(`output/cuda-fp16-mixed/figsr/figsr/batch-1/fp32`). FiGSR does not tune or
cache plans by default (`tune_convolutions=0`), so every run picks plans from
cuDNN heuristics and repeated runs are bit-identical.

Default FiGSR (no fusion options) runs every convolution through cuDNN, with
FP16 compute in FP16 sessions. Its custom kernels also round each pointwise
step to FP16 when `fp16` is set (`round_half(..., fp16)`), and pass FP32 sums
otherwise. Diagnostic builds:

| FP32 compute on | Raw PSNR (dB) | Per image (dB) | SSIMULACRA2 mean / min |
|---|---:|---|---:|
| Nothing (current) | 62.862 | 62.28 / 63.26 / 63.10 | 88.311 / 87.056 |
| `head` (8 -> 32) | 62.947 | 62.44 / 63.34 / 63.11 | 88.296 / 87.135 |
| `tail` (32 -> 16) | 63.353 | 62.74 / 63.72 / 63.66 | 88.316 / 87.155 |
| `end` (32 -> 32) | 62.865 | | 88.329 / 87.100 |
| `combine` (96 -> 32, 1x1) | 62.872 | | 88.366 / 87.190 |
| body `expand` (32 -> 160) | 64.271 | 64.06 / 64.60 / 64.17 | 88.401 / 87.201 |
| spatial (13x13, 1x17, 17x1) | 62.824 | | 88.306 / 87.042 |
| body `project` (80 -> 32) | 63.117 | 62.50 / 63.51 / 63.40 | 88.395 / 87.166 |
| spectral `fpe`/`fdc` | 62.772 | | 88.298 / 87.009 |
| `head` + `tail` | **63.449** | 62.92 / 63.81 / 63.67 | 88.332 / 87.147 |
| `head` + `tail` + `project` | 63.705 | 63.07 / 64.06 / 64.04 | 88.388 / 87.176 |
| all convolutions | 65.791 | 65.64 / 66.02 / 65.73 | 88.423 / 87.302 |
| (mixed) | 68.055 | | 88.761 |

Kernel changes, tested on top of the same build:

| Change | Alone (dB) | With FP32 `head` + `tail` (dB) |
|---|---:|---:|
| `normalize` without intermediate `round_half` (backlog item) | 62.901 | 63.564 |
| every custom kernel except pack/shuffle given `fp16 = 0` (mixed pointwise math) | 62.939 | 63.635 |

The rounding the backlog points at is worth <= 0.2 dB. The gap to mixed is
mostly cuDNN FP16 compute in the body (`expand` +1.4 dB), plus FP16 I/O.

Cost, Nsight Systems (320 batch-1 256 px tiles, two repeats; totals drift
~1.5% between repeats, so the cost is the sum over kernels whose launch count
changed): `head` + `tail` **+32 / +136 us** of 44,500 us per tile
(+0.07% / +0.31%); adding `project` +446 / +450 us (+1.0%). Batch-1 latency
with the diagnostic build: `expand` +15%, spatial +13%, all +31%.

**Landed:** FP32 compute on `head` and `tail` in FP16 sessions; `PLAN_SCHEMA`
1 -> 2 (affects `tune_convolutions=1` caches). **Rejected:** `project` (+0.26
dB for +1.0%), `expand` (+1.4 dB for +15%), the `normalize` and pointwise
rounding removals (<= +0.2 dB).

| | Baseline run 1 | Baseline run 2 | Candidate run 1 | Candidate run 2 |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 62.862 | 62.862 | **63.449** | 63.449 |
| Raw PSNR per image (dB) | 62.28 / 63.26 / 63.10 | same | 62.92 / 63.81 / 63.67 | same |
| SSIMULACRA2 mean / min | 88.311 / 87.056 | same | 88.332 / 87.147 | same |
| SSIMULACRA2 per image | 87.06 / 89.04 / 88.84 | same | 87.15 / 89.03 / 88.82 | same |
| Batch-1 tile latency mean / median (ms) | 44.49 / 44.22 | 44.41 / 44.19 | 44.58 / 44.22 | 44.44 / 44.32 |
| Input MPx/s | 1.2746 | 1.2767 | 1.2721 | 1.2759 |

Mixed with the candidate: 68.055 dB (unchanged). `run_tiled` (256 px, overlap
32, first 2x-test image): runs, 4225 vs 4229 ms; 7.9% of values change, 99.3%
of those by one level, 0.001% by 8+. `tune_convolutions=1`: first session
misses and writes the cache, second hits.

### MoSR

Workload: `scripts/benchmark_architectures.py mosr` (`samples/4x-test`, 4
images, 512 px tiles, batch 1); reference Torch CUDA FP32
(`output/cuda-fp16-mixed/mosr/mosr/batch-1/fp32`). Each build kept its own
tuned plan cache across its runs.

FP16 sessions planned every cuDNN convolution with FP16 compute: stem
`8:64:3`, RGB shortcut `8:64:1`, block `64:128:3`, `128:64:3`, `64:64:1`,
post-body `64:64:3`, and the GPS tail `64:384:3` (8 ensemble heads x 48
lanes, averaged afterwards). Diagnostic build (`cin:cout:k` forced to FP32):

| FP32 compute on | Raw PSNR (dB) | Per image (dB) | SSIMULACRA2 mean / min | Batch-1 mean (ms) |
|---|---:|---|---:|---:|
| Nothing (current) | 64.582 | 65.67 / 65.11 / 62.59 / 65.82 | 87.208 / 86.045 | 147.98 |
| stem `8:64:3` | 64.720 | | 87.189 / 86.001 | 149.06 |
| shortcut `8:64:1` | 64.582 | | 87.245 / 86.176 | 148.91 |
| tail `64:384:3` | 65.734 | 67.00 / 66.47 / 63.25 / 67.68 | 87.256 / 86.109 | 151.89 |
| post-body `64:64:3` | 64.664 | | 87.231 / 86.145 | 149.04 |
| block convs | 64.779 | | 87.258 / 86.031 | 150.78 |
| stem + shortcut + tail | 65.928 | | 87.254 / 86.066 | 151.73 |
| all | 66.511 | | 87.239 / 86.091 | 155.23 |
| (mixed) | 69.853 | | 87.288 | 227.08 |

Nsight Systems (120 batch-1 512 px tiles, warm caches, two repeats): the FP32
`64:384:3` tail is 9.0 ms vs 4.8 ms per tile, **+2.95%** of GPU time. Over the
bar, like SPAN.

`fold_gps=1` (opt-in, saves ~44 MiB) pre-averages the 8 heads into one
`64:48:3` tail. The MoSR handoff measured it at -3 to -3.9 dB in FP16, because
the 8 heads cancel FP16 rounding noise; here, 61.124 dB. With FP32 compute on
the folded tail it is 65.321 dB, faster than the unfolded FP16 tail and closer
to FP32 than the current default.

**Landed:** FP16 sessions default to `fold_gps=1` (mixed stays `0`; FP32 never
folds), and the folded tail (`k = 3`, `cin = d`, `cout = lanes(3 s^2)`) keeps
FP32 compute. The saved-plan fallback marker compares against the intended
compute type, so the FP32 tail is not counted in `fp16_fallback_plans` (0 on
cache miss and hit). `PLAN_SCHEMA` 5 -> 6: existing `fold_gps=1` FP16 caches
hold an FP16-compute tail plan. On 4x models with `d = 48` the folded tail
shape equals the post-body `48:48:3` conv, which then also runs FP32
(not measured: the local 4x MoSR checkpoints are d = 64 GPS, and the d = 48
MoSR-T is 2x DySample, where `fold_gps` never applies). An extra FP32 3x3 at
d = 48 only costs time, not fidelity.

| | Baseline run 1 | Baseline run 2 | Candidate run 1 | Candidate run 2 |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 64.576 | 64.576 | **65.321** | 65.321 |
| Raw PSNR per image (dB) | 65.63 / 65.08 / 62.57 / 65.90 | same | 66.48 / 65.94 / 63.01 / 67.09 | same |
| SSIMULACRA2 mean / min | 87.229 / 86.112 | same | 87.211 / 85.981 | same |
| SSIMULACRA2 per image | 87.53 / 88.69 / 86.11 / 86.59 | same | 87.53 / 88.74 / 85.98 / 86.60 | same |
| Batch-1 tile latency mean / median (ms) | 145.81 / 143.16 | 144.87 / 141.91 | **141.60 / 138.66** | 140.68 / 138.34 |
| Input MPx/s | 1.3888 | 1.3978 | 1.4301 | 1.4395 |
| Peak page VRAM above background (MiB) | 266 | 262 | **224** | 222 |

Nsight, same workload: tail 4681.6 us (FP16 `64:384:3`) -> 1493.2 us (FP32
`64:48:3`) per tile; total GPU time -2.28%.

SSIMULACRA2 moves -0.13 on image 3 and +0.05 on image 2. That is inside the
spread plan choice alone causes: two mixed runs of the same code with separately
tuned caches differ only in the fourth decimal of raw PSNR (69.85299 vs
69.85298) but by +0.07 to +0.21 SSIMULACRA2 per image. Checks: mixed with the
candidate 69.853 dB; FP16 with explicit `fold_gps=0` reproduces the baseline
(64.576 dB); `run_tiled` (512 px, image_001) 711 -> 693 ms, at most 1 level on
1.2% of values; the `device_io` GPU contract test passes for all families.

**Mixed `fold_gps=1`, not adopted.** Same workload, current build, one shared
plan cache, alternating 3 rounds:

| Mixed | `fold_gps=0` (default) | `fold_gps=1` |
|---|---:|---:|
| Raw PSNR, pooled (dB) | **69.853** | 69.238 |
| Raw PSNR per image (dB) | 72.25 / 73.72 / 65.88 / 72.74 | 71.33 / 72.34 / 65.61 / 71.55 |
| SSIMULACRA2 mean / min | 87.288 / 86.116 | 87.373 / 86.163 |
| Batch-1 tile latency mean (ms), per round | 227.62 / 221.99 / 222.35 | 219.22 / 215.25 / 215.38 |
| Peak page VRAM above background (MiB), rounds 2-3 | 296 | 246 |

Folding costs 0.6 dB in mixed for -3% time and -50 MiB. Mixed already
computes the unfolded tail in FP32, so the 8 FP16-stored heads average out part
of their output rounding; the folded tail rounds once. That is the opposite of
FP16, where folding also removes FP16 compute. Mixed is the fidelity mode, so
it keeps `0`; `fold_gps=1` stays available.

### GateRV2

Workload: `scripts/benchmark_architectures.py gaterv2` (`samples/halftone`, 2
pages, 128 px tiles, batch 16; batch-1 latency per tile in its own call);
reference Torch CUDA FP32 (`output/cuda-fp16-mixed/gaterv2/gaterv2/batch-16/fp32`).

GateRV2's RGB stem and tail are custom kernels. FP16 sessions use FP16 compute
in the U-Net's legacy cuDNN 3x3 convs (down/up sampling, 8 shapes) and in
every cuBLASLt projection except the attention `qkv` (already FP32 output).
Diagnostic build:

| FP32 compute on | Raw PSNR (dB) | Per page (dB) | SSIMULACRA2 mean / min | Batch-16 (s) | Batch-1 mean (ms) |
|---|---:|---|---:|---:|---:|
| Nothing (current) | 73.846 | 73.55 / 74.17 | 90.436 / 90.131 | 1.556 | 3.527 |
| all 3x3 convs | 74.080 | 73.78 / 74.40 | 90.494 / 90.266 | 1.605 | 3.523 |
| all GEMMs | 74.643 | 74.35 / 74.96 | 90.467 / 90.196 | 1.636 | 3.674 |
| convs + GEMMs | 74.923 | 74.64 / 75.23 | 90.489 / 90.150 | 1.696 | 3.686 |
| level-0 GEMMs (`32:64`, `32:96`, `48:32`, `64:32`) | 74.561 | 74.26 / 74.88 | 90.451 / 90.171 | 1.564 | 3.473 |
| level-1 GEMMs | 73.890 | | 90.532 / 90.292 | 1.570 | 3.526 |
| deeper GEMMs | 73.874 | | 90.434 / 90.181 | 1.641 | 3.643 |
| `64:32` only (level-0 `shor_w`) | **74.483** | 74.20 / 74.79 | 90.410 / 90.145 | 1.561 | 3.516 |
| `48:32` only (level-0 `fc2`) | 73.861 | | 90.490 / 90.171 | 1.561 | 3.474 |
| (mixed) | 77.922 | | 90.569 | 1.717 | 3.721 |

`64:32` is the decoder's skip fusion at full resolution (concat(up, skip) ->
half), the last projection before the output path; it carries 0.64 of the
0.80 dB all GEMMs give. Nsight Systems (320 batch-1 128 px tiles, 2 repeats):
cuBLASLt and cuDNN tune in every session here, so totals include tuning and
are not comparable; the steady-state swap is ~306 launches of
`ampere_h16816gemm_64x64_ldg8_relu_tn` at 30.6-31.9 us each (from the kernel's
total before and after) replaced by one FP32 GEMM per tile at 19.9-20.8 us.

**Landed:** `Projection` gains `fp32_compute` (in the GEMM plan key), set only
for the level-0 `shor_w` projection; `PLAN_SCHEMA` 1 -> 2. **Rejected:** the
3x3 convs (+0.23 dB for +3% batch 16) and the other GEMMs (+0.16 dB more for
+4%).

| | Baseline run 1 | Baseline run 2 | Candidate run 1 | Candidate run 2 |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 73.846 | 73.846 | **74.483** | 74.483 |
| Raw PSNR per page (dB) | 73.55 / 74.17 | same | 74.20 / 74.79 | same |
| SSIMULACRA2 mean / min | 90.436 / 90.131 | same | 90.410 / 90.145 | same |
| SSIMULACRA2 per page | 90.74 / 90.13 | same | 90.68 / 90.14 | same |
| Batch-16 inference (s) | 1.557 | 1.552 | 1.565 | 1.565 |
| Batch-16 input MPx/s | 5.931 | 5.948 | 5.899 | 5.899 |
| Batch-1 tile latency mean / median (ms) | 3.502 / 3.473 | 3.508 / 3.476 | **3.480 / 3.458** | 3.497 / 3.465 |
| Peak page VRAM above background (MiB) | 238 | 238 | 242 | 242 |

SSIMULACRA2 moves -0.06 on page 1 and +0.01 on page 2 (mean -0.03); raw
PSNR rises on both. Mixed with the candidate: 77.922 dB (unchanged).
`run_tiled` (128 px, batch 16, first halftone page): 752 -> 755 ms, at most 1
level on 2.1% of values. `device_io` GPU contract test passes.

### GFISRv2

Workload: `scripts/benchmark_architectures.py gfisrv2` (`samples/mscale`, 3
pages, 256 px tiles, batch 2, overlap 32); reference Torch CUDA FP32
(`output/cuda-fp16-mixed/gfisrv2/gfisrv2/batch-2/fp32`).

No plan change is open: the RGB stem, the tail and both tail-side cuDNN convs
already use FP32 compute in FP16 sessions, and the body convs only go through
cuDNN with `fused_conv=0`. The FP16 loss sits in the default fused
tensor-core kernels, whose FP32 accumulation is the existing opt-ins:

| FP16 option | Raw PSNR (dB) | Per page (dB) | SSIMULACRA2 mean / min | Batch-2 (s) | Batch-1 mean / median (ms) |
|---|---:|---|---:|---:|---:|
| default | 57.693 | 61.58 / 55.52 / 57.95 | 86.273 / 85.278 | 3.322 | 47.22 / 47.23 |
| `fp32_project_accum=1` | 60.207 | 64.03 / 58.43 / 59.87 | 86.425 / 85.447 | 3.654 (+10%) | 51.82 / 51.84 (+9.7%) |
| `fp32_accum=1` | 63.394 | 67.00 / 62.52 / 62.12 | 86.588 / 85.643 | 4.396 (+32%) | 61.91 / 61.84 (+31%) |
| (mixed) | 65.544 | 70.50 / 65.19 / 63.51 | 86.668 / 85.694 | 5.056 | 71.29 / 71.15 |

**Not landed:** both are far past the ~2% bar. The backlog's route is item 8
(fix the `project_res_norm_f16_acc32` register spills and `cp_async_wait<0>`
stall so `fp32_project_accum` gets cheap), a kernel rewrite after phase 3;
re-measure the default then.

### ESRGAN and Mixed cuDNN virtual `y`

Workload: `scripts/benchmark_esrgan.py 4x-1300` and `2x-1300` (MangaJaNai
1300p, `samples/mscale`, 3 pages, 256 px tiles at batch 1, overlap
48); reference Torch CUDA FP32 (`output/cuda-fp16-mixed/esrgan/<model>/batch-1/fp32`).

With the default direct RDB and fast tail, FP16 sends two convolutions through
cuDNN, both with FP16 compute: `conv_first` (RGB lanes -> 64) and the
`hr_conv0` strip (64 -> 64 at output resolution). Diagnostic build (4x, fresh
plan caches):

| FP32 compute on | Raw PSNR (dB) | SSIMULACRA2 mean / min | Batch-1 mean (ms) |
|---|---:|---:|---:|
| none (current) | 53.037 | 86.334 / 85.781 | 103.81 |
| `conv_first` | 53.737 | 86.607 / 85.951 | 104.01 |
| `hr_conv0` | 53.163 | 86.320 / 85.741 | 106.73 |
| both | 54.007 | 86.651 / 85.950 | 106.93 |

**Landed:** FP32 compute for `conv_first` (matched by its input lanes, so 1x
and 2x pixel-unshuffle stems are included); `PLAN_SCHEMA` 6 -> 7.
**Rejected:** `hr_conv0` (+0.13 dB alone, +0.27 dB on top, for +2.8%).

| | 4x base | 4x fix | 2x base | 2x fix |
|---|---:|---:|---:|---:|
| Raw PSNR, pooled (dB) | 53.037 | **53.737** | 58.243 | **59.176** |
| Raw PSNR per page (dB) | 58.48 / 50.15 / 54.17 | 59.32 / 50.90 / 54.69 | 61.09 / 57.35 / 57.27 | 61.76 / 58.51 / 58.09 |
| SSIMULACRA2 mean / min | 86.334 / 85.781 | 86.607 / 85.951 | 89.876 / 89.505 | 89.898 / 89.555 |
| SSIMULACRA2 per page | 87.25 / 85.78 / 85.96 | 87.44 / 85.95 / 86.43 | 90.60 / 89.53 / 89.50 | 90.44 / 89.70 / 89.55 |
| Batch-1 tile latency mean (ms), per round | 104.11 / 104.50 / 104.77 | 104.20 / 104.42 / 104.59 | 29.69 / 29.42 | 29.68 / 29.55 |
| Input MPx/s (round 1) | 0.3346 | 0.3331 | 1.169 | 1.170 |
| Peak page VRAM above background (MiB) | 82 | 82 | 54 | 54 |

The 4x rounds alternate base and fix; the means differ by 0.06 ms of ~104.
2x SSIMULACRA2 drops 0.16 on page 1 and rises on the other two. Mixed with
the fix on a fresh cache: hashes identical to the baseline. `run_tiled` (4x,
256 px, overlap 48, first 2x-test page): pages differ from the baseline by up
to 255 levels on 37% of values, but the fix is closer to a native FP32
`run_tiled` page (28.22 vs 27.62 dB u8 PSNR). That page is unstable in every
reduced precision: mixed is 33.78 dB from FP32 with 0.12% of values more than
128 levels off. `device_io` GPU contract test passes.

**Mixed virtual `y` (§2.5), rejected.** Only ESRGAN's fused conv+bias+LeakyReLU
graphs (and GateRV3's opt-in `fuse_silu`) have a virtual `y`. Typing it, and
the biased virtual tensor, as FLOAT when compute is FLOAT changed ESRGAN-4x
mixed from 59.321 to 59.326 dB (SSIMULACRA2 87.051 -> 87.002) at +0.3 to
+0.4% batch-1 time; FP16 output was bit-identical (its graphs compute in
FP16). The rounding it removes is one FP16 step on a value that is stored in
FP16 right after.

Method note: a diagnostic build that shares the candidate's `PLAN_SCHEMA`
also shares its plan-cache file name (the key does not hash Rust code), so
the first clean 4x run restored the diagnostic's FP16 `conv_first` plan and
showed no change. Diagnostic builds now use their own cache directory.

## Phase 4: per-family kernels (items 7-14)

This is the plan as written before the work; the results follow it. Percentages
quoted from the backlog are its claims, not measurements.

### Rules

- One change per commit. A/B as in phases 1-3: alternating fresh processes,
  shared plan cache, a separate cache directory for diagnostic builds.
- Report the family's batch throughput and individual batch-1 tile latency.
  Output must be hash-identical; DAT2 and FDAT must stay inside the
  baseline-vs-baseline spread. A change that moves output reports raw-float
  PSNR against FP32 and SSIMULACRA2 on pages.
- A speed change lands if it is faster on this host beyond noise (effects under
  about 1% are not resolvable here) and slows no measured configuration. No new
  opt-in options for small gains. FP16 fidelity gains go on by default if they
  cost under about 1-2%.
- Bump the family's `PLAN_SCHEMA` when a change alters what a cached plan
  computes.
- Claims about wide GPUs (SM fill, `sm_89`/`sm_120`) cannot be measured here.
  Such changes land only if they are neutral or better here, with the block
  counts computed, and are marked as unmeasured on wide GPUs.
- HIP has its own kernels, tiling included. HIP builds can be checked here by cross-compiling
  (see "GateRV3 spatial kernels"), but not run. Vulkan is unaffected.
- Respect the backlog's "Known Dead Ends" list (section 6).

### 4.0 Baseline profile

For each family, profile FP16 and mixed at its benchmark configuration with
`nsys profile -t cuda --cuda-graph-trace=node`, and record the kernel table
(top kernels, share of GPU time). Do this before working on the family. Drop a
sub-item whose kernel takes under about 3% of GPU time. Check that the targeted
code exists first: build with `-Xptxas -v` for claimed register spills, and
read the code for claimed stalls.

### Order and steps

Ordered by claimed payoff per effort, with items that unlock a fidelity gain
first.

1. **GFISRv2 (item 8).** Two `cp_async_wait<0>()` sites are where the backlog
   says (`kernels.cu:1191`, `1547`).
   - Commit `load_a(ks+1)` as its own group and wait with
     `cp_async_wait<1>()`, in `expand_gate` and `project_res_norm`.
   - Single-buffer `a_frag` to remove the claimed spills in
     `project_res_norm_f16_acc32`.
   - Re-measure FP16 `fp32_project_accum=1`: +2.5 dB for +10% in phase 3. Make
     it the default if its cost drops under about 2%.
   - Coalesced `expand_gate` branch/Fourier epilogue, if the profile supports
     it.
2. **The same early-wait pattern elsewhere, one commit per family.**
   - MoSR `cp_async_wait<0>()` at `kernels.cu:955` and `1415`.
   - MoESR `project_k16_3tap` (`kernels.cu:893`).
   - ESRGAN trunk `tap == 7` (`trunk.cuh:130`, `284`).

   Each is checked in the code before the change.
3. **MoESR (item 10).**
   - Mixed `expand_gate_full/reduced_f32`: stream `b_frag[2][4]` and use the
     4x2-warp layout with fewer N passes.
   - `gate_branch_tiled` bank conflicts.
   - `8x16` reduced-resolution `project` tile.
4. **FiGSR (item 9).** Several commits.
   - Split `expand_gate_half` into FP16 and FP32-accumulation kernels.
   - Template `spatial_branch` on its kernel size.
   - Decide whether `fuse_expand_gate` / `fuse_spatial_branch` become the
     default (both are opt-in today, `figsr/mod.rs:177-179`), on speed, VRAM
     and fidelity.
   - Fuse `project` (80->32) with `residual_norm`.
   - Fuse the Fourier chain (`fpe`, `bias_residual`, `fdc`, `spectrum_gelu`).
   - Alias `Fourier`/`Spectral` into the arena.
5. **DAT2, then FDAT (item 7).** Port HIP Pass 6's register-resident
   residual/LayerNorm epilogue. HIP measured -14.6% (FP16) and -9.3% (mixed)
   for DAT2 there. Then fix FDAT's `hold_branch` spill.
6. **GateRV2 (item 11).**
   - Its kernels build without fast math (`build.rs:15`). Use bounded fast
     `mish`/`pixel_norm` in the half modes, keeping the attention denominators
     exact. Measure fidelity on pages.
   - Fold `fc1_tail` and `qkv` in FP32 at load.
   - Let `inception_gate32_128` take any tile size.
   - Split `pool_project` / `attention_reduce`, a wide-GPU change.
7. **MoSR (item 13, rest).** The `fold_gps` part landed in phase 3. Remaining:
   - Prepacked depthwise weights and 4 rows per thread in `mosr_dw_gate_planar`.
   - `8x16` `mosr_project_res_norm` tile.
   - Vectorized pointwise kernels.
   - One conv for `dys_offset` and `dys_scope`.
8. **GateRV3 (item 12).**
   - Port GateRV2's register-weight `local_gate` and all-level `gate_pool`.
   - Branch-grouped `inception`.

   These no longer reach HIP (see Rules). Report against the GateRV3
   baseline configuration (128 px, batch 16).
9. **ESRGAN (item 14).**
   - Batch the tail strips, `HalfAccum` template for `upconv_nearest2x_leaky`,
     coalesced epilogues.
   - Replace `hr_conv0` and `conv_first` with custom kernels last, as the
     largest step. It removes cuDNN from ESRGAN, but `conv_first` must keep the
     FP32 accumulation landed in phase 3.

Outside phase 4 unless asked: SPAN/SMoSR `conv48` (backlog section 5.10),
experimental FFT/Winograd work, and wide-GPU-only items (6b, L2 persistence).

### Tooling

The scratch benchmark scripts were removed in the clean-up. Rebuild them in the
scratchpad:
- a `run_tiled` page A/B with hashes and in-page VRAM;
- an individual batch-1 tile latency timer;
- a raw-float PSNR check against the kept FP32 references
  (`output/cuda-fp16-mixed/*/fp32`, `gaterv3-ref`).

Use `scripts/benchmark_architectures.py` for reported per-family figures.

### Profiling method (4.0)

`nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi`,
40 warm forwards between `cudaProfilerStart`/`Stop` (plan tuning and warm-up
are excluded). Kernel table from the exported SQLite
(`CUPTI_ACTIVITY_KIND_KERNEL`). Registers and local memory from
`cuFuncGetAttribute` on the built `sm_86` cubin (no CUDA toolkit on this host).
Under load the GPU holds its 75 W limit at 1665-1732 MHz.

Peaks below are computed from the GA107 spec at 1.69 GHz and 16 SMs: 27.7
TFLOP/s FP16 MMA with FP16 accumulation, 13.8 with FP32 accumulation (half
rate on GeForce Ampere), about 192 GB/s DRAM.

### GFISRv2 (item 8)

GFISRv2-4x, batch-2 256 px tiles, GPU time per forward: fp16 90.6 ms, mixed
135.2 ms.

| Kernel | fp16 share | mixed share | Per call | Rate (computed) |
|---|---:|---:|---:|---:|
| `expand_gate` (48->256 3x3, 29.0 GFLOP) | 36.8% | 39.5% | 1.389 / 2.227 ms | 20.9 / 13.0 TFLOP/s: 75% / 94% of peak |
| `project_res_norm` (128->48 3x3, 14.5 GFLOP) | 17.4% | 21.4% | 0.685 / 1.259 ms | 21.2 / 11.5 TFLOP/s: 76% / 83% of peak |
| cuFFT (`regular_fft`, R2C, C2R) | 19.6% | 13.2% | | |
| `spectral_proj_gelu_unpack` | 3.8% | 8.1% | 0.145 / 0.455 ms | |
| 5 other custom kernels | 3.7-5.2% each | 2.1-4.2% each | | |

The backlog's 55-62% share for the first two kernels holds. Its explanations
do not:

- **Early `cp_async_wait<0>()`: rejected.** Both kernels committed the next A
  slice together with the next B taps and waited for both one step early. With
  A in its own group and `wait<1>` at `dy == 1`, A gets two steps instead of
  one; `wait<1>` at `dy == 2` as the backlog proposes is impossible, since wait
  groups retire in order. Measured: `expand_gate_f16` 1333 -> 1332 ms,
  `project_res_norm_f16` 630 -> 635 ms, mixed equally flat. Reverted.
- **`a_frag` register spills: none exist.** Every kernel has 0 bytes of local
  memory; `project_res_norm_f16_acc32` uses 164 registers under the 168 cap.
- **Coalesced `expand_gate` epilogue: not tried.** A call writes about 70 MB
  (gated 33.5, `fft_buf` 15.7, gates and branches 21) and reads about 13 MB
  (computed), about 0.43 ms at peak bandwidth, next to 1.05 ms of MMA work at
  peak. The measured 1.389 ms is below their sum, so the two already overlap.
  The gated stores already write whole 32-byte sectors.

So these kernels sit near the tensor-core roofline on this GPU. Only fewer
FLOPs would make them faster. FP16 `fp32_project_accum` (+2.5 dB for +10%,
phase 3) costs what half-rate FP32 accumulation costs; it stays opt-in.

**Landed: 16-byte loads in mixed `spectral_proj_gelu_unpack_f32`.** It loaded
its 60x60 FP32 weights and 64 input bins into shared memory one float at a
time, with `/ 60` and `% 60` per input element: about 33 MB per call at 72 GB/s
(the fp16 kernel reaches 167 GB/s). Both loads now read `float4`; a warp
reads 64 contiguous bytes from each of 8 rows, and the transposed stores have
at most a 2-way bank conflict. The values and the FMA order are unchanged.

| GFISRv2-4x mixed, 40 forwards | Before | After |
|---|---:|---:|
| `spectral_proj_gelu_unpack_f32` (ms) | 437.0 | **366.9** (-16%) |
| All kernels (ms) | 5406.9 | **5369.4** (-0.7%; the -70 ms is 1.3% of the baseline) |

Pages (3 mscale pages, 256 px, batch 2, overlap 32) are hash-identical;
page time, 3 rounds x 2: 4992 / 5042 ms before, 4971 / 5147 after, inside the
page-to-page noise. Unrolling the load loop changed nothing (365.9 ms). The
rest of the kernel time is its serial load, compute and store phases at 3
blocks per SM. fp16 kernels are untouched.

What is left in GFISRv2: cuFFT (13-20%, backlog's experimental custom FFT) and
five small kernels at 2-5% each.

### MoSR and MoESR profiles (step 2)

GPU time per forward: MoSR-4x 512 px batch 1, 20 forwards: fp16 139.7 ms,
mixed 212.3 ms. MoESR-4x 256 px batch 2, 40 forwards: fp16 174.5 ms, mixed
276.0 ms. All four big kernels are 3x3 convolutions; rates are computed from
their FLOPs.

| Kernel | Shape | fp16 share, rate | mixed share, rate |
|---|---|---:|---:|
| MoSR `expand_gate` | 64->192, 512^2 | 44.2%, 81% of peak | 56.5%, 84% |
| MoSR `project_res_norm` | 96->64, 512^2 | 35.7%, **48%** | 24.2%, 94% |
| MoSR `dw_gate_planar_k7` | depthwise | 10.4% | 8.4% |
| MoESR `expand_gate_full` | 64->344, 2x256^2 | 54.1%, 71% | 55.5%, 88% |
| MoESR `project_full_norm` | 176->64, 2x256^2 | 18.6%, 80% | 20.5%, 92% |

### Landed: MoSR fp16 `project_res_norm` occupancy

The fp16 `project_res_norm` ran no faster than mixed, which runs half-rate
MMAs. It had no launch bounds and compiled to 138 registers. At 256 threads
that is 35,328 registers per block, so one 8-warp block fits per SM; mixed, at
128 registers, fits two. `__launch_bounds__(256, 2)` on the four fp16 project
kernels (`d=64` and `d=48`, with and without the next norm) caps them at 128:
they use 122, 120 and 106 registers, with 0 bytes of local memory.

| MoSR-4x fp16, 20 forwards, 3 alternating pairs | Before | After |
|---|---:|---:|
| `mosr_project_res_norm_fp16` (ms) | 983.8 / 973.6 / 977.5 | **737.1 / 738.2 / 739.3** (-24.5%) |
| `mosr_expand_gate_fp16` (ms), unchanged code | 1236.9 / 1244.2 / 1248.4 | 1271.8 / 1273.7 / 1278.7 (+2.5%) |
| All kernels (ms) | 2768.3 / 2769.4 / 2777.9 | **2557.0 / 2556.6 / 2561.5** (-7.7%) |

The untouched `expand_gate` slows by 2.5% in every pair. The likely causes are
the 75 W cap lowering clocks under the higher load, or the two kernels
contending for memory; the profile does not separate them.

`benchmark_architectures.py mosr native-fp16`, 4 pages of `4x-test`:

| | Before | After |
|---|---:|---:|
| Average batch-1 tile latency (ms) | 144.28 | **135.25** (-6.3%) |
| Batch inference, all pages (s) | 3.463 | **3.246** (-6.3%) |
| PSNR vs FP32 (dB) | 65.299 | 65.321 |
| SSIMULACRA2 mean / min | 87.238 / 86.066 | 87.243 / 86.010 |
| Peak in-page device memory (MiB) | 1383.2 | 1390.1 |

Output is not bit-identical; each build is deterministic run to run.
`__launch_bounds__` also steers the compiler's unrolling, which can change how
operations fuse; the only arithmetic difference allowed is rounding, and PSNR
and SSIMULACRA2 match. The 7 MiB peak difference is unexplained: register
limits do not change allocations. Mixed is unchanged.

### Occupancy sweep

After the MoSR find, every kernel at the top of the GFISRv2, MoSR and MoESR
profiles was checked for an SM held below its shared-memory limit by register
use. Blocks per SM are computed for `sm_86` from the registers, block size and
shared memory CUPTI records per launch. Two candidates were tried; the rest are
already limited by shared memory, or would need a cap that spills.

**Landed: GFISRv2 mixed `project_res_norm_f32` at three blocks per SM.** It
used 178 registers under `__launch_bounds__(128, 2)`, two blocks per SM, while
its 29,952 B of shared memory fits three. At `(128, 3)` it uses 164 registers
(`project_res_to_half_f32`: 159), 0 bytes of local memory.

| GFISRv2-4x mixed | Before | After |
|---|---:|---:|
| `project_res_norm_f32`, 40 forwards, 2 pairs (ms) | 1160.1 / 1181.9 | **1001.5 / 1000.5** (-14.5%) |
| All kernels (ms) | 5336.5 / 5412.0 | **5229.8 / 5250.1** (-2.5%) |
| Pages, 3 rounds x 2 (ms) | 4968 / 5011 | **4844 / 4863** |
| Batch inference (s), `benchmark_architectures.py` | 5.153 | **4.998** (-3.0%) |
| Average batch-1 tile latency (ms) | 72.77 | **70.25** (-3.5%) |
| PSNR vs FP32 / SSIMULACRA2 mean | 65.544 / 86.668 | 65.544 / 86.668 |

Pages are hash-identical. fp16's `project_res_norm_f16` is already at three
blocks (140 registers).

**Rejected: MoSR mixed `expand_gate` at two blocks per SM.** At 384 threads
and 128 registers it fits one block (12 warps); the shared memory fits two.
`__launch_bounds__(384, 2)` caps it at 80 registers with 144 bytes of local
memory per thread: 2390 -> 3989 ms (+67%). Reverted.

The sweep then covered the other families: FiGSR, DAT2, FDAT-M-2x, ESRGAN-4x,
GateRV2, GateRV3, SPAN and SMoSR, fp16 and mixed, at their benchmark
configurations. In every big custom kernel, shared memory allows no more blocks
than the registers already give, except two:
- **GateRV2 `local_gate` / `local_gate32_128`** (116 / 98 registers, 2 blocks
  of 256 threads; 2 KB of shared memory), 9.3% + 6.3% of fp16 GPU time.
  `__launch_bounds__(256, 3)` caps them at 80 registers with 216 / 128 bytes of
  local memory: 71.3 -> 527.3 ms and 48.8 -> 166.8 ms. Rejected. The 72 weights
  each thread keeps in registers do not fit 80.
- **FDAT-M linear kernels** (`proj_fc1_*`, `fc2_attn`, `ln_attn`; 101-126
  registers, 2 blocks; 32 KB of shared memory, room for 3). A third block needs
  80 registers or fewer (65536 / 768 threads, in 8-register steps). Not tried
  here. GateRV2 is no guide: it pins 72 weights and 16 accumulators in
  registers, while these kernels sit at `__launch_bounds__(256, 2)`, so ptxas
  may only be using the slack up to 128. Revisit with item 7, whose epilogue
  port changes their register use anyway.

FiGSR and GateRV3 spend their top shares in cuDNN and cuBLASLt kernels, so the
sweep does not reach them.

### Step 2: early `cp.async` waits (MoSR, MoESR, ESRGAN)

- **MoSR**: the same split as in GFISRv2, in both `expand_gate` and
  `project_res_norm` (one shared pipeline text), measured after the occupancy
  fix. fp16: `project` 784.5 -> 772.3 ms, `expand` 1341.7 -> 1375.4 ms, total
  2709.4 -> 2725.6 ms. Mixed: `project` 1121.8 -> 1100.2 ms, `expand` 2556.5 ->
  2658.0 ms, total 4553.1 -> 4635.6 ms. No gain. Reverted.
- **ESRGAN `tap == 7`**: computed, not changed. The next slice's input is
  issued at tap 6 and waited for at the end of tap 7, two taps before it is
  needed. The backlog's fix issues it after `load_w_tap(8)` and waits at tap 7
  with `wait<1>`. The wait at the end of tap 8 then needs `w(next tap 0)`,
  which is committed after it, so it still waits for the input: two taps of
  overlap again. The input is already double-buffered across all 9 taps; more
  overlap needs a deeper weight ring (3 or more `w` buffers).
- **MoESR `project_k16_3tap`**: not tried. It runs at 80% (fp16) and 92%
  (mixed) of peak. fp16 is shared-memory bound at 3 blocks; mixed is
  register-bound at 2 (`__launch_bounds__(128, 2)`). The same change was flat
  in GFISRv2 and MoSR.

Method note: the MoSR baseline read 2709 ms here against 2557-2561 ms for the
same build an hour earlier, which looks like thermal drift. Only pairs run
back to back are compared.

### Roofline summary and re-ranked plan

Rates from FLOP counts and measured kernel time. Peaks: 27.7 TFLOP/s (FP16
accumulation) and 13.8 (FP32 accumulation), at 1.69 GHz.

| Kernel | fp16 | mixed |
|---|---:|---:|
| GFISRv2 `expand_gate` / `project_res_norm` | 75% / 76% | 94% / 83% (now ~97% after the occupancy fix) |
| MoSR `expand_gate` / `project_res_norm` | 81% / 48% (65% after the fix) | 84% / 94% |
| MoESR `expand_gate_full` (352 padded channels) / `project_full_norm` | 73% / 80% | ~90% / 92% |
| ESRGAN `direct_3x3` (RDB conv1-4) / `conv64_res` (conv5) | 67% / 75% | 93% / 100% |
| SPAN `conv_silu` / `conv_gate` (48->48, 256^2) | 64% / 56% | 81% / 80% |

Where fp16 stays below 80%, the kernel's DRAM traffic accounts for most of the
rest. A SPAN 48->48 call moves about 12.6 MB, 0.066 ms at peak bandwidth,
next to 0.098 ms of MMAs at peak; the measured 0.154 ms is below their
0.164 ms sum. The GFISRv2 `expand_gate` sums work out the same way.

So on this 75 W RTX 3050 the big tensor-core kernels are near the roofline.
The backlog's large speed claims for items 8, 10 and 14's trunk assume
latency-bound kernels on wide GPUs. Here a kernel only gets faster with fewer
FLOPs or fewer DRAM bytes, or when a configuration bug leaves an SM half
empty (both landed fixes were that). Remaining work, by what can pay off
here:

1. **FiGSR (item 9).** Its time is in cuDNN and in many small memory-bound
   kernels (`gate_identity` 7.4%, `gate_spatial` 7.1% of fp16). Fusing removes
   DRAM passes, which is what pays here.
2. **DAT2 and FDAT (item 7).** The epilogue port removes a shared-memory round
   trip and barriers; HIP measured -9 to -15%. Check the kernels' rates first.
3. **GateRV2 (item 11).** Fast `mish`/`pixel_norm` cut CUDA-core work in
   memory- and ALU-bound kernels; folding `fc1_tail` and `qkv` removes FLOPs
   and bytes.
4. **MoSR rest (item 13).** `dw_gate_planar` (10% of fp16) and the vectorized
   pointwise kernels are memory-bound.
5. **GateRV3 (item 12)** and **ESRGAN tail (item 14)**, after the above.

Dropped for this host: the MoESR mixed `expand_gate` N-pass rewrite (item 10,
computed), the GFISRv2 and MoSR pipeline changes (measured), and the ESRGAN
trunk fixes (computed). The rest of MoESR's time, about 24-27%
(`gate_branch_tiled` bank conflicts and about 20 cuDNN and transition convs),
is memory-bound and not ruled out by this check.

### Landed: FiGSR fusions on by default (item 9)

`fuse_expand_gate` (3x3 32->160 expansion, identity gate and FFT packing in
one tensor-core kernel) and `fuse_spatial_branch` (split, 8->8 conv and gate of
the 13x13, 1x17 and 17x1 branches) were opt-in, pending validation on this
host. Both now default to `1` in `fp16` and `mixed`; `fp32` is unchanged.

GPU time, 40 forwards of 1x256x256:

| Options | fp16 (ms) | mixed (ms) | Launches |
|---|---:|---:|---:|
| Neither (old default) | 1782.4 | 2285.2 | 23560 |
| `fuse_expand_gate` | 1684.7 | 1987.7 | 21640 |
| `fuse_spatial_branch` | 1718.8 | 1975.9 | 17800 |
| Both | 1511.5 (-15.2%) | 1646.2 (-28.0%) | 15880 |

Benchmark (`samples/2x-test`, 256 px, batch 1):

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min | Peak (MiB) |
|---|---:|---:|---:|---:|---:|
| fp16, old | 10.693 | 44.19 | 63.449 | 88.332 / 87.147 | 1222.6 |
| fp16, fused | 9.376 (-12.3%) | 38.74 (-12.3%) | 63.427 | 88.293 / 87.066 | 1206.6 |
| mixed, old | 14.186 | 58.62 | 68.055 | 88.761 / 87.561 | 1226.6 |
| mixed, fused | 10.339 (-27.1%) | 42.72 (-27.1%) | 68.108 | 88.777 / 87.617 | 1210.6 |

Where it comes from, same profiles: the cuDNN expansion took 408 ms in fp16 and
709 ms in mixed (31% of mixed GPU time). `expand_gate_half` replaces it and
`gate_identity` (125-130 ms) with 423 ms and 559 ms. So fp16 gains only the
dropped pointwise passes, and mixed also gains a faster FP32-accumulating
GEMM. `spatial_branch` replaces three cuDNN convs, `split_spatial` and
`gate_spatial` of all three branches with 360-367 ms over 2880 launches.

Fidelity: fp16 pages lose 0.022 dB and 0.04 SSIMULACRA2 (mean), the size of
the plan-choice spread between tuned FP16 sessions (`handoff-figsr.md`, 0.02
dB / 0.03). On random inputs at 16x16, 7x9, 45x83, 2x34x50 and 256x256, both
modes are finite and closer to the FP32 session with the fusions than without,
by +0.13 to +1.21 dB (fp16) and +0.02 to +0.41 dB (mixed). FP32 output is
bit-identical.

A user who sets `fuse_row_gate=1` now gets the existing "covered by
`fuse_spatial_branch`" warning unless they also pass `fuse_spatial_branch=0`.

### Landed: FiGSR `expand_gate` split (item 9)

`expand_gate_half` picked FP16 or FP32 accumulation at run time, so both
instantiations shared one register count: 92, two 256-thread blocks per SM.
It is now `expand_gate_f16` and `expand_gate_f32`.

| Kernel | Registers | Blocks/SM (limit) |
|---|---:|---|
| `expand_gate_half` (old) | 92 | 2 (registers) |
| `expand_gate_f16`, unbounded | 64 | 3 (shared memory, 27.4 KB) |
| `expand_gate_f16`, `__launch_bounds__(256, 1)` | 87 | 2 (registers) |
| `expand_gate_f16`, `__launch_bounds__(256, 3)` | 78 | 3, but the kernel measured 370.9 -> 378.1 ms |
| `expand_gate_f32`, `__launch_bounds__(256, 3)` | 80, no local memory | 3 |

So FP16 stays unbounded: a 256-thread bound lets ptxas spend more registers.

Kernel time, 40 forwards of 1x256x256, alternating pairs:
- fp16: 422.5 / 423.4 -> 370.1 / 370.4 ms (-12.5%); total 1508.3 / 1511.5 ->
  1465.2 / 1466.2 ms (-2.9%).
- mixed, FP32 bounded to 3 blocks: 556.9 / 556.3 -> 522.1 / 522.1 ms (-6.1%);
  total 1643.6 / 1640.5 -> 1613.9 / 1613.7 ms (-1.7%). The first pair (568.6
  -> 524.0) ran warm.

Benchmark against the fusions-on build:
- mixed: batch 10.475 -> 10.277 s (-1.9%), batch-1 tile latency 43.29 ->
  42.47 ms.
- fp16: five runs, alternating, drifted down ~3% over the session: old 9.555 /
  9.341 s, new 9.547 / 9.239 / 9.086 s. Means -1.7% (batch) and -1.7%
  (batch-1 tile latency, 39.04 -> 38.39 ms).

Output is bit-identical to the previous build on all pages and on 16x16, 7x9,
45x83, 2x34x50 and 256x256 in fp16, mixed and fp32.

The FiGSR kernel table now follows GateRV2's: `KernelFn` variants take default
discriminants in `KERNEL_NAMES` order, a const assert ties the last variant to
the table length, and the function array is sized from the table. Before, each
variant carried a hand-written index, and the array length was a separate
literal (adding `expand_gate_f32` first panicked on it).

### Landed: FiGSR spatial branches in one launch (item 9)

`spatial_branch` ran once per filter (13x13, 1x17, 17x1). It had three costs
outside the MMAs:
- Weights in `[out][tap][in]` order, so each warp-wide weight load touched
  eight cache lines, twice per MMA pair.
- Runtime kernel sizes, so two integer divisions per tap pair.
- Three passes over the same 112-byte pixel records, 16 bytes of values and
  16 bytes of gates at a time.

`spatial_branches` runs all three in one launch: it stages the three 8-channel
halos from one read of each pixel, and takes the filter sizes as template
arguments. It reads the weights from a copy in MMA order, 256 contiguous bytes
per tap pair. The copy is 26 KB per block, 0.6 MB in total. The original
weights stay for the cuDNN fallback.

GPU time, 40 forwards of 1x256x256, all builds profiled in the same session:

| Build | Registers, shared memory | fp16 kernel (ms) | mixed kernel (ms) |
|---|---|---:|---:|
| `spatial_branch` (three launches) | 40, 19.7 KB | 372.2 / 370.1 | 361.5 / 360.5 |
| Fused, 16x32 tile, 512 threads | 64, 48.4 KB (2 blocks/SM) | 220.4 / 222.0 | 214.9 / 216.3 |
| Fused, 16x16 tile, 256 threads | 77, 28.9 KB (3 blocks/SM) | 209.8 / 210.8 | 205.2 / 205.0 |
| Landed: same, `__launch_bounds__(256, 3)` | 72, 28.9 KB (3 blocks/SM) | 204.6 | 202.7 |

The last row is one later pair, against 370.2 (fp16) and 361.6 ms (mixed):
-44.7% and -44.0%. Total GPU time in that pair: 1468.3 -> 1321.3 ms (-10.0%)
and 1613.6 -> 1469.9 ms (-8.9%). `expand_gate` runs 1-2% slower in every
fused build; the cause was not isolated.

A launch now takes 213 us in fp16, against about 131 us of FP32-accumulating
MMAs at peak (computed).

Benchmark (`samples/2x-test`, 256 px, batch 1), means of alternating runs:

| | Runs each | Batch (s) | Batch-1 tile latency (ms) |
|---|---:|---:|---:|
| fp16 | 2 | 9.155 -> 8.213 (-10.3%) | 37.83 -> 33.94 (-10.3%) |
| mixed | 3 | 10.255 -> 9.493 (-7.4%) | 42.38 -> 39.23 (-7.4%) |

The first mixed pair measured -4.5% and the other two -9.3% and -8.4%.
Peak VRAM is 2 MiB higher (the weight copy).

Output is bit-identical to the previous build: the same page PSNR and
SSIMULACRA2, 15 cases (five shapes in fp16, mixed and fp32), and 24 cases over
all four `fuse_expand_gate` / `fuse_spatial_branch` combinations.

Both `expand_gate` kernels and `spatial_branches` now also request the maximum
shared-memory carveout, as MoSR and GFISRv2 do, because three blocks need
82-87 KB of it. On this driver it changes nothing measurable (fp16 total 1334.8 /
1333.8 ms with it, 1334.9 / 1332.8 without); it guards against drivers that
pick a smaller carveout.

### Landed: FiGSR projection, residual and norm in one kernel (item 9)

`project_residual_f16` / `_f32` replace the cuDNN 3x3 80->32 projection and
`residual_norm` in the half modes. The design follows GFISRv2's
`project_res_norm`: 16x16 tile, 128 threads, one 16-input slice at a time,
weights read from a copy in kernel order (1.1 MB for all blocks). Both fit
three blocks per SM: 102 and 133 registers, 26.9 KB of shared memory.
`fp32` keeps cuDNN.

**The epilogue decided the result.** The first version, with GFISRv2's
epilogue, was slower than cuDNN: 426 (fp16) and 441 ms (mixed) against 390 and
395 ms. Accumulation type barely mattered, so the MMAs were not the limit.
Timing the kernel alone (264x264, constant input) with parts removed:

| Variant | FP16 accumulation (us) | FP32 accumulation (us) |
|---|---:|---:|
| Full, GFISRv2-style epilogue | 452.0 | 468.1 |
| No MMAs | 452.8 | 425.8 |
| No activation loads | 403.6 | 403.8 |
| No epilogue | 188.1 | 243.3 |

In that epilogue each lane updates the state in place as `half2`, 4 bytes at a
time with a 64-byte stride. Transposing each row through the free activation
buffer lets every lane move 16 contiguous bytes instead. In the same
back-to-back test: 430.2 -> 207.9 us (FP16) and 447.3 -> 260.2 us (FP32).

What the slow version needs, from a second FP16 set (baseline 436.9 us):

| Variant | Time (us) |
|---|---:|
| Without the state reads | 216.3 |
| Without the state writes | 214.5 |
| Without the norm writes | 404.3 |
| `__fdividef` instead of `/` | 457.4 |
| All state reads before any write (next set, baseline 427.5-437.4) | 430.5-457.8 |
| 16-byte version | 185.9 |

So the cost is the 4-byte in-place update, not either access alone and not their
order. Why is not known. GFISRv2 `project_res_norm_f16` updates its state the
same way at a 96-byte stride, and its whole epilogue costs 27 us of 380.

GPU time, 40 forwards of 1x256x256, one adjacent pair per mode:

| | Projection + `residual_norm` (ms) | Total (ms) |
|---|---:|---:|
| fp16 | 391.2 -> 190.9 (-51%) | 1320.5 -> 1126.8 (-14.7%) |
| mixed | 395.8 -> 277.3 (-30%) | 1468.0 -> 1338.9 (-8.8%) |

Benchmark, means of two alternating runs per build:

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min |
|---|---:|---:|---:|---:|
| fp16 | 8.231 -> 7.000 (-14.9%) | 34.01 -> 28.92 (-15.0%) | 63.427 -> 63.447 | 88.293 / 87.066 -> 88.272 / 87.149 |
| mixed | 9.393 -> 8.759 (-6.8%) | 38.81 -> 36.19 (-6.8%) | 68.108 -> 68.062 | 88.777 / 87.617 -> 88.741 / 87.461 |

Peak VRAM is unchanged. FP32 output is bit-identical. On the five random-input
shapes the half modes stay finite and move by -0.50 to +0.39 dB.

FP32 accumulation in `fp16` was measured and not taken: about +1.2 dB on four
of the five random shapes (-0.7 dB on 7x9), for 7% more GPU time (1126.8 ->
1206.4 ms).

With both fusions on, no body convolution is left on cuDNN in the half modes, so
`tune_convolutions` has nothing to time there. The two Fourier convolutions,
head, end, combine and tail were never tuned.

**Other kernels do not show it.** Removing the epilogue saves 50 us of 385
(`expand_gate_f16`), 50 of 525 (`expand_gate_f32`), 44 of 210
(`spatial_branches`) and 28 of 598 (GFISRv2 `project_res_norm_f32`). The other
projection kernels in the roofline table run at 65-94% of peak; the slow version
here ran at about 27% (computed). The roofline summary stands.

### Rejected: larger tile and reordered weights in FiGSR `expand_gate` (item 9)

Each 4x16 tile reads the whole 92 KB filter from L2, about 103 MB per launch at
264x264 (computed). Halving that did not pay (kernel alone, one run each):

| Variant | FP16 (us) | FP32 (us) |
|---|---:|---:|
| Landed (4x16 tile) | 406.0 | 518.4 |
| Weights in kernel order | 387.8 | 511.2 |
| 8x16 tile, 512 threads | 401.6 | not run |
| Both | 393.2 | 515.5 (64 registers, 2 blocks/SM) |

The best case is 4.5% of the fp16 kernel, inside the spread of the landed
kernel's own runs (385.0 and 406.0 us), for 2.2 MB more weights.

### Landed: FiGSR Fourier filter in one kernel (item 9)

Between the two FFTs the half modes ran five kernels per block:
`spectrum_norm`, a cuDNN depthwise 3x3, `bias_residual`, a cuDNN 1x1 and
`spectrum_gelu`. The arithmetic is small (about 400 multiply-adds per
frequency bin); the time was memory passes. `spectral_mix` does all of it in one
launch, one thread per bin, in FP32 on the CUDA cores. `fp32` keeps the old
chain.

It writes to a second buffer, because the 3x3 needs its neighbours' input.
`Normalized` holds nothing between the expansion and the projection, so the
half modes now alternate between it and `Fourier`: R2C into `Normalized`, filter
into `Fourier`, C2R into `Normalized`. `Complex`, `Spectral` and `SpectralWork`
are no longer allocated (64 of 624 bytes per padded pixel, computed).

GPU time, 40 forwards of 1x256x256, one adjacent pair per mode:

| | The five kernels (ms) | Total (ms) | Launches |
|---|---:|---:|---:|
| fp16 | ~134 -> 51.1 | 1124.7 -> 1048.9 (-6.7%) | 13000 -> 9160 |
| mixed | not summed -> 48.8 | 1341.5 -> 1262.8 (-5.9%) | 13000 -> 9160 |

Benchmark, means of two alternating runs per build:

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min | Peak (MiB) |
|---|---:|---:|---:|---:|---:|
| fp16 | 7.013 -> 6.565 (-6.4%) | 28.98 -> 27.13 (-6.4%) | 63.447 -> 63.431 | 88.272 / 87.149 -> 88.221 / 87.156 | 1245.4 -> 1233.4 |
| mixed | 8.524 -> 8.090 (-5.1%) | 35.22 -> 33.43 (-5.1%) | 68.062 -> 68.073 | 88.741 / 87.461 -> 88.739 / 87.443 | 1249.4 -> 1239.4 |

Dropping the FP16 rounding inside the chain raises PSNR on all five
random-input shapes (+0.66 to +1.86 dB fp16, +0.64 to +2.14 dB mixed) but not on
the pages, so this counts as neutral for quality. FP32 output is bit-identical,
and all four fusion combinations stay finite.

### Landed: FiGSR `inverse_norm` in the spatial launch (item 9)

`inverse_norm` (the Fourier branch's RMSNorm and gate) read its gates from the
same 112-byte records as `spatial_branches` and wrote the 16 bytes next to its
output. Appending it to that kernel saved little: fp16 total 1051.4 -> 1042.1
ms, the kernel growing by 41 ms for the 50 ms removed.

The gain needed one epilogue for all four branches. The three convolution
results go into the 13x13 halo once that convolution is done with it. Then each
thread handles one pixel: 64 contiguous bytes of gates in, 64 bytes of output
out, instead of 4-byte pieces per branch. The kernel takes 80 registers and
still fits three blocks per SM.

GPU time, 40 forwards of 1x256x256, one adjacent pair per mode:

| | `spatial_branches` + `inverse_norm` (ms) | Total (ms) |
|---|---:|---:|
| fp16 | 258.0 -> 230.7 | 1051.3 -> 1023.0 (-2.7%) |
| mixed | 250.9 -> 220.7 | 1267.5 -> 1237.3 (-2.4%) |

Benchmark, means of two alternating runs per build:

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min |
|---|---:|---:|---:|---:|
| fp16 | 6.670 -> 6.396 (-4.1%) | 27.56 -> 26.43 (-4.1%) | 63.431 -> 63.521 | 88.221 / 87.156 -> 88.324 / 87.201 |
| mixed | 8.137 -> 7.998 (-1.7%) | 33.62 -> 33.05 (-1.7%) | 68.073 -> 68.097 | 88.739 / 87.443 -> 88.777 / 87.592 |

The two fp16 pairs measured -2.5% and -5.7%, so the GPU-time figure is the better
estimate. Peak VRAM is unchanged. FP32 output, and the half modes with
`fuse_spatial_branch=0`, are bit-identical.

### FiGSR result (item 9)

Direct comparison of the build before phase 4 (c62d822) with this one, means of
two alternating runs per build (quality from the scored run of each):

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min | Peak (MiB) |
|---|---:|---:|---:|---:|---:|
| fp16 | 10.883 -> 6.552 (-39.8%) | 44.97 -> 27.07 (-39.8%) | 63.449 -> 63.521 | 88.332 / 87.147 -> 88.324 / 87.201 | 1273.2 -> 1247.2 |
| mixed | 14.441 -> 8.074 (-44.1%) | 59.67 -> 33.36 (-44.1%) | 68.055 -> 68.097 | 88.761 / 87.561 -> 88.777 / 87.592 | 1277.2 -> 1253.2 |

What is left of fp16 GPU time (1023 ms): `expand_gate_f16` 38%,
`spatial_branches` 23%, `project_residual_f16` 19%, cuFFT about 12%,
`spectral_mix` 5%, and about 3% outside the blocks. No item 9 work remains.

### Landed: DAT2 `proj_fc1` interaction and output write (item 7)

Item 7 proposed porting HIP's register-resident residual/LayerNorm epilogue. The
rates say the time is elsewhere. For 65536 tokens (one 256x256 tile), with the
MMAs and the DRAM bytes each at their computed peak:

| fp16 kernel | MMAs (us) | DRAM (us) | Sum (us) | Measured (us) |
|---|---:|---:|---:|---:|
| `fc2` | 174 | 393 | 567 | 544 |
| `ln_qkv` | 523 | 786 | 1309 | 1481 |
| `fc2_ln_qkv` | 697 | 786 | 1483 | 1533 |
| `proj_fc1` | 523 | 786 | 1309 | 2059 |

`fc2_ln_qkv` has the same residual/LayerNorm stage and sits at the sum. Only
`proj_fc1`, 32% of fp16 GPU time, is far above it. The kernel alone, one stage
replaced at a time (fp16 / mixed, spatial variant, full: 2067 / 2174 us):

| Replaced | Saves, fp16 (us) | Saves, mixed (us) |
|---|---:|---:|
| Branch interaction, by a plain copy (131 us of it is the second branch's DRAM read) | 468 | 527 |
| Residual and LayerNorm, by a plain copy | 81 | 385 |
| Final LayerNorm and write, by the vectorized write of the same bytes | 304 | 194 |

Most of the mixed residual saving is its FP32 state, 100 MB per launch, or 524 us
at peak bandwidth.

Changes, for both half modes:
- The 192 -> 11 projection of the row gate runs on the tensor cores with FP32
  accumulation; its weights are rounded to FP16 when staged. Before, every lane
  summed its share, with 55 shuffles per row.
- One thread computes each row's 11 GELUs and sigmoid. Before, all 32 lanes did.
- Branches load, and the mixed result and the second hidden plane store, in
  16-byte vectors instead of 2-byte elements.

Kernel alone, second of two alternating rounds: fp16 1872 -> 1543 us (spatial) and
1866 -> 1556 (channel); mixed 2216 -> 2042 and 2189 -> 2057.

GPU time, 5 forwards of 1x256x256, one adjacent pair per mode:

| | `proj_fc1`, both variants (ms) | Total (ms) |
|---|---:|---:|
| fp16 | 367.5 -> 296.2 (-19%) | 1133.9 -> 1070.3 (-5.6%) |
| mixed | 443.1 -> 373.8 (-16%) | 1374.9 -> 1298.6 (-5.6%) |

Benchmark (`benchmark_dat2.py`, 96 tiles), one run per build:

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min |
|---|---:|---:|---:|---:|
| fp16 | 22.210 -> 20.808 (-6.3%) | 231.4 -> 216.7 (-6.3%) | 69.165 -> 69.171 | 87.367 / 86.395 -> 87.372 / 86.335 |
| mixed | 26.893 -> 25.688 (-4.5%) | 280.1 -> 267.6 (-4.5%) | 73.486 -> 73.474 | 87.507 / 86.555 -> 87.443 / 86.448 |

Peak VRAM is unchanged. On 64x64, 45x83, 2x96x70 and 256x256 the half modes move
by at most 0.06 dB. `fp32` does not run these kernels. Its output cannot be
compared bit for bit: it differs between runs of one session by up to 6.6e-7,
on the old build too, and the two builds differ by at most 5.7e-7.

### Landed: FDAT-M fused kernels at three blocks per SM (item 7)

The fused window kernels were bounded to two blocks per SM. With four heads a
block has 256 threads and 32 KB of shared memory, so three fit on sm_80 and newer
if the registers stay at 80. They compiled to 90-128. The bound is now 3 for them:
80 registers or fewer, with up to 48 (fp16) and 88 (mixed) bytes of local memory
per thread. Kept at two blocks:
- `fc2_gram`: 47 KB of shared memory per block;
- six heads (FDAT-XL): 48 KB, except `upsample_gelu` with 37 KB, which also fits
  only twice;
- Turing: 64 KB of shared memory per SM.

GPU time, 20 forwards of 1x256x256, FDAT-M 2x, median of three alternating rounds:

| Kernel | fp16 (ms) | mixed (ms) |
|---|---:|---:|
| `proj_fc1_channel` | 74.7 -> 61.8 (-17%) | 77.6 -> 68.3 (-12%) |
| `proj_fc1_spatial` | 54.8 -> 47.7 (-13%) | 65.1 -> 57.9 (-11%) |
| `fc2_attn` | 58.0 -> 50.1 (-14%) | 66.2 -> 65.0 (-2%) |
| `fc2` | 15.8 -> 12.9 (-18%) | 17.6 -> 14.9 (-15%) |
| `ln_attn` | 19.0 -> 17.7 (-7%) | 22.2 -> 22.5 (+1%) |
| `upsample_gelu` | 10.3 -> 9.5 (-8%) | 15.0 -> 13.7 (-9%) |
| `fc2_gram` (unchanged, control) | 85.8 -> 87.2 | 101.7 -> 102.4 |
| Total | 371.4 -> 343.0 (-7.6%) | 434.8 -> 414.4 (-4.7%) |

Mixed `ln_attn` spills 72 bytes and gains nothing; a bound of its own would not
pay for itself.

Benchmark (`benchmark_esrgan.py`, 256 px tiles, batch 1, overlap 32):

| | Batch (s) | Batch-1 tile latency (ms) | PSNR (dB) | SSIMULACRA2 mean / min |
|---|---:|---:|---:|---:|
| 2x fp16 | 5.678 -> 5.247 (-7.6%) | 19.72 -> 18.22 | 70.383 -> 70.381 | 88.986 / 87.853 -> 88.994 / 87.789 |
| 2x mixed | 6.771 -> 6.472 (-4.4%) | 23.51 -> 22.47 | 74.618 -> 74.622 | 89.134 / 87.989 -> 89.129 / 87.969 |
| 4x fp16 | 7.370 / 7.375 -> 6.697 / 6.638 (-9.1% / -10.0%) | 76.78 / 76.82 -> 69.77 / 69.14 | timing only | |
| 4x mixed | 8.798 -> 8.287 (-5.8%) | 91.65 -> 86.32 | timing only | |

One run per build, except 4x fp16: its first pair is discarded because the old
build's run was disturbed (7.938 s, and 19 MiB more VRAM than its two repeats).
Peak VRAM is unchanged.

**Output.** Each changed kernel, and `fc2_gram`, gives bit-identical output before
and after on random inputs at 128x128 and 45x83 tokens, in both modes. Whole-model output
cannot show this, for two reasons:
- `branch` adds its FP32 channel sums with `atomicAdd`, in arrival order, so no
  two runs match, in any mode. DAT2 does the same.
- The plan cache is keyed by the kernel image, so any kernel edit retunes the
  cuDNN plans. That alone moves small-image fp16 PSNR: the *old* build with three
  fresh caches scored 68.5, 67.3 and 67.4 dB on 45x83. Do not read a 1 dB shift
  there as a kernel effect.

**Rejected**, fp16 `proj_fc1_channel` alone, two rounds (us):

| Variant | Time |
|---|---:|
| Original | 298 / 281 |
| Depthwise branch in shared memory instead of registers | 304 / 282 |
| The same, and the residual written in 16-byte pieces | 325 / 287 |

The DAT2 interaction rewrite does not carry over: FDAT's per-token spatial map is
one dot product and a sigmoid, not 11 with GELUs.

**Shared-memory carveout.** Three blocks need 96 KB of shared memory per SM. The
half modes now request the maximum, as the other families do. On driver 610.62
this changes nothing (undisturbed runs, without -> with: fp16 341.9 -> 343.2 ms,
mixed 413.5 -> 413.7), so that driver already makes the room. It guards against
one that does not.

Not run: FDAT-XL (its kernels' bounds are unchanged), sm_75, sm_89 and sm_120.

### Landed: DAT2 window attention without runtime divisions (item 7)

After the `proj_fc1` change, the window attention kernels were 10.0% of fp16 and
9.2% of mixed GPU time: 557-685 us per launch, for about 50 MB of DRAM traffic
(260 us at peak). They divided by the window width, a runtime argument, for every
key and query. Cumulative variants, kernel alone at 65536 tokens, mean of the 8x32
and 32x8 windows (us):

| Variant | fp16 | fp16 shifted | mixed | mixed shifted |
|---|---:|---:|---:|---:|
| Before | 594 | 643 | 674 | 707 |
| Shifts instead of divisions (**landed**) | 541 | 567 | 608 | 670 |
| + bias table scaled once, on load (**landed**) | 543 | 561 | 619 | 626 |
| + output through shared memory in 16-byte writes | 521 | 563 | 593 | 651 |

The 16-byte output saves 1.6% of these kernels on average in fp16 and nothing in
mixed, so it was dropped. All variants are bit-identical to the original for both
window shapes on 256x256 and on a padded 2x90x77.

GPU time, 4 forwards of 1x256x256, two alternating rounds:

| | Window attention (ms) | Total (ms) |
|---|---:|---:|
| fp16 | 83.2 / 83.5 -> 74.8 / 74.4 (-10%) | 841.9 / 841.9 -> 833.2 / 833.5 (-1.0%) |
| mixed | 95.8 / 95.2 -> 84.8 / 84.6 (-11%) | 1032.3 / 1035.1 -> 1023.1 / 1024.5 (-1.0%) |

Pages were not benchmarked again: 1% is within their run-to-run spread. Not
tried: three blocks per SM, which needs 80 registers (now 112-125) and the K and
V stages split into tiles.

### Landed: GateRV2 fast `mish` (item 11)

`mish` now uses `__expf` and `__fdividef`. The source ideas estimated 10-18% end
to end for this and `pixel_norm`; the measured ceiling is far lower. Kernels
alone, 16x128x128 pixels (us):

| Kernel | Before | Fast `mish` | No `mish` at all |
|---|---:|---:|---:|
| `pixel_mish32_128` | 464 | 390 | 365 |
| `pixel_norm_mish32_128` | 571 | 504 | 481 |
| `pixel_norm_2` (64 channels) | 202 | 198 | 198 |
| `inception_gate32_128` | 744 | 725 | 720 |
| `inception_gate_aligned` (64 channels) | 535 | 534 | 531 |

The fast version is within 7% of having no `mish`, so nothing is left to gain
there. A fast reciprocal in `pixel_norm` changed nothing (504 -> 502, 474 -> 477)
and was dropped. On random inputs at most 7.5e-5 of the FP16 outputs change.

GPU time, 10 forwards of 16x128x128, three alternating rounds: fp16 382.4 / 381.9
/ 382.0 -> 376.8 / 377.2 / 376.4 ms (-1.4%); mixed 414.9 / 414.0 / 414.5 -> 409.0
/ 409.0 / 407.4 ms (-1.4%).

Benchmark (`benchmark_architectures.py gaterv2`), raw PSNR and SSIMULACRA2 mean / min:
- fp16: 74.483 -> 74.483 dB, 90.410 / 90.145 -> 90.443 / 90.128;
- mixed: 77.922 -> 77.919 dB, 90.569 / 90.374 -> 90.556 / 90.278.

Speed depends on the tuned plans too, and any kernel edit retunes them. With the
existing caches, batch-1 latency fell 6% in fp16 and 4% in mixed. With a fresh
cache for each run, which compares like with like (fp16, three alternating
rounds):

| | Before | After |
|---|---:|---:|
| Batch-16 inference (s) | 1.587 / 1.591 / 1.593 | 1.563 / 1.568 / 1.569 (-1.5%) |
| Batch-1 tile latency (ms) | 3.570 / 3.580 / 3.560 | 3.469 / 3.470 / 3.464 (-2.9%) |

### Landed: GateRV2 latent `fc1` tail folded into `qkv` (item 11)

In a latent block only the `qkv` projection reads the last third of `fc1`'s
output, with no activation in between. Loading now multiplies the two weights in
FP32, so `fc1` has two thirds of its outputs and `qkv` reads the normalized input
directly.

| | Before | After |
|---|---:|---:|
| FP16 weights (MiB) | 56.5 | 50.5 |
| Peak page VRAM, fp16 / mixed (MiB) | 1474.3 / 1480.3 | 1462.3 / 1468.3 |
| GPU time, 10 forwards of 16x128x128, fp16 (ms, two rounds) | 375.3 / 375.5 | 372.9 / 373.5 |
| Same, mixed | 408.4 / 407.3 | 404.6 / 404.4 |
| Batch-16, fp16 (s, two rounds, fresh plan caches) | 1.556 / 1.557 | 1.549 / 1.551 |
| Same, mixed | 1.717 / 1.720 | 1.700 / 1.700 |
| Batch-1 tile latency, fp16 (ms) | 3.434 / 3.457 | 3.379 / 3.423 |
| Same, mixed | 3.658 / 3.712 | 3.588 / 3.594 |
| Raw PSNR, fp16 / mixed (dB) | 74.483 / 77.919 | 74.484 / 77.920 |
| Session creation, warm (ms) | 250 | 300 |

The GPU times were taken with an FP64 fold, the other rows with the final FP32
one; the GPU work is the same.

The source ideas expected higher PSNR from dropping the FP16 rounding before the
attention. It does not move: that rounding is not what limits either mode.

The fold is 1.8 G multiply-adds on the CPU. One thread added 360 ms (FP64 sums)
or 180 ms (FP32); splitting the rows over threads adds 50 ms. HIP and Vulkan pack
their own weights and are unchanged.

### Landed: GateRV2 32-channel kernels at any tile size (item 11)

The full-resolution level had five kernels fixed to 128x128 tiles; every other
size, edge tiles included, fell back to the generic ones. Only the fixed channel
count makes them fast. They now take the size as an argument and run whenever the
level has 32 channels. At 16x128x128, kernel alone (us; the last four are the
fastest of eight interleaved rounds):

| Kernel | Fixed 128 px | Any size | Generic |
|---|---:|---:|---:|
| `inception_gate32` | 748-784 | 743-752 | 1586-1623 |
| `local_gate32` | 582 | 554 | 748 |
| `pixel_norm_scaled32` | 473 | 464 | 547 |
| `pixel_norm_mish32` | 503 | 503 | 530 |
| `pixel_mish32` | 391 | 391 | 427 |

All three give bit-identical outputs there; `inception_gate32` also matches the
generic kernel at 256x256 and 88x72.

| Workload | Before | After |
|---|---:|---:|
| fp16 pages, 256 px tiles, batch 4 (ms, three alternating rounds) | 1906 / 1918 / 1923 | 1704 / 1707 / 1710 (-11%) |
| fp16 pages, 192 px tiles, batch 4 | 2159 / 2167 / 2174 | 1936 / 1954 / 1941 (-10%) |
| fp16 GPU time, 8 forwards of 16x128x128 (ms, two rounds) | 299.6 / 297.7 | 297.2 / 297.5 |
| mixed GPU time, same | 323.3 / 323.5 | 322.6 / 322.5 |

Mixed pages at 256 px tiles: 2053 / 2058 -> 1845 / 1848 ms (-10%); at 128 px, batch
16: 1927 / 1926 -> 1917 / 1920. Every page pair is byte-identical in both modes. Peak
VRAM is unchanged.

### Landed: MoSR depthwise gate, four rows per thread (item 13)

Each thread of `mosr_dw_gate_planar` computed two rows of 32x16 tiles. It now
computes a column of four, so four pixels share each weight and input load, and
17x17 uses 32x32 tiles (less halo per pixel). 7x7 keeps its 32x16 tile. The code
is one loop for both kernel sizes and accumulators, 99 lines shorter.

Kernel alone, 64 channels at 256x256 (us, three interleaved rounds):

| Kernel | Before | After |
|---|---:|---:|
| 17x17 fp16 | 632 / 633 / 630 | 474 / 476 / 469 (-25%) |
| 17x17 mixed | 925 / 940 / 932 | 692 / 692 / 690 (-26%) |
| 7x7 fp16 | 163 / 163 / 155 | 163 / 154 / 155 |
| 7x7 mixed | 230 / 214 / 204 | 222 / 193 / 197 |

All four are bit-identical to the old kernels there and at 90x77. 7x7 gains
little because three 8 MiB planes per launch already take about 131 of its 155 us
at peak DRAM bandwidth (computed); 17x17 is bound by shared-memory loads.

MoSR-L 4x (`k = 17`), one forward of 256x256 profiled eight times, and the
`mosr-l` benchmark (512 px tiles, batch 1):

| | Before | After |
|---|---:|---:|
| GPU time, fp16 (ms, three rounds) | 341.2 / 342.6 / 358.9 | 312.0 / 312.1 / 310.2 |
| GPU time, mixed (ms) | 555.2 / 554.4 / 555.9 | 511.7 / 530.7 / 509.4 |
| Pages, fp16 (s, two timing rounds) | 4.289 / 4.304 | 3.894 / 3.848 (-10%) |
| Pages, mixed (s) | 7.088 / 7.169 | 6.544 / 6.358 (-9%) |
| Batch-1 tile latency, fp16 (ms) | 178.7 / 179.3 | 162.2 / 160.4 |
| Batch-1 tile latency, mixed (ms) | 295.3 / 298.7 | 272.7 / 264.9 |
| Raw PSNR, fp16 / mixed (dB) | 63.39-63.44 / 67.907 | 63.39-63.72 / 67.907 |

The fp16 PSNR range is over fresh plan caches: the kernel is bit-identical, so
the spread comes from the cuDNN plans each run tunes. MoSR (`k = 7`) pages are
unchanged: 3.111 / 3.121 -> 3.112 / 3.117 s fp16, 5.310 / 5.334 / 5.338 -> 5.300 /
5.320 / 5.308 s mixed. Buffer sizes
are identical. Peak VRAM reads 0 to 10 MiB higher (8 in the mixed pairs above): 2 MiB
at context creation, 6 when the retuned cuDNN plans load.

**Rejected with it:**

- *FP32 sums per column of taps (17x17 fp16).* Against FP32 accumulation the
  kernel's RMS error falls from 8.1e-4 to 2.3e-4, but pages score 63.13 to
  63.25 dB over four runs, no better than without it, and take about 2% longer
  (3.964-3.996 s against 3.908-3.916 s). This rounding does not limit MoSR-L.
- *Prepacked weights.* With the weight reads removed entirely, the kernel is at
  most about 5% faster (17x17 fp16). Packing would only shrink those reads.
- *16-byte pointwise kernels.* `mish_bias_inplace` -3% to -7%,
  `combine_body_shortcut` 0%.
- *`gps_shuffle` writing a run of `scale` pixels per thread.* 300 -> 184-232 us in
  fp16, but 600 -> 3890 us in mixed, whose eight unfolded heads it reads.

### Landed: MoSR DySample in 8-byte reads (item 13)

`dysample_nhwc` blended four input pixels one 2-byte channel at a time and took
13% of MoSR-T's fp16 GPU time. It now moves four channels per access when a
group has a multiple of four channels (12 in MoSR-T); other group sizes keep the
scalar loop. MoSR-T 2x, `d = 48`, four groups:

| | Before | After |
|---|---:|---:|
| `dysample_nhwc`, 10 forwards of 256x256, fp16 (ms, two rounds) | 10.5 / 10.5 | 2.9 / 2.9 |
| GPU time, fp16 (ms) | 78.3 / 77.3 | 70.9 / 70.2 |
| GPU time, mixed (ms) | 115.1 / 115.2 | 107.9 / 107.0 |
| Pages, fp16 (s, three rounds) | 0.687 / 0.692 / 0.693 | 0.627 / 0.637 / 0.643 (-8%) |
| Pages, mixed (s) | 0.993 / 1.001 / 1.008 | 0.957 / 0.945 / 0.951 (-5%) |
| Batch-1 tile latency, fp16 (ms) | 28.62 / 28.85 / 28.86 | 26.13 / 26.52 / 26.79 |
| Batch-1 tile latency, mixed (ms) | 41.36 / 41.71 / 41.99 | 39.88 / 39.36 / 39.62 |
| Raw PSNR, fp16 / mixed (dB) | 66.437 / 70.116 | 66.833 / 70.116 |

The kernel is bit-identical at six shapes, covering scales 2 to 4 and both
paths. The fp16 PSNR change is plan choice, not the kernel. A first profile
round was dropped: the GPU changed clocks between its two builds, which the
untouched `expand_gate` shows.

### Landed: GateRV3 spatial kernels (item 12)

`local_gate` and `inception` took 23% of the fp16 GPU time. The plan was to port
GateRV2's versions, but at 16x128x128 those take 554 and about 750 us, against
567 and 775 us for the GateRV3 kernels. So both were rewritten against a measured
floor: a kernel with the same reads and writes and no convolution.

- **`local_gate_tile`**: a thread computes four rows of one channel pair with its
  FP16 weights in registers, and the block writes the FP32 channel sums for the
  average pool. `mean_partial` is gone, as are the FP16 pooling kernels.
- **`inception_tile`** (C = 32 and 64): a 16x8 tile stages the three narrow
  branches in shared memory, computes them in runs of four pixels, then writes
  whole pixels in one pass. C = 128 and 256 already run near their computed
  memory time and keep the old kernel.

Kernel alone, 16 images (us, range over four interleaved rounds; floor measured
for fp16):

| Kernel | fp16 before | fp16 after | Mixed before | Mixed after | Floor |
|---|---:|---:|---:|---:|---:|
| Gate + pool, C = 32 | 689-810 | 302-324 | 725-773 | 435-459 | 281-304 |
| Gate + pool, C = 64 | 327-355 | 151-177 | 354-380 | 203-220 | |
| Gate + pool, C = 128 | 170-185 | 80-83 | 195-213 | 104-112 | |
| Gate + pool, C = 256 | 102-104 | 44 | 109-117 | 55-58 | |
| `inception`, C = 32 | 823-868 | 448-470 | 942-993 | 440-474 | 420 |
| `inception`, C = 64 | 303-306 | 229-242 | 360-384 | 229-231 | 212 |

Every output is bit-identical to the old kernels at four shapes per level,
including odd sizes, 8x8, and in place.

GateRV3 baseline (128 px, three pages, 528 tiles, fresh plan caches, three
alternating rounds):

| | Before | After |
|---|---:|---:|
| Batch-16, fp16 (s) | 1.569 / 1.572 / 1.571 | 1.406 / 1.407 / 1.409 (**-10.4%**) |
| Batch-16, mixed (s) | 1.773 / 1.768 / 1.772 | 1.596 / 1.603 / 1.606 (**-9.6%**) |
| Batch-1 tile latency, fp16 (ms) | 3.929 / 3.960 / 3.979 | 3.627 / 3.659 / 3.688 (-7.5%) |
| Batch-1 tile latency, mixed (ms) | 4.341 / 4.297 / 4.317 | 3.956 / 3.966 / 3.966 (-8.3%) |
| GPU time, 8 forwards, fp16 (ms, two rounds) | 371.3 / 367.0 | 331.5 / 341.7 |
| GPU time, 8 forwards, mixed (ms) | 413.6 / 409.7 | 372.0 / 370.8 |
| Session VRAM, fp16 / mixed (MiB) | 268 / 280 | 268 / 280 |

| | page-001 | page-005 | page-009 |
|---|---:|---:|---:|
| Batch-16 per page, fp16 (s, first round) | 0.522 -> 0.467 | 0.521 -> 0.469 | 0.525 -> 0.470 |
| Raw PSNR, fp16 (dB) | 74.097 -> 74.096 | 78.495 -> 78.497 | 74.724 -> 74.728 |
| Raw PSNR, mixed (dB) | 76.257 -> 76.257 | 87.208 -> 87.209 | 81.372 -> 81.372 |
| SSIMULACRA2, fp16 | 94.241 -> 94.061 | 90.736 -> 90.755 | 91.217 -> 91.141 |
| SSIMULACRA2, mixed | 94.385 -> 94.293 | 91.038 -> 90.987 | 91.407 -> 91.523 |

Pages at other tilings (page-001, two alternating pairs): 256 px fp16 576 -> 510
ms and mixed 648 -> 573, 192 px fp16 617 -> 553, 128 px with overlap 16 704 -> 631.

Pages are not byte-identical: the pool sums add in a different order, fp16 now
pools in FP32, and each build tunes its own plans. FP32 sessions stay within
1.2e-7; none of their kernels changed.

**Tried first:** one block per branch doubles the `inception` time (1450-1600 us
at C = 32), because each pass fetches the same pixels again. Whole-pixel tiles
without staging only match the old kernel (717-770 us fp16): the branch warps
wait on 18 to 30 scattered loads in a row.

**HIP is unaffected.** It included this file at the time (split in the next
section), so the old gate, pooling and fine-level `inception` kernels stayed
behind `__HIPCC__`. Cross-compiled with the
pinned ROCm 10.2.0 SDK for the four default targets, all of its `gaterv3` kernels
(92 to 107 per target) have identical code, descriptors and metadata before and
after; only their order in the file differs. A changed constant in `normalize_from`
was detected in the 14 kernels that use it. Nothing was run on AMD hardware.

To repeat it on Windows or Linux without an AMD GPU, install the SDK as CI does
(`rocm[devel]==10.2.0` in its own venv, then `python -m rocm_sdk init`) and
compare `hipcc -std=c++17 -O3 -fuse-cuid=none --offload-device-only -S
--offload-arch=<target>` per kernel. Without `-fuse-cuid=none` every build
differs, because clang adds a random unit ID.

### Landed: GateRV3 HIP kernels split from CUDA

HIP's GateRV3 included CUDA's `kernels.cu`, with 11 `__HIPCC__` switches between
them. The HIP side of that file is now `hip/kernels/gaterv3/common.hpp`, with
`resize_rgb` inlined; the CUDA file has no HIP branches left.

- **HIP:** the uncompressed code objects are byte-identical before and after on all
  four default targets (`-fuse-cuid=none`), compiled with CUDA's `gaterv3` and
  `resize_rgb.cuh` absent from the tree.
- **CUDA:** the `sm_86` cubin and both PTX targets are byte-identical, so cached
  plans stay valid.
- **Still shared:** `hip/tiling/kernels.hip` includes `cuda/tiling/kernels.cu`
  (split later, see below).

### Landed: HIP tiling kernels split from CUDA

`hip/tiling/kernels.hip` and `hip/tiling/grid.h` are now HIP's own. Each side
keeps only what it launches: CUDA dropped the three kernels without a ring, HIP
the three with one.

- **HIP:** the device assembly of all five kernels is unchanged on the four
  default targets, except that one commutative `s_nor_b32` in `blend_tiles` has
  its operands swapped on `gfx10-1`.
- **CUDA:** the `compute_80` PTX of all five kernels is unchanged, except that
  `blend_tiles_ring` declares its shared array inside the function.

### Landed: GateRV3 `fp16_conv_accum` on by default

FP16, GateRV3 baseline (128 px, three pages, fresh plan caches, mean of three
rounds; PSNR and SSIMULACRA2 from round 1). "Old" is 2e5ebc9, before the rewritten
spatial kernels.

| Build and options | Batch-16 (s) | Batch-1 tile (ms) | PSNR, page-001 / 005 / 009 (dB) | SSIMULACRA2 |
|---|---:|---:|---:|---:|
| Old, defaults | 1.572 | 3.937 | 74.097 / 78.495 / 74.724 | 94.241 / 90.736 / 91.217 |
| Old, `fuse_gate_pool` | 1.565 | 3.961 | 74.097 / 78.494 / 74.722 | 94.068 / 90.794 / 91.133 |
| Old, every option | 1.494 | 3.788 | 74.089 / 78.483 / 74.719 | 94.133 / 90.849 / 91.174 |
| New, defaults | 1.411 | 3.634 | 74.096 / 78.497 / 74.728 | 94.061 / 90.755 / 91.141 |
| New, every option | **1.346** | **3.500** | 74.089 / 78.486 / 74.724 | 94.088 / 90.687 / 91.155 |

- `fp16_conv_accum` alone gives 1.351 s (two rounds), so it is the whole gain:
  FP32 accumulation cost 4.6% and bought at most 0.011 dB. It is now on;
  `fp16_conv_accum=0` restores FP32 accumulation.
- `tune_projections` alone gives 1.417 s (no gain). `fuse_silu` finds no sites in
  this model and `fp16_qkv` applies to `mixed` only.
- VRAM is 268 MiB in every row.
- **Not checked:** the IDC model, and the single RTX 4090 tile that lost 0.8 dB in
  [the sm_89 notes](cuda-sm89-blackwell-tuning.md).

### GateRV3 `fuse_silu` retired, `tune_projections` kept

`fuse_silu` fused 32-channel 3x3 convolutions with SiLU through cuDNN and skipped
sites that already had a fused kernel. `conv3x3_32_silu` takes those sites first,
so it found none in the digital or IDC model, in FP16 or mixed. The option is
still accepted, with a message; its cuDNN graph (`SiluFusion::BiasFree`) and the
`fused_silu_count` diagnostic are gone.

`tune_projections` times up to 24 cuBLASLt candidates (8 by default) by graph
replay. It retuned 11 shapes on the digital model and 7 on IDC. 128 px, mean of
four alternating rounds with fresh plan caches (medians within a round):

| Model, precision | Batch-16, default -> tuned (ms) | Batch-1 (ms) |
|---|---:|---:|
| Digital, FP16 | 41.12 -> 40.98 | 3.512 -> 3.520 |
| Digital, mixed | 48.68 -> 48.65 | 3.921 -> 3.927 |
| IDC, FP16 | 32.83 -> 32.88 | 2.486 -> 2.478 |
| IDC, mixed | 38.94 -> 38.88 | 2.882 -> 2.869 |

The first run of a new shape takes about 0.4 s longer. It stays opt-in because
another GPU may rank the candidates differently; that is not measured.

Removing `fuse_silu` changed no output: 30 tensors are bit-identical to the
previous build (GateRV3 digital and IDC with the options off and on, and ESRGAN,
which shares the cuDNN graph code; all three precisions).

### Landed: ESRGAN `conv64_res` epilogue (item 14)

Item 14 was about the tail, but the profile puts most of the time elsewhere (4x,
256 px, batch 1, fp16): `direct_3x3` 52.5%, `conv64_res` 39.5%, `upconv` 3.6%,
`hr_conv0` (cuDNN) 3.0%, `hr_conv1` 0.8%, `conv_first` 0.1%.

`conv64_res` read its one or two residuals and wrote its output 4 bytes at a
time. Each quad now transposes its results, so a lane handles 8 channels in one
16-byte access. Kernel alone, random data, 256x256 (median of 16 alternating
pairs; the two numbers are two runs):

| Use | fp16 | Mixed |
|---|---:|---:|
| RDB residual | -2.0% / -1.5% | +0.2% / -2.1% |
| RRDB residual | -3.8% / -3.6% | -1.6% / -1.0% |
| `conv_body` | -5.4% / -4.7% | -0.4% / -0.2% |

Output is bit-identical at 256x256 and 2x77x91 in every mode.

`benchmark_esrgan.py`, MangaJaNai 1300p, 3 pages, 256 px, batch 1, overlap 48,
fp16, alternating rounds:

| | 4x before | 4x after | 2x before | 2x after |
|---|---:|---:|---:|---:|
| Batch-1 tile latency (ms) | 108.55 / 109.34 | 107.79 / 107.83 | 31.42 / 31.57 | 31.07 / 31.05 |
| Raw PSNR (dB) | 53.737 | 53.737 | 59.176 | 59.176 |
| SSIMULACRA2 mean / min | 86.607 / 85.951 | 86.607 / 85.951 | 89.898 / 89.555 | 89.898 / 89.555 |
| Peak page VRAM above background (MiB) | 82 | 82 | 52 | 52 |

Mixed 4x is level (158.29 -> 157.89 ms in the one clean pair; the second was
disturbed by another GPU user and is dropped).

**Rejected, measured:**

- **The same epilogue in `direct_3x3`:** 0.5-2% slower. It has no residual to
  read.
- **FP16 accumulation in `upconv`:** the kernel is 33-36% faster (with the 16-byte
  epilogue and early weight fetch), 0.8-1.1% of the total. With the same plans, FP32
  accumulation scores higher on all three 2x pages (0.06-0.15 dB) and all eight
  synthetic inputs (2x 0.14-0.20 dB, 4x about 0.03 dB); the three 4x pages prefer
  FP16 (0.01-0.28 dB). FP32 stays under the 1-2% rule. In FP32 the other two
  changes give 1-2% of `upconv`, about 0.05% of the total.

**Not taken, computed:**

- **Batching tail strips:** the strip window already fills the free trunk memory
  (`memory.rs`), so two strips at once need a larger arena.
- **Taller `hr_conv1` tile:** 110 us per strip against 87 us to read its input at
  peak bandwidth, in 0.8% of the time.
- **Custom `hr_conv0`:** cuDNN takes 428 us per strip against 349 us at peak FP16
  rate, so at most 0.6% of the total. `conv_first` is 0.1%.
- **Dropping cuDNN for memory:** its workspace here is 0 MiB (the backlog says up to
  512) and a handle takes 2 MiB. What it does cost is 3.6-4.5 s of plan tuning on
  the first run of each shape, and 10-20 ms once cached.

### Landed: SMoSR and SPAN `conv48` and stem (backlog section 5.10)

Share of GPU time before the change (256 px, batch 1, fp16): SMoSR `conv_gate`
40-42%, `conv_silu` 36-39%, `stem` 11-13%, `conv` 4-5%, `conv_tail` 2-3%,
`conv_rgb_silu` 2%. SPAN `conv_silu` 54-55%, `conv_gate` 31%, `conv_mix` 8%,
`conv_tail` and `conv_rgb` 3% each.

- **`stem`** wrote 64 channels per pixel 2 bytes at a time and read 192 weights
  one by one. It now writes 16 bytes and reads each channel's weights in one
  8-byte load.
- **`conv_gate`** and, with FP16 accumulation, **`conv_silu`** and **`conv_mix`**:
  quads regroup the accumulators (`gather_n8`, now in `tensor_core.cuh`), so a
  lane reads and writes 8 + 4 channels in a 16-byte and an 8-byte access.
  FP32-accumulating `conv_silu` keeps the old writes: the new ones were 0.6%
  slower on SMoSR and 0.3% faster on SPAN.
- **SMoSR `conv_tail`** launches over `(w, h)`, not `(w + 4, h + 4)`.

Kernels alone, random data, 256x256, shipped source (10th percentile of 40
alternating samples, us):

| Kernel | SMoSR | SPAN |
|---|---:|---:|
| `stem_f16` / `stem_f32` | 566 -> 83 / 560 -> 83 | |
| `conv_gate_f16` / `_f32` | 282 -> 261 / 464 -> 451 | 160 -> 143 / 223 -> 222 |
| `conv_silu_f16` | 135 -> 134 | 133 -> 131 |
| `conv_tail_f16` / `_f32` | 113 -> 102 / 113 -> 101 | |

`conv_mix_f16` goes from 233 to 220 us (10th percentile over three profiles).

Whole-tile batch-1 latency through `run()`. Desktop programs kept the GPU about
25% busy, so single runs vary by 15%. Two live processes, one per build, take
turns every five calls; the figure is the median paired ratio with a bootstrap
95% interval. The same build against itself reads -0.0% [-1.7%, +1.0%].

| | 256 px | 128 px |
|---|---:|---:|
| SMoSR fp16 | **-11.5%** [-12.2, -10.6] | **-16.6%** [-17.7, -15.8] |
| SMoSR mixed | **-7.7%** [-8.6, -7.0] | -4.2% [-4.6, -3.5] |
| SPAN fp16 | **-3.6%** [-3.9, -3.1] | -11.7% [-13.3, -10.5] |
| SPAN mixed | -0.7% [-1.6, -0.2] | -1.8% [-2.3, -1.1] |

The two fp16 gains at 128 px are larger than the kernel shares explain. They
repeat with the builds swapped (-16%, -11%), but the cause was not looked into.

Pages (`benchmark_architectures.py smosr`, `benchmark_esrgan.py span-2x`,
`samples/2x-test`, 3 images, 256 px, batch 1), against Torch CUDA FP32:

| | Raw PSNR (dB) | SSIMULACRA2 mean / min | Peak VRAM above background (MiB) |
|---|---:|---:|---:|
| SMoSR fp16 | 69.888, unchanged | 89.013 / 87.995, unchanged | 34, unchanged |
| SMoSR mixed | 75.880, unchanged | 89.147 / 88.067 -> 89.156 / 88.097 | 36, unchanged |
| SPAN fp16 | 69.517, unchanged | 89.035 / 87.897, unchanged | 36, unchanged |
| SPAN mixed | 75.773, unchanged | 89.174 / 88.064, unchanged | 44 -> 47 (background varied) |

Output is bit-identical in fp16 and fp32 for both, and in mixed for SPAN, at
1x64x64, 1x45x83, 2x96x70 and 1x256x256. SMoSR mixed differs by at most 1.8e-4,
because `conv_gate_f32` now rounds once in `value * gate + middle`.

**Backlog claims that did not hold:**

- "All nine weight taps in shared memory limit occupancy": not for `conv_gate`
  and `conv_silu`, which already stream one tap at a time. It holds for the SMoSR
  tail, but streaming there (41.5 -> 27.1 KB) gained nothing.
- Taller SMoSR tiles: 12 rows were slower for `conv_silu` and no faster for
  `conv_gate`; 16 rows need 49.5 KB for `conv_gate`, over the 48 KB limit.

### Landed: MoESR projection epilogue and branch tile (item 10)

Share of GPU time before (256 px, batch 2, fp16): `expand_gate` 60%,
`project` 28%, `gate_branch_tiled` 5%, and the up, down, first and last
convolutions with their normalizations about 6%.

- **`project_k16_3tap`** read the state and wrote the state and the normalized
  output 4 bytes at a time. Quads now regroup the accumulators (`gather_n8`), so
  each access is 16 bytes.
- **`gate_branch_tiled`** kept 32 bytes per pixel in shared memory, so a warp's
  `float4` loads hit half the banks. Channels 0-3 and 4-7 are now separate
  planes.

Kernels alone, random data (10th percentile of alternating samples, two runs):

| Kernel | fp16 | Mixed |
|---|---:|---:|
| `project_full_norm`, 2x256x256 | -2.5% / +2.5% | -2.3% / +0.3% |
| `project_full_res`, 2x256x256 | -1.1% / -2.8% | -2.0% / -2.7% |
| `project_reduced_norm`, 2x128x128 | **-11.4% / -10.6%** | -5.5% / -5.4% |
| `gate_branch_tiled_full`, 2x256x256 | **-9.5% / -7.1%** | same kernel |
| `gate_branch_tiled_reduced`, 2x128x128 | -4.7% / -4.7% | same kernel |

The two full projections take 1.5-2.8 ms per call and are too noisy here to
place closer than about 2%.

Whole-tile batch-1 latency with two live processes taking turns, as for SMoSR and
SPAN, in both start orders. The process started first reads about 0.8% faster, so
the mean of the two is the result:

| | Old first | New first | Mean |
|---|---:|---:|---:|
| fp16, 256 px | -0.5% | -2.2% | **-1.3%** |
| Mixed, 256 px | -1.5% | -2.4% | **-2.0%** |
| fp16, 128 px | -2.1% | -3.7% | **-2.9%** |
| Mixed, 128 px | -1.5% | not run | |

The SMoSR and SPAN table above is old first, so it is not flattered by this.

Pages (`benchmark_architectures.py moesr`, 3 pages, 256 px), against Torch CUDA
FP32, old -> new:

| | Raw PSNR (dB) | SSIMULACRA2 mean / min |
|---|---:|---:|
| fp16 | 64.946 -> 64.944 | 87.202 / 87.019 -> 87.194 / 87.022 |
| Mixed | 68.215 -> 68.215 | 87.287 / 87.152 -> 87.281 / 87.054 |

Output is not bit-identical: the normalization sums in another order, and the
kernel edit retunes the cuDNN plans.

**Rejected, measured:** branch weights in tap order (one `float4` load for four
weights) made `gate_branch_tiled` 9-11% slower. Writing the depthwise channels of
`expand_gate` 8 bytes at a time is bit-identical but gave -0.3% (fp16), +0.3%
(mixed) and -0.9% (fp16, 128 px) of a tile.

**Not taken, computed:** the 64->256 up convolution takes 450 us against 349 us at
peak FP16 rate, and `expand_residual_norm` 425 us against 350 us to move its data.
Fusing the two saves one write and read of the 256-channel buffer, at most about
1% of the total, for a new kernel.

### Page throughput: ESRGAN, SMoSR, SPAN, MoESR

`run_tiled()` on whole pages, including tiling and the copy back, in input MPx/s:
the build before these four changes (ff1a45a) against 0abf598. Two live processes
take turns page by page; each figure uses the median time per page and is the mean
of both start orders. 3 pages (`samples/2x-test` for SMoSR and SPAN,
`samples/mscale` for the rest), 256 px tiles, batch 1 (MoESR 2), overlap 32
(ESRGAN 48).

| | Before | After | Change | Old first / new first |
|---|---:|---:|---:|---:|
| SMoSR 2x fp16 | 9.293 | 10.549 | **+13.5%** | +14.0% / +13.1% |
| SMoSR 2x mixed | 6.927 | 7.473 | **+7.9%** | +7.3% / +8.4% |
| SPAN 2x fp16 | 13.013 | 13.826 | **+6.2%** | +6.6% / +5.8% |
| SPAN 2x mixed | 9.641 | 9.691 | +0.5% | +0.5% / +0.5% |
| MoESR 4x fp16 | 0.543 | 0.550 | +1.4% | +1.4% / +1.3% |
| MoESR 4x mixed | 0.343 | 0.346 | +0.8% | +1.4% / +0.3% |
| ESRGAN 4x fp16 | 0.266 | 0.269 | +1.0% | +1.1% / +0.9% |
| ESRGAN 4x mixed | 0.175 | 0.175 | +0.1% | -0.0% / +0.1% |
| ESRGAN 2x fp16 | 0.991 | 0.996 | +0.5% | +0.6% / +0.5% |
| ESRGAN 2x mixed | 0.702 | 0.708 | +0.8% | +0.6% / +1.0% |

Read MoESR and ESRGAN as "about 1% or less": they rest on 12-26 page runs per
build. The absolute rates are low, because desktop programs used about 25% of the
GPU and two sessions were loaded. ESRGAN 2x fp16 gains less here than in its
section above (-1.1% and -1.6% tile latency), and so does MoESR mixed.

### Landed: shared edge-session arenas (item 15, second half)

An edge session now uses the base session's activation buffers instead of its
own. `SharedBuffers` (`memory.rs`) sits in each family's `SharedResources` and
keeps a weak reference per buffer slot: a request that fits the live buffer
gets that buffer, a larger one gets a new allocation.

- **No recapture needed.** The earlier note expected captured graphs to break
  when the arena grows. The buffers never grow in place: a graph keeps its own
  buffer alive, and the base shape, prepared first, is normally the largest.
- **Why sharing is safe.** All sessions of a page run one after the other on the
  tiler's stream, and none keeps data in these buffers between runs. The one
  exception is preparation, which tunes and warms up on the session's own
  stream, so `edge_runner` waits for the tiler's stream before it prepares a new
  edge session. That happens once per edge shape, not per page.
- **Dropped checks.** Seven families checked free memory for all shape buffers
  up front. That would refuse an edge session memory it no longer needs, so the
  check is now made per allocation, as the other families already did.

In-page device memory (`tiler_page_device_used_bytes`), `tiling="variable"`,
620x700 page, overlap 16:

| Model | Tile, batch | fp16 (MiB) | mixed (MiB) |
|---|---|---:|---:|
| MoESR-4x | 256 b2 | 1300 -> 1096 (**-204**) | 1332 -> 1128 (**-204**) |
| GFISRv2-4x | 256 b1 | 1116 -> 976 (**-140**) | 1196 -> 1016 (**-180**) |
| FiGSR-2x | 256 b1 | 994 -> 898 (-96) | 1002 -> 906 (-96) |
| MoSR-4x | 256 b1 | 1030 -> 936 (-94) | 1088 -> 972 (-116) |
| ESRGAN-4x | 256 b1 | 1068 -> 980 (-88) | not run |
| MoSR-T-2x | 256 b1 | 952 -> 870 (-82) | 960 -> 878 (-82) |
| SPAN-2x | 256 b1 | 908 -> 846 (-62) | 916 -> 854 (-62) |
| SMoSR-2x | 256 b1 | 898 -> 844 (-54) | 906 -> 852 (-54) |
| GateRV3, GateRV2 | 192 b2 | -10, -8 | -10, -10 |
| DAT2-4x, FDAT-M-2x | 192 b2 | -8, -8 | not run |

**Output:** two variable pages, the first page again, then a fixed page, so the
base session also runs after the edge sessions overwrote its buffers. All four
are byte-identical to the old build for the ten deterministic models. DAT2 and
FDAT are not deterministic: old against new gives 70.0-70.3 dB and 69.1-69.3 dB,
the same as old against old. Page time was not measured; the kernels and plans
are unchanged.

### Leftover runtime and build items

Measured on the build before the shared arenas unless noted. None of these
changed the code.

**Tiling kernels (§2.4).** Share of GPU kernel time on whole pages (fp16):

| Page run | Tiling | `extract` | `blend` / `copy` | `finish_strip` |
|---|---:|---:|---:|---:|
| SPAN-2x 256 b1, overlap 32 | 2.2% | 3.3 ms | 12.8 ms | 4.3 ms |
| SPAN-2x 256 b1, overlap 0 | 1.2% | 2.7 ms | 6.5 ms | - |
| SMoSR-2x 256 b1, overlap 32 | 1.7% | 3.3 ms | 12.7 ms | 4.4 ms |
| GateRV3 128 b16, overlap 16 | 0.6% | 3.8 ms | 9.4 ms | 1.6 ms |
| ESRGAN-4x 256 b1, overlap 48 | 0.1% | 0.5 ms | 3.5 ms | 1.6 ms |

Two variants, two alternating SPAN runs each against the unchanged kernels:

- 32-bit index math and a running ring row: `extract` 0 to +12%, `copy` -1 to
  +6%, `blend` -4 to -7%. The `blend` gain is about 0.07% of the page.
- 256-entry lookup table and one reciprocal per pixel: `extract` +21 to +30%,
  `finish_strip` -10 to +36%. The reciprocal would also change the output.

Not built: packing `copy_tiles` output into 4-byte stores. Reading and writing
its data at the full 192 GB/s takes 2.6 of the 6.6 ms, so it can save at most
0.5% of the fastest model's overlap-0 page.

**Pinned staging in `run()` (§2.2).** Prototype: `InferenceSession::run` copies
through two lazily pinned buffers. Transfers get about three times faster (SPAN
fp16 256 px, per call: upload 0.11 to 0.04 ms, download 0.42 to 0.13 ms), but
the CPU then copies everything once more. Whole call, negative is faster:

| Model | Pinned vs pageable | Start order swapped |
|---|---:|---:|
| SPAN-2x fp16 256 px | +1.7% | +1.6% |
| SPAN-2x fp16 512 px | +2.1% | +2.0% |
| SPAN-2x fp16 1024 px | +1.6% | - |
| SPAN-2x mixed 256 px | +1.2% | - |
| SPAN-2x mixed 1024 px | +2.5% | +2.6% |
| SMoSR-2x fp16 256 px | +1.3% | - |
| MoSR-T-2x fp16 256 px | +0.7% | - |
| ESRGAN-4x fp16 256 px | +0.9% (interval -2.3 to +2.2%) | - |

The process started first reads about 0.8% faster, so the single-order rows
overstate the loss by about that much. GateRV3 already stages through pinned
memory; whether it would gain from dropping that was not tested.

**Workspace tie-breaker (§2.5).** `buffer_bytes["workspace"]` of 13 models in
fp16 and mixed at their usual tile sizes: 0.00 MiB everywhere, except 0.01 MiB
for GateRV2 mixed and 0.50 MiB for GateRV3. The ~57 us between separately tuned
GateRV3 caches is a timing choice between GEMMs, which a workspace rule would
not settle.

**`CUDNN_HEUR_MODE_B` (§2.5).** One build that also searches mode B, each side
with a fresh plan cache; the control compares two copies of the same build:

| Session, 256 px b1 | Mode A+B | Control |
|---|---:|---:|
| MoSR-L-4x fp16 | -0.5% | +0.5% |
| GFISRv2-4x mixed | -0.3% | +0.4% |
| ESRGAN-2x mixed | +0.6% | +0.2% |
| MoESR-4x mixed | -0.5% | 0.0% |

**GateRV3 5c.** Highest live memory at any step of one 128 px fp16 tile, by
output resolution: 128 px 6.0 MiB, 64 px 4.75, 32 px 3.88, 16 px 3.44, 8 px
3.44. The arena is already 6 MiB, so nothing below full resolution can shrink it.

**MoSR `dys_offset` and `dys_scope`.** 60 us each of a 6.6 ms MoSR-T-2x tile
(fp16, 256 px). MoSR-4x and MoSR-L-4x do not use DySample.
