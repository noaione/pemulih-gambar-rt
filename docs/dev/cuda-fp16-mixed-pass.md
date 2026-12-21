# CUDA FP16 and mixed pass

Work through the backlog in `sandbox/cuda-fp16-mixed-ideas.md`, phases 1-3.
Each claim below is either measured here or marked as computed.

## Host and method

- RTX 3050 Laptop (`sm_86`, 4 GiB, WDDM, driver 610.62), Windows 11,
  `C:\Python314\python.exe`, extension built with
  `VIRTUAL_ENV=C:/Python314 maturin develop --release --skip-install`.
- Packages exported with `python -m pemulih_gambar export` into
  `output/cuda-fp16-mixed/models/`; plan cache `output/cuda-fp16-mixed/cache`
  shared by both builds of every A/B.
- A/B: the HEAD build and the candidate build are copied to separate scratch
  package folders and run alternately in fresh processes with the same inputs.
- Bit-exactness: SHA-256 of the `run_tiled` u8 page. For families that are not
  deterministic run to run (DAT2, FDAT), the candidate is compared against the
  noise between two baseline runs.

### Measurement limits found on this host

- **NVML lags allocations on WDDM.** A probe that allocated 141 MiB with
  `cuMemAlloc` showed no change in `nvmlDeviceGetMemoryInfo` "used", which then
  jumped later; `cuMemGetInfo` tracked every allocation exactly. Short-lived
  buffers (such as the tiler's per-page arena) never show up in NVML samples.
- **The Python bindings hold the GIL for the whole `run`/`run_tiled` call.**
  A sampler thread in the same process, like `scripts/reference/nvml.py`'s
  `NvmlSampler`, therefore only samples before and after a call, never during it.
  Releasing the GIL is not a drop-in fix: another thread blocked on the session
  mutex while holding the GIL would deadlock the call when it reacquires the GIL.
- **`cuMemGetInfo` is per process on WDDM**: a second process sees none of the
  benchmark's allocations.
- Result: in-page VRAM peaks cannot be sampled here. Phase 1 reports exact
  resident memory between pages (`cuMemGetInfo`, in process) and computes the
  in-page saving from the arena layout.
- Page timing on this laptop drifts by up to 20% between processes under
  sustained load (GateRV3 b16 page totals 1645-2032 ms in one session, 1545-1560
  ms in another). Effects under ~1% are not resolvable.

## Phase 1: shared tiler and runtime

### Measured costs behind the backlog claims

| Operation (this host) | Cost | Backlog claim |
|---|---:|---|
| `nvmlDeviceGetHandleByUUID` | 0.9 us | 0.5-3 ms per allocation |
| `nvmlDeviceGetMemoryInfo` | 1.6 us | - |
| `cuEventCreate` + destroy | 1.5 us | worth pooling |
| `cuMemAlloc` + free | ~45 us/MiB (8 MiB 0.55 ms, 128 MiB 5.6 ms, 512 MiB 16 ms) | 0.5-3 ms per page |
| `cuMemAllocHost` + free | ~250 us/MiB | 2-10 ms per raw page |

### Landed: zero-copy CUDA graph I/O (item 1)

`KernelSession::device_io(shape)` returns the device buffers the session's
CUDA graph reads and writes. `PageTiler` extracts tiles straight into them and
blends from them, so the two full-batch `cuMemcpyDtoDAsync` per batch disappear
and the tiler no longer reserves `tile_input`/`tile_output` in its arena.
Sessions without a graph (`enable_cuda_graph=False`, or capture failed) return
`None` and the tiler uses a fallback tile buffer it frees after the page.

- All 11 CUDA families implement it. GateRV3 exposes its buffers only when the
  tile shape needs no padding (otherwise its pad/crop path runs); GateRV2 only
  for the prepared request shape. GateRV3's graph path now skips its copies
  when given its own buffers, like the other families already did.
- DAT2/FDAT place `stage_in`/`stage_out` inside the activation arena. This is
  safe because every extract, graph launch and blend of a batch is ordered on
  the tiler's one stream, so the next extract starts after the previous blend.

| Check (fp16 unless noted) | Result |
|---|---|
| GateRV3 128 b16: even ov0, even ov16, variable (edge sessions), no graph (fallback), mixed | identical page hashes |
| SPAN-2x 256 b1 ov32, ESRGAN-4x 256 b1 ov48 | identical page hashes |
| FDAT-M-2x 128 b2 ov16 | base vs base: max 1 LSB, 0.8845% values differ; base vs candidate: max 1 LSB, 0.8877% |
| DAT2-4x 128 b1 ov16 | base vs base: max 1 LSB, 2.3644%; base vs candidate: max 1 LSB, 2.3643% |

VRAM: the in-page peak drops by the removed tile buffers, computed as
`batch x 3 x (tile^2 + (scale x tile)^2) x 2 B` for FP16:

| Workload | Saved per page |
|---|---:|
| GateRV3 1x, 128, b16 | 3.0 MiB |
| SPAN 2x, 128, b16 | 7.5 MiB |
| any 4x, 128, b16 | 25.5 MiB |
| ESRGAN 4x, 256, b1 | 6.4 MiB |

Resident memory between pages is unchanged (GateRV3 b16: 180 MiB both builds).
Speed: the removed copies are ~66 MiB (GateRV3) and ~165 MiB (SPAN 2x b16) of
DRAM traffic per 2000x1404 page, i.e. ~0.1% and ~0.25% of page time. The A/B
medians (GateRV3 1750 vs 1750 ms; SPAN 465 vs 456 ms) agree but are within the
host's drift, so no speed gain is claimed.

### Not landed, with reasons

- **NVML handle cache (item 2)**: the lookup it removes costs 0.9 us.
- **`CudaEvent` pool (item 2)**: 1.5 us per create/destroy pair, two per strip.
- **Cached tiler arena (item 2)**: implemented and measured, then reverted. It
  saves one `cuMemAlloc`/free per page (~0.9 ms on a 20 MiB GateRV3 arena, 0.17%
  of a 520 ms page; A/B within noise) but keeps the whole arena resident between
  pages: +18 MiB for GateRV3 pages, ~150 MiB or more for 4x pages.
- **Pinned staging reuse for raw FP32 pages**: same trade at ~250 us/MiB, but the
  buffer kept would be up to 1.6 GiB of pinned RAM for a 4x 4K page; raw output
  is a benchmark path.

### Other findings

- GateRV2 CUDA fails with `cuLaunchKernel: invalid argument` for both `run` and
  `run_tiled` (fp16, mixed; batch 1-16; with or without graphs) on this host.
  The installed 0.2.1 release fails the same way, so it predates this pass.
- DAT2 and FDAT CUDA FP16 are not deterministic run to run (±1 LSB on 0.9-2.4%
  of u8 values).
- `estimate_tiled_memory` still counts the tile buffers, so it now overestimates
  graph sessions by the amounts above (safe direction).
