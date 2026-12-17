# SPAN HIP migration

Status: SPAN HIP is implemented for the FP16/mixed NHWC half path on
gfx11/gfx12 (WMMA) and gfx10 (shared scalar fallback), plus an NHWC FP32
reference path (see `hip-fp32.md`).

## Workload

From [the SPAN handoff](handoff-span.md): `span-2x`, checkpoint
`models/illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors`,
three images in `samples/2x-test`, batch 1, tile 256, overlap 32, even tiling
with centered overlap. The tensor benchmark additionally measures each tile in
an isolated batch-1 call; the GPU-tiled benchmark measures full `run_tiled`
pages with uint8 output.

## Implementation

- `crates/pemulih-gambar-hip/build.rs` now builds per-family code objects
  (`GATERV3_IMAGES`, `SPAN_IMAGES`) and picks `kernels_gfx10.hip` for gfx10
  targets.
- `crates/pemulih-gambar-hip/hip/kernels/span/kernels_gfx10.hip` is the scalar
  first pass using `common/non_matmul.hpp` (FP16 input, FP32 accumulation).
- `crates/pemulih-gambar-hip/hip/kernels/span/kernels.hip` is the optimized
  RDNA3/RDNA4 WMMA path: 8x16/16x16 pixel tiles, haloed input tile staged in
  LDS, per-tap weight panel staged in LDS, `OutTiles=3` (all 48 outputs in one
  wave), fused SiLU/gate/tail epilogues.
- `crates/pemulih-gambar-rt/src/kernels/span/hip.rs` implements the HIP
  session: FP16 OHWI weight packing with FP32 biases, arena layout, graph
  capture, host I/O, and shared HIP page tiling.
- `crates/pemulih-gambar-rt/src/kernels/hip_page.rs` is the shared HIP page
  walker for single-plan sessions. It also fixes the missing destination
  pointer in the existing GateRV3 HIP `blend_tiles` call.
- `scripts/benchmark_architectures.py` and `scripts/benchmark_esrgan.py` accept
  `hip-fp16` / `hip-mixed`; `scripts/reference/nvml.py` falls back to
  `/sys/class/drm/card*/device/mem_info_vram_used` when NVML is unavailable.

## Results on RX 9060 XT (gfx1200)

Torch FP32 reference was measured once; later runs use `--timing-only` so only
latency and VRAM are recorded (no new PNG/NPY artifacts). Logs and reports are
under `output/hip/span-baseline/span-2x/batch-1/` and `output/hip/span-*.log`.

Device VRAM below is the sysfs device-wide usage; background before setup was
57.2 MiB.

| SPAN fp16 run | Batch-1 ms/tile | Batch-16 MPx/s equivalent | GPU page ms/page | MPx/s | Peak VRAM MiB (above bg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Torch ROCm FP32 (reference) | 7.224 / 7.251 / 7.238 | 6.50–6.78 | — | — | 578.6 (521.4) |
| HIP scalar baseline (non-matmul) | 9.20–9.27 | 5.07–5.29 | 846–877 | 5.3 | 275.7 (218.5) tensor / 371.8 (314.6) page |
| HIP WMMA direct | 3.02–3.10 | 15.1–16.2 | — | — | 275.6 (218.4) |
| HIP WMMA + LDS weights | 2.41 | — | — | — | — |
| HIP WMMA + LDS weights + halo | 2.15 | — | — | — | — |
| HIP WMMA tiled 16x16 (final) | 2.36–2.39 | 19.7–20.8 | 174–202 | 23.3–25.9 | 275.6 (218.4) tensor / 371.7 (314.5) page |

Best direct 256x256 session timing was 1.83 ms (1.60 ms summed GPU kernel time
in `rocprofv3`: conv_silu 78.0 us x12, conv_gate 76.3 us x6, conv_mix 86.0 us,
conv_tail 57.8 us, conv_rgb 43.3 us, pack 20.5 us). The official
`benchmark_esrgan.py` numbers above include its Python/Torch host path.
Optimized page output matches the scalar HIP path and Torch FP32 at 73.35 /
73.60 / 72.71 dB raw PSNR and 87.91 / 89.46 / 89.96 SSIMULACRA2 (`output/hip/span-verify.log`).

## Optimization log

| Pass | Result | Decision |
| --- | --- | --- |
| First HIP version: scalar `non_matmul` convs | 9.24 ms/tile baseline, 72 dB PSNR | baseline kept as gfx10 fallback |
| WMMA direct 3x3, `OutTiles=3`, block 128 | 3.06 ms/tile, 72.1 dB | kept |
| Block 256 threads | 2.41 ms vs 2.51 ms | kept |
| Stage each tap's weight panel in LDS | 2.15 ms vs 2.41 ms | kept |
| Stage haloed input tile in LDS (8x16) | 1.96 ms vs 2.15 ms | kept |
| Tile height 4 (128 threads) | 2.48–2.64 ms | reverted (less weight reuse) |
| Tile height 12 | 1.95 ms | reverted (tie, more LDS) |
| Tile height 16 (512 threads) | 1.83 ms, GPU profile 1.60 ms | kept |
| FP16-accumulating WMMA | 1.97 ms, PSNR 61.3 dB | reverted (slower and less accurate) |

Tried and dropped: FP16 accumulation (slower on gfx12 here and loses 11 dB),
smaller tiles (4/12 rows; 4 was slower, 12 was a tie), and the shared scalar
fallback on gfx12 (still kept for gfx10). Phase 1.8 shared-conv48 trial:
256-thread/2-row-per-wave variant measured 2.74 ms/tile vs 2.38 baseline (less
latency hiding, more VGPRs); 512-thread weight double-buffering measured
2.424 ms/tile vs 2.375 (barrier savings did not offset extra LDS); reverted.
The scalar gfx10 wrappers received matching `__launch_bounds__` in Pass 2. The optimized path is compute-bound at
about 34 TFLOPS over the whole tile; remaining time is dominated by the 12
`conv_silu` plus 6 `conv_gate` launches per tile.

## Verification

- FP16/mixed tensor parity against Torch FP32 on `(1,64,64)`, `(2,97,131)`,
  `(1,1,1)`, `(3,20,47)`: 72.1–80.7 dB (fp16), 73.2–83.3 dB (mixed).
- Page layouts `fixed`, `variable`, `even`, `fewest-even` with overlaps 0/19
  and centered/linear feathering all return finite `(330,402,3)` pages on a
  165x201 stress page.
- Page raw PSNR vs Torch FP32 npy: 73.345 / 73.598 / 72.713 dB; SSIMULACRA2
  87.909 / 89.457 / 89.963. Log: `output/hip/span-verify.log`.

## Reproduce

```bash
export VIRTUAL_ENV=/root/dev/rocm-sdk
export PATH=/root/dev/rocm-sdk/bin:$PATH
export ROCM_PATH=$VIRTUAL_ENV/lib/python3.14/site-packages/_rocm_sdk_devel
export HIPCXX=/root/dev/rocm-sdk/bin/hipcc
export LD_LIBRARY_PATH=$ROCM_PATH/lib
export PGRT_SKIP_NVRTC=1
export PYTHONPATH=$PWD/src:$PWD/scripts
target/release/pemulih-gambar-cli export \
  models/illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors \
  -o output/hip/span_s_2x.ummodel --kernel span
maturin develop --release --features hip --skip-install
python scripts/benchmark_esrgan.py span-2x fp32 --output output/hip/span-baseline
python scripts/benchmark_esrgan.py span-2x hip-fp16 --native-model output/hip/span_s_2x.ummodel \
  --output output/hip/span-baseline --timing-only --tag final
python scripts/benchmark_esrgan.py span-2x hip-fp16 --native-model output/hip/span_s_2x.ummodel \
  --gpu-tiled --output output/hip/span-baseline --timing-only --tag final
```

## Pass 4 completion update (page tiler, standalone modules)

- Shared page walker now uses lazily loaded standalone tiling module, cached
  tiling kernel handles and async ring-strip downloads. Interleaved ring-strip
  page (2000x1404, tile 128, batch 4, overlap 19 centered, uint8): 112.35 ->
  108.68 ms (24.99 -> 25.84 MPx/s); page peak VRAM 280.6 -> 295.3 MiB from
  the second tiling HSACO module load; tiled output bit-identical old vs new.
