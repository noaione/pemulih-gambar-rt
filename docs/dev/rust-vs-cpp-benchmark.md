# Rust Runtime vs C++ Runtime Benchmark

This compares the Rust runtime (`umzi_native_rs`, branch `crabby`) with the C++
runtime (`pemulih_gambar` 0.0.9 installed in `C:\Python314`). It measures speed,
accuracy and VRAM. The run's working files were deleted once these numbers
were recorded.

## Method

- **Machine:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), driver 610.62.
- **Precision:** FP16 for every kernel.
- **Settings and images:** tile, batch, overlap and sample folder per family come
  from `scripts/benchmark_architectures.py`. GateRV3 uses the AGENTS.md
  baseline: 128-pixel tiles, batch 16, `samples/input`.
- **Models:** GateRV2 and MoSR were exported from the benchmark checkpoints into
  a temporary folder. The other families use the existing packages in
  `output/`, which match the benchmark checkpoints.
- **Rounds:**
  - Kernels run one at a time.
  - Each build first runs once to warm its own plan cache.
  - Then 5 interleaved rounds, alternating which build runs first.
  - Every run is a fresh process.
- **Timing:**
  - Page time is `run_tiled` wall time per image (median of 3 calls),
    summed over the images.
  - Batch time is the median of 10 host-to-host `run` calls of one family
    batch of real tiles.
  - Tile latency comes from individual synchronized batch-1 `run` calls, one per
    tile of the first image.
- **VRAM:** sampled over NVML every 2 ms by the parent process, as the peak above
  the background level. The table shows the median across rounds.
- **Accuracy:** the first round's raw float `run_tiled` outputs, Rust against C++:
  PSNR with peak 1, max absolute difference, and SSIMULACRA2 on the rendered PNGs.

## Results

A ratio is Rust time divided by C++ time; below 1 means Rust is faster.

| Kernel | C++ pages ms | Rust pages ms | Pages ratio (min–max) | Batch ratio | Tile latency ratio | VRAM C++ / Rust MiB | Rust vs C++ output |
|---|---:|---:|---|---:|---:|---|---|
| GateRV2 | 1605.6 | 1601.7 | 0.997 (0.996–1.008) | 0.999 | 1.001 | 300 / 300 | identical |
| MoESR | 6665.2 | 6639.4 | 0.997 (0.991–0.997) | 0.997 | 0.997 | 466 / 466 | tuning only (see below) |
| GFISRv2 | 3704.4 | 3685.6 | 0.995 (0.992–0.997) | 0.999 | 0.998 | 536 / 536 | identical |
| SMoSR | 2131.1 | 2112.8 | 0.992 (0.989–0.998) | 0.997 | 0.991 | 336 / 336 | identical |
| FiGSR | 10996.6 | 10984.2 | 0.999 (0.999–1.000) | 0.996 | 0.999 | 388 / 388 | identical |
| MoSR | 3930.4 | 3899.7 | 0.993 (0.990–0.993) | 0.999 | 1.001 | 576 / 576 | tuning only (see below) |
| GateRV3 | 1604.9 | 1600.2 | 0.997 (0.996–1.002) | 0.996 | 0.988 | 286 / 286 | identical |

- **Speed:** Rust is the same as C++ or up to 0.8% faster on whole pages, and
  within noise on batch calls and tile latency.
- **VRAM:** peaks are the same on every kernel.
- **Accuracy:**
  - Five kernels are bitwise identical to C++.
  - MoESR differs from C++ by PSNR ≥ 62.4 dB (max abs 0.034). MoSR differs by
    PSNR ≥ 73.3 dB (max abs 0.00098).
  - Both differences come from cuDNN algorithm tuning: each build keeps its own
    plan cache, and FP16 results depend on the algorithm the tuner picks.
    - MoESR: Rust's output is bitwise identical to a C++ run that retuned from
      an empty cache.
    - MoSR: two C++ tunings differ from each other by more (about 68 dB) than
      Rust differs from C++.

## Fix found by this benchmark

The first run showed host-to-host `run` calls about 1% slower in Rust on
GFISRv2 and MoSR, the families with large outputs. The FP16 output was
zero-filled in a `Vec` and then moved into NumPy, while the C++ binding writes
into `np.empty`. `run` now writes straight into a NumPy array created with
`zeros`, which uses `calloc` and so isn't filled twice. The batch ratios above
were measured after this fix.
