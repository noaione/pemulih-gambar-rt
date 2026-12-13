# GateRV3 macOS Vulkan: Winograd restoration

2026-12-13, Apple M4, macOS 27.2.1, Python 3.13.3, Torch 2.15.0,
MoltenVK 1.4.2 and KosmicKrisp 1.4.363. Vulkan API dump layers were disabled.
Checkpoint: `models/1x_umzi_digital_decompress_gaterv3_1.pth` (SHA-256
`3e2c315094669301fdf0860276cd15e43dce91ee5f9851534d83fd340d30fd91`).
Images: `samples/input/page-{001,005,009}.jpg`. The host tiler uses 128 × 128
non-overlapping tiles, batch 16 for throughput and separately synchronized
individual batch-1 calls for tile latency. Torch MPS FP32 raw outputs and PNGs
in `output/gaterv3-mac/ort/torch_mps_fp32` are the reference. PSNR uses raw
floats with peak 1; SSIMULACRA2 uses `/opt/homebrew/bin/ssimulacra2` on PNGs.
Batch times exclude model loading, warmup, tiling, rendering and metrics.

Restored 32-channel 3×3 Winograd and its Span fusion on Apple GPUs, retaining
FP16 accumulation as an opt-in. Mean shared memory now reflects the validated
256-channel maximum; the local gate checks the weight once outside the loop.
FP32 uses a 16-channel specialization for the formerly 33,280-byte BN=8
pipeline. The previous local timestamp included mean work, unlike the old
profiler; mean now has its own group.

Fresh host-tiler comparison, default FP16, same machine and workload:

| Driver | Pre-port `4b454a9` MPx/s | Restored MPx/s | Repeat MPx/s | Batch-1 mean ms/tile | PSNR dB | SSIMULACRA2 mean |
|---|---:|---:|---:|---:|---:|---:|
| MoltenVK | 1.656 | 1.636 | 1.645 | 18.12 | 80.810 | 92.235 |
| KosmicKrisp | 1.490 | 1.481 | 1.484 | 15.80 | 80.809 | 92.164 |

The earlier post-port measurements were 1.445 and 1.290 MPx/s respectively.
Seven-run batch-16 MoltenVK profile: 156.4 ms host median, compared with
156.1 ms from the fresh pre-port run. The restored profile has 355 dispatches,
103.2 ms convolution, 5.84 ms local gate and 2.94 ms mean. Timestamps are
approximate and can attribute work to adjacent groups.

| Driver / precision | Image | Batch-16 inference s | Batch-16 MPx/s | Batch-1 mean ms/tile | Raw PSNR dB | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| MoltenVK FP16 | page-001.jpg | 1.703 | 1.649 | 18.91 | 80.39 | 94.28 |
| MoltenVK FP16 | page-005.jpg | 1.731 | 1.622 | 17.41 | 84.40 | 91.02 |
| MoltenVK FP16 | page-009.jpg | 1.716 | 1.636 | 18.03 | 79.16 | 91.40 |
| KosmicKrisp FP16 | page-001.jpg | 1.893 | 1.484 | 15.85 | 80.41 | 94.30 |
| KosmicKrisp FP16 | page-005.jpg | 1.898 | 1.480 | 15.77 | 84.33 | 90.94 |
| KosmicKrisp FP16 | page-009.jpg | 1.899 | 1.479 | 15.78 | 79.16 | 91.24 |
| MoltenVK FP32 | page-001.jpg | 3.207 | 0.876 | 27.21 | 151.72 | 96.16 |
| MoltenVK FP32 | page-005.jpg | 3.225 | 0.871 | 26.57 | 152.66 | 96.23 |
| MoltenVK FP32 | page-009.jpg | 3.206 | 0.876 | 27.12 | 150.99 | 93.57 |
| KosmicKrisp FP32 | page-001.jpg | 4.319 | 0.650 | 35.94 | 151.72 | 96.21 |
| KosmicKrisp FP32 | page-005.jpg | 4.336 | 0.648 | 36.46 | 152.67 | 96.72 |
| KosmicKrisp FP32 | page-009.jpg | 4.331 | 0.648 | 35.93 | 151.00 | 93.66 |

The FP32 table precedes the final local and mean shader changes. A final rerun
matched its raw-float PSNR exactly: 151.738 dB on MoltenVK and 151.743 dB on
KosmicKrisp; its full results are in `output/gaterv3-mac/fp32-final/report.json`.
Metal `currentAllocatedSize`
reported background 475,136 bytes. FP16 batch-16 sampled peak deltas were
222,478,336 bytes on MoltenVK and 299,122,688 bytes on KosmicKrisp; these are
Metal device allocation readings, not an allocator-specific VRAM count. The
same values were recorded for all three images. Batch-1 peaks and all individual
tile timings, image coordinates, per-image memory samples and exact setup are in
`output/gaterv3-mac/restored/report.json`; FP32 is in `fp32-fixed/report.json`,
and the repeat and old build are in `restored-repeat/report.json` and
`winograd-old-comparison/report.json`. `output/` is ignored by Git.

Reproduce with the environment and commands in
[vulkan-macos-improvement.md](vulkan-macos-improvement.md#reproducing), using
`--tiler host --ssimulacra2 /opt/homebrew/bin/ssimulacra2` and separate output
directories. The old build must use the schema 1 package and absolute input paths.

With `--vulkan-option fp16_accumulation=1`, the same full host-tiler workload
measured 1.762 MPx/s, 18.00 ms/tile, 75.528 dB and 92.022 SSIMULACRA2 on
MoltenVK, and 1.599 MPx/s, 15.33 ms/tile, 75.533 dB and 92.045 SSIMULACRA2
on KosmicKrisp. This option trades roughly 5.3 dB PSNR for throughput; it is
not enabled by default. The batch-16 sampled peak deltas matched the default
FP16 run. Per-image measurements:

| Driver | Image | Batch-16 inference s | Batch-16 MPx/s | Batch-1 mean ms/tile | Raw PSNR dB | SSIMULACRA2 |
|---|---|---:|---:|---:|---:|---:|
| MoltenVK | page-001.jpg | 1.592 | 1.764 | 18.84 | 76.10 | 94.20 |
| MoltenVK | page-005.jpg | 1.597 | 1.759 | 17.89 | 78.92 | 90.74 |
| MoltenVK | page-009.jpg | 1.594 | 1.762 | 17.26 | 73.31 | 91.13 |
| KosmicKrisp | page-001.jpg | 1.756 | 1.600 | 15.58 | 76.10 | 94.16 |
| KosmicKrisp | page-005.jpg | 1.756 | 1.599 | 15.16 | 78.93 | 90.80 |
| KosmicKrisp | page-009.jpg | 1.756 | 1.599 | 15.24 | 73.32 | 91.17 |

The complete measurements are in `output/gaterv3-mac/restored-accum/report.json`.

Median per-image batch-16 inference times / median per-image batch-1 tile
latencies, respectively: default FP16 MoltenVK 1.716 s / 18.03 ms,
KosmicKrisp 1.898 s / 15.78 ms; FP16 accumulation MoltenVK 1.594 s /
17.89 ms, KosmicKrisp 1.756 s / 15.24 ms; earlier FP32 MoltenVK 3.207 s /
27.12 ms, KosmicKrisp 4.331 s / 35.94 ms.
