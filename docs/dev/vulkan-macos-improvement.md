# Vulkan on macOS: what to improve (GateRV3, Apple M4)

Handoff from the 2026-12-13 rerun at `c539c72`. Full tables are in
[gaterv3-macos.md](gaterv3-macos.md#rerun-after-the-nhwc-runtime-port-c539c72-2026-12-13).
Everything under "Suggestions" is untested unless it says otherwise.

## Where it stands

The last pre-port build is `4b454a9`. Old and new ran in the same session (old, new, new,
old), FP16, 128×128 tiles, batch 16, host tiler.

| Driver | FP16 accumulation | Old MPx/s | New MPx/s | Change |
|---|---|---:|---:|---:|
| MoltenVK | off | 1.665 | 1.445 | -13.2% |
| MoltenVK | on | 1.766 | 1.576 | -10.7% |
| KosmicKrisp | off | 1.505 | 1.290 | -14.3% |
| KosmicKrisp | on | 1.608 | 1.438 | -10.6% |

Batch-1 latency is unchanged to 5% slower. PSNR and SSIMULACRA2 are unchanged.

MoltenVK GPU time per group, batch 16:

| Group | Old (ms) | New (ms) |
|---|---:|---:|
| Convolutions | 100.7 | 117.9 |
| Local gate | 6.1 | 12.3 |
| RMSNorm | 12.7 | 14.0 |
| Everything else | 29.6 | 28.9 |
| Host time per call | 156.0 | 176.1 |

Neither M4 driver reports cooperative matrices, so only the portable kernels matter here.

## Suggestions, in order

### 1. Fix FP32 (it does not run at all)

Pipeline creation fails on both drivers:
`Threadgroup memory size (33280) exceeds the maximum threadgroup memory allowed (32768)`.

The cause is `shaders/common/conv_fp32.comp` with `BN = 8`: `BM = 4096 / BN = 512`, so the
two shared arrays take `64 × (BM + BN) = 33,280` bytes.

- Smallest thing to try: `const int BK = BN == 8 ? 8 : 16;` (16,640 bytes). Check that
  nothing on the Rust side assumes `BK = 16`, then rebuild with
  `python3 scripts/compile_shaders.py`.
- Pipelines are all built when the session prepares, and the first failure stops it. Check
  the other shaders' shared memory against 32 KiB too.
- `select_conv` does not check `max_compute_shared_memory_size` for this route. Other GPUs
  with a 32 KiB limit (common on AMD) would likely fail the same way.

Done when FP32 opens on both drivers and matches Torch FP32 at about 150 dB, as it does on
the RTX 3050.

### 2. Bring back Winograd for 3×3 convolutions

The shared NHWC runtime has no Winograd route, so `select_conv`
(`crates/pemulih-gambar-rt/src/kernels/vulkan/nhwc.rs`) falls back to GEMM. This is the likely
cause of the 17 ms convolution gap, though no per-layer profile has confirmed it. On the old
runtime, turning Winograd off cost about 22 ms per batch (171.2 → 193.8 ms on MoltenVK).

What to reuse from `4b454a9`:

- `shaders/gaterv3/conv_winograd_reuse.comp` (and `conv_winograd.comp` as the fallback).
- In `kernels/gaterv3/vulkan.rs`: `transform_winograd_filters`, the shared-memory and
  eligibility checks, and the Span fusion.

Things that differ now:

- The old kernels only handle 32 → 32 channel, stride-1 3×3 layers.
- Schema 2 packages store FP32 weights, so the filter transform needs to accept them.
- Span fusion also went away (361 dispatches now, 355 before). Restore it after the plain
  convolution, and measure it separately: it was worth only about 2 ms.
- Putting the kernel under `shaders/common/` lets the other NHWC families use it.

### 3. Find out why the local gate doubled

Do not start by rewriting the shader. `gaterv3/local.comp` does the same arithmetic as the
old `local_quartet.comp`, and both builds compile with `glslc -O`. Look at:

- Timestamp attribution. Check that the 6 ms is real by timing the local gate alone, since
  MoltenVK timestamps can move cost between neighbouring groups.
- Which variant is actually built at FP16 (`GATERV3_LOCAL` or `GATERV3_LOCAL_HALF`).
- Barriers and the activation arena layout around the dispatch.

### 4. Check the other model families

They moved to the same runtime. None were benchmarked on the M4 in this session, so a
similar loss could be there unnoticed. Compare each against its last pre-port commit.

## Smaller notes

- `fp16_accumulation=1` still gives 9–12% more throughput here, for about 5 dB of PSNR.
- `mixed` works and reaches 85.8 dB (FP16: 80.8), at about 9% less throughput on MoltenVK.
- KosmicKrisp is faster than MoltenVK at batch 1 and slower at batch 16. It returned no
  usable GPU timestamps in the earlier profiles.

## Reproducing

**Turn the layers off first.** The global Vulkan Configurator settings on this Mac force
`VK_LAYER_LUNARG_api_dump` on, which ruins timing. Either disable it in Vulkan Configurator,
or point `XDG_DATA_HOME` at an empty directory for the benchmark shell.

```sh
export VULKAN_SDK="$HOME/VulkanSDK/1.4.363.1/macOS"
export DYLD_LIBRARY_PATH="$VULKAN_SDK/lib" PGRT_SKIP_NVRTC=1 PYTHONPATH=src
export XDG_DATA_HOME="$(mktemp -d)"

cargo rustc --release -p pemulih-gambar-py -- -C link-arg=-undefined -C link-arg=dynamic_lookup
/bin/cp -f target/release/lib_native.dylib src/pemulih_gambar/_native.abi3.so
cargo build --release -p pemulih-gambar-cli
./target/release/pemulih-gambar-cli export models/1x_umzi_digital_decompress_gaterv3_1.pth \
  -o output/gaterv3-mac/gaterv3-nhwc.ummodel --kernel gaterv3

python3 scripts/benchmark_vulkan.py --torch-device mps --backends vulkan \
  --model output/gaterv3-mac/gaterv3-nhwc.ummodel --vulkan-device 0 --vulkan-device 1 \
  --vulkan-precision fp16 --tiler both \
  --reference output/gaterv3-mac/ort/torch_mps_fp32 \
  --output output/gaterv3-mac/next --warmup 1

python3 scripts/profile_vulkan.py --model output/gaterv3-mac/gaterv3-nhwc.ummodel \
  --device 0 --batch 16 --precision fp16 --runs 7
```

Plain `cp` prompts before overwriting in this shell, hence `/bin/cp -f`.

For an old-against-new run, extract the old commit outside the checkout
(`git archive 4b454a9 | tar -x -C <dir>`) and build it there the same way. Models and sample
images are not committed, so pass `--model`, `--checkpoint`, `--images` (or `--image` for the
profiler) and `--reference` as absolute paths into this checkout. The old build reads the
schema 1 package, `output/gaterv3-mac/gaterv3.ummodel`.

`output/` is ignored by Git. If the cached reference is gone, `--reference` recomputes the
missing outputs. Keep old and new on the same directory.
