# Export and inspect `.ummodel` packages

Checkpoints can be exported either through the standalone `pemulih-gambar-cli` binary (`read`, `backends`, `export`, and `run`) or directly from Python via `pemulih_gambar.export_model()` / `python -m pemulih_gambar export`. `pemulih-gambar-cli backends` shows which GPU backends were compiled and which currently have a usable runtime and device. Both `pemulih-gambar-cli read` and `python -m pemulih_gambar read` inspect `.ummodel` metadata without initializing CUDA, and inference runs through `InferenceSession` as shown in the [quickstart](quickstart.md).

## Get `pemulih-gambar-cli`

Download `pemulih-gambar-cli-windows-x64.exe`, `pemulih-gambar-cli-linux-x64`, or `pemulih-gambar-cli-macos-arm64` from [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases) (or [GitHub Actions](../.github/workflows/build.yml)), or build it from source:

```powershell
cargo build --release -p pemulih-gambar-cli
```

## Export a checkpoint

```powershell
pemulih-gambar-cli export --help
pemulih-gambar-cli export CHECKPOINT -o MODEL.ummodel [--kernel FAMILY]
python -m pemulih_gambar export CHECKPOINT -o MODEL.ummodel [--kernel FAMILY]
```

In Python, call `pemulih_gambar.export_model()`:

```python
import pemulih_gambar as pg

info = pg.export_model("checkpoint.safetensors", "model.ummodel", kernel=None)
print(info.family_name, info.supported, info.path)
```

The exporter detects the architecture automatically on CPU (no PyTorch or CUDA runtime required); passing `--kernel` makes export fail if the detected family does not match. The output path must end in `.ummodel`. Packages are validated before replacing the destination file, embed the source checkpoint's SHA-256 digest, and produce byte-identical output on repeated runs.

## Check available backends

```powershell
$env:CUDA_HOME = "C:\Python314\Lib\site-packages\nvidia\cu13"
$env:CUDNN_HOME = "C:\Python314\Lib\site-packages\nvidia\cudnn"
pemulih-gambar-cli backends
```

The command probes compiled backends for a working runtime and usable device. CUDA and cuDNN roots are searched separately, so set `CUDA_HOME` and `CUDNN_HOME` (or `CUDNN_ROOT`) when they are installed in different package trees. It does not check optional model-specific libraries such as cuFFT. You can still use repeated `--dll-dir` options to supply exact folders containing DLLs.

## Supported checkpoints and topologies

`gaterv3`, `gaterv2`, `mosr`, `esrgan`, and `fdat` accept compatible architecture configurations (within their supported channel and depth limits). `moesr`, `gfisrv2`, `smosr`, `figsr`, `dat2`, and `span` currently target the specific checkpoint topologies below and reject checkpoints with different layer counts or channel sizes.

| Family (`--kernel`) | Reference checkpoint | Scale | Topology / constraints |
| --- | --- | ---: | --- |
| `gaterv3` | `1x_umzi_digital_decompress_gaterv3_1.pth` | 1× | 32 base channels, 16 px alignment (4 encoder/decoder levels) |
| `gaterv3` | `1x_umzi_idc_gaterv3.safetensors` | 1× | IDC variant, 32 base channels, 8 px alignment (3 encoder/decoder levels) |
| `gaterv2` | `1x_umzi_dehalftone_gater2_v1_smooth.safetensors` | 1× | RGB 1×, 16–64 base channels (divisible by 16), 1–4 encoder/decoder levels |
| `moesr` | `4x_dwtp_ds_moesr_v2.pth` | 4× | DWTP DS direct-shuffle topology (64 channels, 9 groups) |
| `mosr` | `4x_umzi_digital_art_mosr_v2.pth` | 4× | 64 channels, 24 blocks, 7×7 depthwise, `gps` 4× tail (also supports `mosr-l` 17×17 and `mosr-t` 2× `dys`) |
| `gfisrv2` | `4x_wtp_MangaScale_GfisrV2.pth` | 4× | MangaScale topology (48 channels, 24 blocks, direct shuffle) |
| `smosr` | `2x_enhancr_da_smosr_v1.safetensors` | 2× | 48 channels, 6 blocks (2+3+1), direct 2× shuffle |
| `figsr` | `2x_enhancr_da_figsr.safetensors` | 2× | 32 channels, 24 blocks (2×12), direct 2× shuffle |
| `esrgan` | `4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth`, `2x_MangaJaNai_1300p_V1_ESRGAN_75k.pth` | 4×, 2× | RRDBNet with old or new key names. RGB in and out, 1–64 blocks, 16–256 filters, 8–128 growth channels (both divisible by 8), up to 3 upsampling stages, optional 2× or 4× pixel unshuffle. ESRGAN+ (`conv1x1`) is rejected. 64 filters with 32 growth channels get the fused kernels |
| `dat2` | `4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors` | 4× | Fixed DAT2 topology: 180 embed dim, 6 groups × 6 blocks, 6 heads, split 8×32, SGFN 360, feature 64 |
| `span` | `2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors` | 2× | SPAN-S: 48 channels, 6 blocks, 2× pixel shuffle. The checkpoint must contain `no_norm` |
| `fdat` | `2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors`, `4x_IllustrationJaNai_V3detail_FDAT_M_40k_fp16.safetensors`, `4x_IllustrationJaNai_V3detail_FDAT_XL_27k_bf16.safetensors` | 2×, 4× | `transpose+conv` upsampler only, 8×8 windows and 30 channels per head. Sessions open 120-channel (FDAT-M) and 180-channel (FDAT-XL) models |

Examples:

```powershell
pemulih-gambar-cli export models/1x_umzi_digital_decompress_gaterv3_1.pth -o output/native/gaterv3.ummodel
pemulih-gambar-cli export models/1x_umzi_dehalftone_gater2_v1_smooth.safetensors -o output/native/gaterv2.ummodel --kernel gaterv2
pemulih-gambar-cli export models/4x_dwtp_ds_moesr_v2.pth -o output/native/moesr.ummodel --kernel moesr
pemulih-gambar-cli export models/4x_umzi_digital_art_mosr_v2.pth -o output/native/mosr.ummodel --kernel mosr
pemulih-gambar-cli export models/4x_wtp_MangaScale_GfisrV2.pth -o output/native/gfisrv2.ummodel --kernel gfisrv2
pemulih-gambar-cli export models/2x_enhancr_da_smosr_v1.safetensors -o output/native/smosr.ummodel --kernel smosr
pemulih-gambar-cli export models/2x_enhancr_da_figsr.safetensors -o output/native/figsr.ummodel --kernel figsr
pemulih-gambar-cli export models/mjn/4x_MangaJaNai_1300p_V1_ESRGAN_75k.pth -o output/native/mjn_4x_1300.ummodel --kernel esrgan
pemulih-gambar-cli export models/illustjanai/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors -o output/native/illustjanai_dat2_4x.ummodel --kernel dat2
pemulih-gambar-cli export models/illustjanai/2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16.safetensors -o output/native/span_s_2x.ummodel --kernel span
pemulih-gambar-cli export models/illustjanai/2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors -o output/native/fdat_m_2x.ummodel --kernel fdat
```

> [!NOTE]
> Earlier schema 1 SMoSR packages only supported `"mixed"` and `"fp16"`. Re-export the checkpoint to get a schema 2 package if you want `"fp32"` mode.
>
> GateRV3 packages are schema 2 since the FP32 mode was added: they store FP32 weights. Schema 1 GateRV3 packages (FP16 weights) still open in every mode, but `"fp32"` then runs with FP16-rounded weights. Re-export for exact FP32 output.

## Inspect a package

You can validate a `.ummodel` file and inspect its metadata without initializing CUDA or loading the CUDA runtime:

```powershell
pemulih-gambar-cli read output/native/moesr.ummodel
python -m pemulih_gambar read output/native/moesr.ummodel
python -m pemulih_gambar read --json output/native/moesr.ummodel
```

In Python, call `pemulih_gambar.peek_model()`:

```python
import pemulih_gambar as pg

info = pg.peek_model("output/native/moesr.ummodel")
print(info.family_name, info.supported, info.problems)
```

`peek_model()` verifies the container header, SHA-256 checksum, kernel family, payload schema, and declared architecture:
- If the file is truncated, malformed, or fails its checksum, it raises `ValueError`.
- If the file is well-formed but unsupported by this build, `info.supported` is `False` and `info.problems` explains why (the CLI `read` command exits non-zero in both cases).
- Shape-dependent validation still runs when `InferenceSession` opens or prepares the model.

## Run a quick CLI inference test

`pemulih-gambar-cli run` reads one PNG, runs inference, and saves the result as PNG. It converts the input to RGB, normalizes pixels to `[0, 1]`, and discards alpha. By default it performs two warm-up runs, then prints each timed run and a summary. Timings include synchronous inference and host transfers; model loading and shape preparation are shown separately, while warm-up and PNG decoding/encoding stay outside timed runs. In tiled mode, the first pass prepares tile shapes and plans; with `--warmup 0`, that setup is included in the first timed pass.

```powershell
pemulih-gambar-cli run --model output/native/moesr.ummodel --input input.png --output output.png --precision mixed --warmup 2 --runs 5 --cache-dir output/cache
```

Repeat `--backend` and `--precision` to benchmark their cross product. Each pair gets its own session, cache status, warm-up, and timed runs; every timed line names its backend and precision. The summary reports timings for every successful pair and calls out the fastest and slowest using median latency. Add `--tile-size` to enable GPU page tiling; `--batch-size` sets the maximum tiles per GPU batch (default `1`), and `--overlap` sets shared source pixels (default `0`). `--tiling` selects `fixed` (default), `variable`, `even`, or `fewest-even`; `--overlap-method` selects `centered` (default) or `linear` blending. These options require `--tile-size`. Without `--tile-size`, the command keeps direct single-shape inference. For example:

```powershell
pemulih-gambar-cli run --model output/native/moesr.ummodel --input input.png --output output.png --backend cuda --backend vulkan --precision mixed --precision fp16 --tile-size 256 --batch-size 2 --overlap 0 --tiling fixed --overlap-method centered --warmup 2 --runs 5
```

Pass repeatable `--kernel-option NAME=VALUE` arguments to customize kernel behavior; an unscoped option is sent to every selected pair. Since CUDA and Vulkan accept different options, prefix backend-specific ones with `cuda:`, `vulkan:`, or `hip:`. For example, a GateRV3 matrix can set `fp16_qkv` only for CUDA and `fp16_accumulation` only for Vulkan:

```powershell
pemulih-gambar-cli run --model output/native/gaterv3.ummodel --input input.png --output output.png --backend cuda --backend vulkan --precision mixed --precision fp16 --kernel-option cuda:fp16_qkv=1 --kernel-option vulkan:fp16_accumulation=1 --cache-dir output/cache
```

Backend-scoped options require an explicit `--backend`; `--backend auto` cannot select between different backend option sets. See [model-specific kernel options](quickstart.md#4-model-specific-kernel_options) and [Vulkan options](vulkan.md#options) for supported names and values. The older `--option` spelling remains an alias.

Use `--warmup 0` to skip warm-up or `--runs N` to choose the number of measured passes. The report includes cache status, model load time, plan tuning time (the runtime's `plans` stage, included in shape setup total), each warm-up and timed run, median, range, and input megapixels per second. A backend without a separately measured plan-tuning stage reports `0 ms`. Fastest and slowest are based on median latency. Every successful pair writes the result to `--output`, so the final PNG is from the last successful pair.

The same `CUDA_HOME` and `CUDNN_HOME`/`CUDNN_ROOT` variables are used by `run`. Alternatively, repeat `--dll-dir` with exact folders containing DLLs.

For the binary `.ummodel` layout and C ABI details, see the [runtime and format spec](dev/runtime-plan.md).
