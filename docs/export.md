# Export and inspect `.ummodel` packages

Checkpoints (`.safetensors`, `.pth`, `.pt`, `.ckpt`) can be converted to `.ummodel` packages on CPU without PyTorch or CUDA, either from Python or with the standalone `pemulih-gambar-cli` binary.

## Export a checkpoint

```python
import pemulih_gambar as pg

info = pg.export_model("checkpoint.safetensors", "model.ummodel")
print(info.family_name, info.supported, info.path)
```

Or from the command line:

```powershell
python -m pemulih_gambar export checkpoint.safetensors -o model.ummodel
pemulih-gambar-cli export checkpoint.safetensors -o model.ummodel
```

- Architecture is detected automatically. Pass `kernel="gaterv3"` (or `--kernel gaterv3`) to fail if the detected family differs.
- Output paths must end in `.ummodel`. Packages are validated before replacing the destination file and embed the source checkpoint's SHA-256 digest.

## Supported architectures

`gaterv3`, `gaterv2`, `mosr`, `esrgan`, and `fdat` support varying configurations within the limits below. `moesr`, `gfisrv2`, `smosr`, `figsr`, `dat2`, and `span` currently expect their standard topologies.

| Family (`--kernel`) | Scale | Supported configurations / notes |
| --- | ---: | --- |
| `gaterv3` | 1× | 32 base channels; 16 px alignment (4 levels) or 8 px alignment (3 levels, IDC) |
| `gaterv2` | 1× | RGB, 16–64 base channels (multiple of 16), 1–4 encoder/decoder levels |
| `moesr` | 4× | DWTP DS direct-shuffle topology (64 channels, 9 groups) |
| `mosr` | 2×, 4× | 64 channels, 24 blocks, 7×7 or 17×17 depthwise, `gps` or `dys` tail |
| `gfisrv2` | 4× | MangaScale topology (48 channels, 24 blocks, direct shuffle) |
| `smosr` | 2× | 48 channels, 6 blocks (2+3+1), direct 2× shuffle |
| `figsr` | 2× | 32 channels, 24 blocks (2×12), direct 2× shuffle |
| `esrgan` | 1×–8× | RRDBNet (old or new keys), RGB, 1–64 blocks, 16–256 filters, 8–128 growth channels (both multiples of 8), up to 3 upsample stages, optional 2×/4× unshuffle; rejects ESRGAN+ (`conv1x1`) |
| `dat2` | 4× | 180 embed dim, 6×6 blocks, 6 heads, split 8×32, SGFN 360, feature 64 |
| `span` | 2× | SPAN-S: 48 channels, 6 blocks, 2× pixel shuffle (requires `no_norm`) |
| `fdat` | 2×, 4× | `transpose+conv` upsampler, 8×8 windows, 30 ch/head; 120 ch (FDAT-M) or 180 ch (FDAT-XL) |

> [!NOTE]
> GateRV3, MoESR, and SMoSR schema 2 packages store FP32 weights for exact `"fp32"` inference. Re-export older schema 1 packages if you need exact `"fp32"` output.

## Inspect a package

Validate a `.ummodel` file and read its metadata without initializing a GPU:

```python
import pemulih_gambar as pg

info = pg.peek_model("model.ummodel")
print(info.family_name, info.supported, info.problems)
```

```powershell
python -m pemulih_gambar read model.ummodel
python -m pemulih_gambar read --json model.ummodel
pemulih-gambar-cli read model.ummodel
```

`peek_model()` verifies the header, SHA-256 checksum, family, schema, and architecture metadata. Truncated or corrupt files raise `ValueError`; unsupported packages set `info.supported = False` with details in `info.problems`.

## Standalone CLI

Download `pemulih-gambar-cli` (Windows x64, Linux x64, macOS arm64) from [GitHub Releases](https://github.com/noaione/pemulih-gambar-rt/releases) or build with `cargo build --release -p pemulih-gambar-cli`.

```powershell
# Check compiled and usable GPU backends
pemulih-gambar-cli backends

# Run/benchmark inference on a PNG (see --help for all flags)
pemulih-gambar-cli run --model model.ummodel --input in.png --output out.png --backend cuda --precision mixed
pemulih-gambar-cli run --model model.ummodel --input in.png --output out.png --tile-size 256 --batch-size 2
```

For CUDA/cuDNN lookups in `backends` or `run`, set `CUDA_HOME` / `CUDNN_HOME` or pass `--dll-dir`. For kernel options, see [model-specific `kernel_options`](quickstart.md#4-model-specific-kernel_options), [Metal options](metal.md#options), and [Vulkan options](vulkan.md#options). Binary format details are in [the runtime spec](dev/runtime-plan.md).
