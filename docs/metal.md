# Metal backend

Every model family runs natively on Apple Silicon in `"fp32"`, `"mixed"`, and `"fp16"` without Vulkan, MoltenVK, or external runtime libraries.

## Requirements

- **macOS 14+** on **Apple Silicon** (Apple7 / M1 or newer) for the baseline MSL 3.1 kernels.
- **macOS 26+** and **M5+** (Apple10) for optional Metal 4 MPP TensorOps (`tensor_ops=1`).
- **Prebuilt shaders:** Compiled Metal libraries (`shaders.metallib`, `mpp.metallib`) are committed in the repository, so normal builds do not need Xcode.

## Usage

```python
import pemulih_gambar as pg

print(pg.metal_devices())         # device_id indexes this list
print(pg.metal_device_memory(0))  # unified memory budget / allocation stats

options = pg.SessionOptions(backend="metal", device_id=0, precision="fp16")
with pg.InferenceSession("model.ummodel", sess_options=options) as session:
    print(session)
```

Or via the standalone CLI:

```sh
pemulih-gambar-cli run --backend metal --precision fp16 \
  --model model.ummodel --input in.png --output out.png \
  --tile-size 256 --batch-size 1 --overlap 0
```

- `backend="auto"` tries CUDA, HIP, Metal, then Vulkan (on macOS, Metal is tried before Vulkan when enabled in the build).
- `session.get_backend()` returns `"metal"` when active.
- Metal accepts and returns `np.float32` tensors in `run()` for every precision, including `"fp16"`. `run_tiled()` works as on CUDA and Vulkan.

## Precision

| Precision | Activations | Weights | Convolution accumulation |
| --- | --- | --- | --- |
| `"fp32"` | FP32 | FP32 | FP32 |
| `"mixed"` | FP16 | FP16, FP32 biases | FP32 |
| `"fp16"` | FP16 | FP16 | FP32 |

## Options

Pass via `SessionOptions(kernel_options={...})` (or `--kernel-option metal:NAME=VALUE` in the CLI) with `0` or `1`:

| Option | Default | Effect |
| --- | ---: | --- |
| `tensor_ops` | `0` | Use Metal 4 MPP TensorOps kernels (requires macOS 26+ and embedded `mpp.metallib`; slower on M4/Apple9, intended for M5+/Apple10). |

## Rebuilding shaders

Normal Rust builds embed the committed libraries under `crates/pemulih-gambar-metal/metallib/` with no `build.rs`. After editing Metal shaders on macOS with Xcode / Metal Toolchain installed:

```sh
python3 scripts/compile_metal_shaders.py          # rebuild shaders.metallib + mpp.metallib + shaders.rs
python3 scripts/compile_metal_shaders.py --check  # verify committed output matches shader sources (no SDK needed)
```

Implementation notes and Apple M4 benchmarks live in [`docs/dev/handoff-metal.md`](dev/handoff-metal.md).
