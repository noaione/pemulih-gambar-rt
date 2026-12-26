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
| `tensor_ops` | `0` | Use Metal 4 MPP TensorOps kernels (requires macOS 26+ and embedded `mpp.metallib`; slower on M4/`apple_family == 9`, intended for M5+/`apple_family >= 10`). |

Check for M5 / Apple10+ via `apple_family` (do **not** rely on `supports_metal4`, which is already `True` on M4):

```python
import pemulih_gambar as pg

devs = pg.metal_devices()
has_m5_tensor_ops = bool(devs) and (devs[0]["apple_family"] or 0) >= 10 and devs[0]["supports_metal4"]
options = pg.SessionOptions(
    backend="metal",
    precision="fp16",
    kernel_options={"tensor_ops": int(has_m5_tensor_ops)},
)
```

In Rust (`pemulih_gambar_rt`, with `--features metal` on macOS):

```rust
use pemulih_gambar_rt::{Backend, Precision, SessionOptions, metal_adapters};

let devs = metal_adapters()?;
let has_m5_tensor_ops = devs
    .first()
    .is_some_and(|d| d.apple_family.is_some_and(|f| f >= 10) && d.supports_metal4);
let mut options = SessionOptions {
    backend: Backend::Metal,
    precision: Precision::Fp16,
    ..Default::default()
};
options
    .kernel_options
    .insert("tensor_ops".into(), i64::from(has_m5_tensor_ops));
```

`apple_family` maps to `MTLGPUFamily` (`10` = Apple10/M5+, `9` = Apple9/M3–M4, `8` = Apple8/M2, `7` = Apple7/M1).

## Rebuilding shaders

Normal Rust builds embed the committed libraries under `crates/pemulih-gambar-metal/metallib/` with no `build.rs`. After editing Metal shaders on macOS with Xcode / Metal Toolchain installed:

```sh
python3 scripts/compile_metal_shaders.py          # rebuild shaders.metallib + mpp.metallib + shaders.rs
python3 scripts/compile_metal_shaders.py --check  # verify committed output matches shader sources (no SDK needed)
```

Implementation notes and Apple M4 benchmarks live in [`docs/dev/handoff-metal.md`](dev/handoff-metal.md).
