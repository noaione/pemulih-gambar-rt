# Rust Exporter Plan

Goal: move `.ummodel` export from Python (`src/umzi_native/exporter`) to Rust,
with one weight-layout definition per family that the exporter, the kernels and
`inspect` all share.

## Acceptance

**The Rust exporter is correct when every checkpoint we have converts to a
`.ummodel` that is byte-identical to the Python exporter's output.** Checkpoints
the Python exporter rejects must be rejected by the Rust exporter as well. Each
family is ported and checked on its own.

| Family | Checkpoints in `models/` |
|---|---|
| SMoSR | `2x_enhancr_da_smosr_v1.safetensors` |
| MoESR | `4x_dwtp_ds_moesr_v2.pth` |
| FiGSR | `2x_enhancr_da_figsr.safetensors` |
| GFISRv2 | `4x_wtp_MangaScale_GfisrV2.pth` |
| MoSR | `4x_umzi_digital_art_mosr_v2.pth`, `4x_umzi_digital_art_mosr_l.pth`, `2x_umzi_digital_art_mosr_t.pth` |
| GateRV2 | `1x_umzi_dehalftone_gater2_v1_smooth.safetensors`, `1x_umzi_dehalftone_gater2_v1_sharp.safetensors` |
| GateRV3 | `1x_umzi_digital_decompress_gaterv3_1.pth`, `1x_umzi_idc_gaterv3.safetensors` |
| Must be rejected | The six `*_DAT2_*` / `*_FDAT_*` IllustrationJaNai checkpoints |

`scripts/export_parity.py` exports every checkpoint with both exporters and
compares the files byte for byte. For rejected checkpoints it checks that both
exporters fail. Run it after each family is ported (build the CLI with
`cargo build --release -p pemulih-gambar-cli` first).

## Status

The Rust exporter mirrors the Python one: Resselt's detection and loading,
then the Python packer, each ported by hand (see Design, item 4).

| Family | State |
|---|---|
| All seven | Ported. Every checkpoint in `models/` is byte-identical. |

Each port covers every configuration Resselt builds, but only the real
checkpoints above were run end to end; the other upsampler and depth
variants are covered by unit tests and the packers' own checks.

Only the families with a native kernel are ported. Any other checkpoint,
including the DAT2/FDAT ones, matches no `detect` and is rejected. Build
`cargo build --release -p pemulih-gambar-export --example export` and pass
`--rust target/release/examples/export.exe` to the parity script to skip the
CUDA build.

**Derived weights in float64:** the Python exporter computes some weights:
- the fused Conv3XC `eval_conv`;
- the composed GateRV3 QKV projection.

In FP32 these depended on torch/MKL summation order, which Rust can't
reproduce: 10,700 FP16 values in the decompress model and 103 in IDC differed
by 1 ulp. Both exporters now compute derived weights in float64 and round
through float32 to FP16, which makes the output independent of the CPU.
Packages exported before this change differ in those values by 1 ulp. SMoSR's
fused `ConvNXC` and `DOConv2d` weights get the same treatment, but stay FP32.

## Why

Each family's weight layout is currently written four times:

1. The Python packer's call order (`exporter/_<family>.py`).
2. Python `_model.py` (`*_CONFIG`, `*_parameter_sizes`).
3. Rust `pemulih-gambar-common/src/inspect.rs` (its own `*_parameter_sizes`).
4. The kernel's offset code (`kernels/<family>/weights.rs` or `network.rs`).

The exporter only checks that the list of parameter sizes matches. A wrong order,
a missed permute, or FP16 vs FP32 at the same size would still pass.

## Design

1. **Shared layout (`pemulih-gambar-common`):** each family gets a function that turns
   its config into an ordered list of slots. Each slot has a name, a shape,
   FP16 or FP32, and a transform such as OIHW→OHWI.
   - The exporter writes from this list.
   - The kernels compute their offsets from it.
   - `inspect` derives sizes from it.
   - The duplicate size tables in Python and Rust are deleted.
2. **Exporter crate (`pemulih-gambar-export`):**
   - Loads `.pth` and `.safetensors` with candle: `candle_core::pickle::PthTensors`
     and the safetensors loader.
   - Detects the architecture and config from state-dict keys and shapes, as the
     Resselt loader does today.
   - Checks that the checkpoint's topology is one the kernel supports, then packs
     it with the same 256-byte alignment and section layout as `write_package`.
   - GateRV3 also needs the operation schedule that `_gaterv3.py` generates,
     so that logic moves too.
3. **Bindings:** `umzi_native_rs` exposes `export_model` with the same signature,
   and `python -m pemulih_gambar export` calls it. Exporting no longer needs torch or
   Resselt.
4. **Ported by hand, file for file (`crates/pemulih-gambar-export/src/`):**
   - `torch.rs`: a strict `load_state_dict` (every declared parameter present
     with its shape, nothing left over) and `nn.Conv2d` with its settings.
   - `archs/<family>.rs`: Resselt's `archs/<family>/__init__.py`
     (`detect` keys, and `load` reading the constructor arguments from tensor
     shapes) and its `arch.py` constructors as plain structs, so every
     configuration Resselt accepts is accepted.
   - `packers/<family>.rs`: `exporter/_<family>.py` line by line over those
     structs, with the same checks, order and dtypes.
   - `pack.rs`: the 256-byte aligned weights section.
   - `lib.rs` lists the families in Resselt's registry order and uses the
     first whose `detect` matches.
   - An earlier design generated the model code from `torch.fx` traces; it
     only accepted the depths and variants that had been traced, so it was
     replaced.
5. **Optional, later:** candle forward passes as an FP32 CPU reference for testing
   the CUDA kernels without PyTorch.

## Order

GateRV3 first (done), then SMoSR, MoESR, FiGSR, GFISRv2, MoSR, GateRV2.

For each family:
1. Add its layout.
2. Switch the kernel and `inspect` to the layout.
3. Port detection and packing.
4. Run the byte-identical check, and the GPU harness to confirm outputs are
   unchanged.
5. Commit.

The Python exporter stays the reference until the last family passes. After that
it is removed together with the `exporter` extra's torch and Resselt dependencies.

## Risks

- **FP16 rounding:** torch's `.half()` and the `half` crate should both round to
  nearest-even. The byte-identical check is the proof.
- **Pickle coverage:** the MoSR `.pth` files store some weights channels-last,
  which candle's reader refuses; `checkpoint.rs` reads any dense stride order.
- **Detection parity:** the Rust code must accept and reject exactly the
  configurations Resselt plus the Python packers do. The rejected checkpoints
  and the configurable families cover this.
